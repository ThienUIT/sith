"""Run a bounded CC12M comparison for the Appendix D architecture examples."""

import argparse
from collections import defaultdict
import random
import runpy

from grounding_cc12m import Gallery, SHARD, collage, select_images
from grounding_local import REPO, RUN, digest, write_json
import open_clip
from paper_reference import PDF
from pypdf import PdfReader
from sith.linalg import svd
from sith.modeling import ImageEncoder
from supplement_concepts import examples, normalize
import torch
from paths import DATA_ROOT
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


CONFIGS = {
    "vit-b-32": ("ViT-B-32", "laion2b_s34b_b79k", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                 "1a25a446712ba5ee05982a381eed697ef9b435cf", {13: (11, 2)}),
    "vit-h-14": ("ViT-H-14", "laion2b_s32b_b79k", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
                 "1c2b8495b28150b8a4922ee1c8edee224c284c0c", {14: (31, 7), 15: (31, 11), 16: (31, 12), 17: (31, 13)}),
    "mobileclip2-l-14": ("MobileCLIP2-L-14", "dfndr2b", "timm/MobileCLIP2-L-14-OpenCLIP",
                         "12ce327524dd69dfbd6471cd9aefb0293dafff6a", {18: (22, 0), 19: (22, 10), 20: (23, 13)}),
}


def image_components(clip):
    visual = clip.visual
    if isinstance(visual, open_clip.transformer.VisionTransformer):
        encoder = ImageEncoder.from_open_clip(visual)
        return (
            encoder.transformer.resblocks,
            encoder._embeds,
            lambda x: encoder.proj(encoder._pool(x)[0]),
            lambda vectors: encoder.proj(encoder.ln_post(vectors)),
        )
    trunk = visual.trunk
    if (trunk.global_pool != "token" or trunk.num_prefix_tokens != 1
            or not isinstance(trunk.fc_norm, torch.nn.Identity)):
        raise ValueError("MobileCLIP checkpoint does not have the expected CLS pooling layout.")

    def embed(x):
        return trunk.norm_pre(trunk.patch_drop(trunk._pos_embed(trunk.patch_embed(x))))

    def pool(x):
        return visual.head(trunk.forward_head(trunk.norm(x)))

    return trunk.blocks, embed, pool, lambda vectors: pool(vectors[:, None])


def folded_vo(block, head):
    attention = block.attn
    if isinstance(attention, torch.nn.MultiheadAttention):
        qkv, out, norm = attention.in_proj_weight, attention.out_proj.weight, block.ln_1
    else:
        qkv, out, norm = attention.qkv.weight, attention.proj.weight, block.norm1
    width = out.shape[0]
    head_dim = width // attention.num_heads
    start = head * head_dim
    end = start + head_dim
    value = qkv[2 * width + start:2 * width + end].float() * norm.weight.float()
    value -= value.mean(dim=-1, keepdim=True)
    output = out[:, start:end].float()
    output = output - output.mean(dim=0, keepdim=True)
    return value.T @ output.T


def collect_features(clip, gallery, sampled, layers, components):
    blocks, embed, pool, _ = components
    cache, outputs, ids = defaultdict(list), [], []
    loader = DataLoader(Subset(gallery, sampled), batch_size=24, pin_memory=True)
    dtype = next(clip.visual.parameters()).dtype
    for images, indices in loader:
        valid = indices >= 0
        if not valid.any():
            continue
        images = images[valid].cuda().to(dtype)
        ids.extend(indices[valid].tolist())
        states = embed(images)
        for layer, block in enumerate(blocks):
            if layer in layers:
                cache[layer, "left"].append(states[:, 0].float().cpu())
            states = block(states)
            if layer in layers:
                cache[layer, "right"].append(states[:, 0].float().cpu())
        projected = pool(states)
        if not outputs:
            torch.testing.assert_close(projected, clip.encode_image(images), atol=2e-3, rtol=2e-3)
        outputs.append(F.normalize(projected.float(), dim=-1).cpu())
    return ids, {key: F.normalize(torch.cat(parts), dim=-1) for key, parts in cache.items()}, torch.cat(outputs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=CONFIGS)
    args = parser.parse_args()
    model_name, pretrained, repo, revision, tables = CONFIGS[args.architecture]
    print(f"Loading {model_name} {pretrained}.", flush=True)
    clip, _, transform = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device="cuda", precision="pure_fp16")
    clip.eval()
    components = image_components(clip)
    blocks, _, _, project = components
    gallery = Gallery(SHARD, transform)
    sampled = random.Random(71).sample(range(len(gallery)), 1280)
    ids, activations, embeddings = collect_features(clip, gallery, sampled, {layer for layer, _ in tables.values()}, components)
    if len(ids) < 1200:
        raise ValueError("Too few decodable images for the architecture comparison.")
    calibration = 256
    image_mean = embeddings[:calibration].mean(dim=0).cuda()
    print(f"Encoded {len(ids)} CC12M images.", flush=True)

    all_names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    name_indices = sorted(random.Random(110).sample(range(len(all_names)), 32_768))
    names = [all_names[index] for index in name_indices]
    tokenizer = open_clip.get_tokenizer(model_name)
    dictionary = torch.cat([
        F.normalize(clip.encode_text(tokenizer(names[start:start + 256]).cuda()).float(), dim=-1)
        for start in range(0, len(names), 256)
    ])
    dictionary = F.normalize(dictionary - dictionary.mean(dim=0), dim=-1)
    print(f"Encoded {len(names)} ConceptNet entries.", flush=True)

    decompose_batch = runpy.run_path(str(REPO / "scripts/decompose.py"))["decompose_batch"]
    pdf = PdfReader(PDF)
    out = RUN / "hybrid" / "appendix-architectures" / args.architecture
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    torch.set_float32_matmul_precision("highest")
    for table, (layer, head) in tables.items():
        u, _, v = svd(folded_vo(blocks[layer], head), topk=5)
        paper_examples = defaultdict(list)
        for rank, side, _, concept, _ in examples(pdf.pages[table + 14]):
            paper_examples[side, rank].append(concept)
        for side, vectors in (("left", u.T.contiguous()), ("right", v)):
            embedded = F.normalize(project(vectors.to(next(clip.visual.parameters()).dtype)).float(), dim=-1)
            embedded = F.normalize(embedded - image_mean, dim=-1)
            weights, indices = decompose_batch(embedded, dictionary, "comp-0.3", 5)
            for rank, (coefficients, atoms, vector) in enumerate(zip(weights.tolist(), indices.tolist(), vectors.cpu(), strict=True)):
                concepts = [{"name": names[index], "weight": weight} for weight, index in zip(coefficients, atoms, strict=True) if weight > 0]
                expected = paper_examples[side, rank]
                scores = activations[layer, side][calibration:] @ F.normalize(vector, dim=0)
                top = select_images(scores, ids[calibration:], 4)
                matches = sorted({normalize(term["name"]) for term in concepts}.intersection(expected))
                collage(gallery, top, out / f"T{table}-{side}-{rank}.png")
                rows.append({"table": table, "layer": layer, "head": head, "side": side, "rank": rank,
                             "concepts": concepts, "paper_concepts": expected, "overlap": matches,
                             "images": [gallery.members[i].name for i in top]})
        print(f"Finished Table {table}.", flush=True)
    write_json(out / "results.json", {
        "model": model_name, "pretrained": pretrained, "checkpoint_repo": repo, "checkpoint_revision": revision,
        "shard_sha256": digest(SHARD), "gallery_size": len(ids) - calibration, "image_mean_n": calibration,
        "calibration_indices": ids[:calibration], "gallery_indices": ids[calibration:],
        "conceptnet_sample_indices": name_indices, "precision": "FP16 inference, FP32 spectrum and COMP",
        "comparison_scope": "Candidate checkpoint and a fixed CC12M and ConceptNet subset.",
        "examples": rows,
    })
    gallery.archive.close()


if __name__ == "__main__":
    main()
