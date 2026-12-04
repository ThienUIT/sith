"""Retrieve CC12M examples and build a blind Figure 6 judge packet."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile
from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

from grounding_local import LAYERS, MODELS, REPO, RUN, code_files, collect_cls, load_clip, query_plan, source_identity, write_json
from PIL import Image, ImageOps
import sith
from sith.modeling import MultiheadAttentionWithOV
import torch
from paths import DATA_ROOT
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset


OUT = RUN / "hybrid" / "cc12m-grounding"
SHARD = DATA_ROOT / "cc12m" / "cc12m-train-0000.tar"
DICT_NAMES = {"textspan": "efros", "textspan-conceptnet": "conceptnet"}


class Gallery(Dataset):
    def __init__(self, shard, transform):
        self.archive = tarfile.open(shard, "r")
        self.members = sorted(
            (member for member in self.archive.getmembers() if member.isfile()
             and Path(member.name).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}),
            key=lambda member: member.name,
        )
        self.transform = transform

    def __len__(self):
        return len(self.members)

    def image(self, index):
        with self.archive.extractfile(self.members[index]) as member:
            pixels = member.read()
        with Image.open(BytesIO(pixels)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def __getitem__(self, index):
        try:
            return self.transform(self.image(index)), index
        except (OSError, ValueError, Image.DecompressionBombError):
            return torch.zeros((3, 224, 224)), -1


def head_outputs(block, x, selected):
    attn = block.attn
    batch, tokens, width = x.shape
    heads, head_dim = attn.num_heads, attn.head_dim
    weights = attn.in_proj_weight.view(3, heads, head_dim, width)[:, selected].reshape(-1, width)
    bias = attn.in_proj_bias.view(3, heads, head_dim)[:, selected].reshape(-1)
    q, k, v = F.linear(block.ln_1(x), weights, bias).view(batch, tokens, 3, len(selected), head_dim).unbind(2)
    attention = F.scaled_dot_product_attention(q[:, :1].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    out = attn.out_proj.weight.view(width, heads, head_dim)[:, selected]
    return torch.einsum("bhr,dhr->bhd", attention.squeeze(2), out)


def gallery_features(encoder, loader, heads):
    residual, contributions = defaultdict(list), defaultdict(list)
    ids = []
    for images, indices in loader:
        valid = indices >= 0
        if not valid.any():
            continue
        indices = indices[valid]
        ids.extend(indices.tolist())
        x = encoder._embeds(images[valid].cuda())
        parts = {}
        for layer, block in enumerate(encoder.transformer.resblocks):
            if layer in LAYERS:
                residual[layer, "left"].append(x[:, 0].cpu())
                parts[layer] = head_outputs(block, x, heads[layer])
            x = block(x)
            if layer in LAYERS:
                residual[layer, "right"].append(x[:, 0].cpu())
        cls = x[:, 0]
        mean = cls.mean(-1, keepdim=True) / ((2 * len(encoder.transformer.resblocks) + 1) * block.attn.num_heads)
        deviation = (cls.var(-1, keepdim=True, unbiased=False) + encoder.ln_post.eps).sqrt()
        for layer, heads_out in parts.items():
            normalized = (heads_out - mean[:, None]) * encoder.ln_post.weight / deviation[:, None]
            contributions[layer].append(encoder.proj(normalized).cpu())
        if len(ids) % 384 < len(indices):
            print(f"Encoded {len(ids)} CC12M gallery images.", flush=True)
    return (ids, {key: F.normalize(torch.cat(parts), dim=-1) for key, parts in residual.items()},
            {layer: torch.cat(parts) for layer, parts in contributions.items()})


def fit_textspan(activations, dictionary, names, k=5):
    x = activations.cuda()
    x = x - x.mean(dim=0)
    covariance = x.T @ x / (len(x) - 1)
    variances = torch.cat([(batch @ covariance * batch).sum(-1) for batch in dictionary.split(32_768)])
    basis, selected = [], []
    for _ in range(k):
        index = int(variances.argmax())
        direction = dictionary[index]
        if basis:
            q = torch.stack(basis)
            direction = direction - (q @ direction) @ q
        if direction.norm() < 1e-6:
            raise ValueError("A TextSpan dictionary direction collapsed during orthogonalization.")
        unit = F.normalize(direction, dim=0)
        selected.append(names[index])
        basis.append(unit)
        cu = covariance @ unit
        uu = unit @ cu
        dot = dictionary @ unit
        variances -= 2 * dot * (dictionary @ cu) - dot.square() * uu
        covariance = covariance - unit[:, None] * cu - cu[:, None] * unit + uu * unit[:, None] * unit
        variances[index] = -torch.inf
    return selected, torch.stack(basis).cpu()


def collage(gallery, indices, target):
    columns = 3 if len(indices) == 3 else 2
    rows = (len(indices) + columns - 1) // columns
    panel = Image.new("RGB", (256 * columns, 256 * rows), "white")
    for tile, index in enumerate(indices):
        image = ImageOps.contain(gallery.image(index), (250, 250))
        panel.paste(image, (256 * (tile % columns) + (256 - image.width) // 2,
                            256 * (tile // columns) + (256 - image.height) // 2))
    panel.save(target)


def select_images(scores, ids, k):
    top = scores.topk(k).indices.tolist()
    return [ids[index] for index in top]


def spectrum_for_layer(encoder, layer):
    block = encoder.transformer.resblocks[layer]
    folded = MultiheadAttentionWithOV.from_torch_mha(block.attn, ln=block.ln_1, center_weights=True)
    u, _, v = sith.linalg.svd(folded.get_vo_matrix(), topk=5)
    return u.transpose(1, 2).cpu(), v.cpu()


def figure5(model, gallery):
    with (OUT / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    ids = manifest["evaluation_indices"]
    loader = DataLoader(Subset(gallery, ids), batch_size=32, pin_memory=True)
    torch.set_float32_matmul_precision("high")
    residual, _ = collect_cls(model.image_encoder, [loader])
    torch.set_float32_matmul_precision("highest")
    paths = code_files((layer, "right") for layer in LAYERS)
    spectra = {layer: spectrum_for_layer(model.image_encoder, layer)[1] for layer in LAYERS}
    names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    rows = []
    for layer, head, rank in ((23, 8, 0), (22, 7, 0), (21, 11, 3), (20, 4, 0), (21, 11, 2)):
        code = torch.load(paths[layer, "right"], map_location="cpu", weights_only=True)
        positive = code["scores"][head, rank] > 0
        concepts = [names[index] for index in code["indices"][head, rank][positive].tolist()]
        scores = residual[layer, "right"] @ F.normalize(spectra[layer][head, rank], dim=0)
        indices = select_images(scores, ids, 3)
        label = f"figure5-L{layer}-H{head}-SV{rank}.png"
        collage(gallery, indices, OUT / label)
        rows.append({"layer": layer, "head": head, "rank": rank, "adjacent_rank_diagnostic": (layer, head, rank) == (21, 11, 2),
                     "concepts": concepts, "image_indices": indices, "panel": label})
    write_json(OUT / "figure5-examples.json", {"gallery_size": len(ids), "examples": rows})
    print(f"Figure 5: four paper examples and one rank diagnostic over {len(ids)} gallery images.", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure5-only", action="store_true", help="Re-run the four Figure 5 case IDs on the saved gallery.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, transform = load_clip()
    gallery = Gallery(SHARD, transform)
    if args.figure5_only:
        figure5(model, gallery)
        gallery.archive.close()
        return
    loader = DataLoader(gallery, batch_size=32, pin_memory=True)
    rng = random.Random(23)
    heads = {layer: sorted(rng.sample(range(16), 8)) for layer in LAYERS}
    encoder = model.image_encoder
    identity = source_identity()
    torch.set_float32_matmul_precision("high")
    ids, residual, contributions = gallery_features(encoder, loader, heads)
    if len(ids) < 4_000:
        raise ValueError(f"Only {len(ids)} decodable images in the CC12M shard.")
    positions = list(range(len(ids)))
    random.Random(11).shuffle(positions)
    calibration, evaluation = sorted(positions[:1024]), sorted(positions[1024:])
    eval_ids = [ids[index] for index in evaluation]
    appendix = [q for q in query_plan()[0] if q["table"] is not None]
    queries = [{"id": f"L{layer}-H{head}", "table": None, "layer": layer,
                "side": "right", "head": head, "rank": 0} for layer in LAYERS for head in heads[layer]]
    queries += appendix
    keys = {(query["layer"], query["side"]) for query in queries}
    paths = code_files(keys)
    codes = {key: torch.load(path, weights_only=True, map_location="cpu") for key, path in paths.items()}
    concept_names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    spectra = {}
    torch.set_float32_matmul_precision("highest")
    for layer in LAYERS:
        spectra[layer, "left"], spectra[layer, "right"] = spectrum_for_layer(encoder, layer)
    del encoder, model
    torch.cuda.empty_cache()
    rows = []
    for query in queries:
        layer, side, head, rank = (query[key] for key in ("layer", "side", "head", "rank"))
        key = layer, side
        indices = codes[key]["indices"][head, rank]
        weights = codes[key]["scores"][head, rank]
        selected = [concept_names[int(i)] for i in indices[weights > 0]]
        scores = residual[key][evaluation] @ F.normalize(spectra[key][head, rank], dim=0)
        rows.append({**query, "method": "sith", "concepts": selected, "images": select_images(scores, eval_ids, 4)})

    torch.set_float32_matmul_precision("high")
    for method, dataset_name in DICT_NAMES.items():
        names = (DATA_ROOT / f"dictionaries/{dataset_name}.txt").read_text(encoding="utf-8").splitlines()
        text_features = torch.load(MODELS / f"dictionaries/{dataset_name}.pt", weights_only=True, map_location="cpu", mmap=True)
        assert len(names) == len(text_features)
        dictionary = F.normalize(text_features.cuda(), dim=-1)
        for layer in LAYERS:
            for index, head in enumerate(heads[layer]):
                activations = contributions[layer][:, index]
                concepts, basis = fit_textspan(activations[calibration], dictionary, names)
                scores = (F.normalize(activations[evaluation], dim=-1) @ basis.T).norm(dim=-1)
                rows.append({"id": f"L{layer}-H{head}", "table": None, "layer": layer,
                             "head": head, "method": method,
                             "concepts": concepts, "images": select_images(scores, eval_ids, 4)})
            print(f"{method}: fitted and retrieved layer {layer}.", flush=True)
        del dictionary, text_features
    judged = [row for row in rows if row["table"] is None]
    random.Random(53).shuffle(judged)
    packets = OUT / "collages"
    packets.mkdir(exist_ok=True)
    blind, key = [], {}
    for index, row in enumerate(judged):
        label = f"Q{index + 1:03d}"
        collage(gallery, row["images"], packets / f"{label}.png")
        blind.append({"id": label, "image": f"collages/{label}.png", "concepts": row["concepts"]})
        key[label] = {field: row[field] for field in ("id", "layer", "head", "method", "images")}
    for row in rows:
        if row["table"] is not None:
            collage(gallery, row["images"], OUT / f"{row['id']}.png")
    with SHARD.open("rb") as source:
        shard_hash = hashlib.file_digest(source, "sha256").hexdigest()
    write_json(OUT / "manifest.json", {
        **identity, "shard": SHARD.relative_to(DATA_ROOT).as_posix(), "sha256": shard_hash,
        "gallery": [member.name for member in gallery.members],
        "calibration_indices": [ids[i] for i in calibration], "evaluation_indices": eval_ids,
        "invalid_indices": sorted(set(range(len(gallery))) - set(ids)),
        "figure6_heads": {str(layer): selected for layer, selected in heads.items()}, "sith_rank": 0,
        "textspan": "Greedy projection-variance selection on separate calibration images. "
                    "Gallery ranking uses the L2 norm of normalized head contributions projected into the learned span.",
        "blind_shuffle_seed": 53,
    })
    write_json(OUT / "retrieval.json", rows)
    write_json(OUT / "judge-packet.json", blind)
    write_json(OUT / "judge-key.json", key)
    pack_judge_inputs(OUT, blind)
    print(f"CC12M: {len(eval_ids)} gallery images, {len(blind)} blind collages, {len(appendix)} appendix examples.", flush=True)
    gallery.archive.close()


def pack_judge_inputs(directory, rows):
    if len(rows) != 96 or len({row["id"] for row in rows}) != 96:
        raise ValueError("Figure 6 needs 96 unique blind collages.")
    target = directory / "figure6-judge-input.zip"
    pending = target.with_suffix(".zip.tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
        for member in ("judge-packet.json", *(row["image"] for row in rows)):
            archive.writestr(member, (directory / member).read_bytes())
    pending.replace(target)


if __name__ == "__main__":
    main()
