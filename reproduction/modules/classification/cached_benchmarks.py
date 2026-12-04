"""Evaluate the cache-backed parts of Tables 3 and Figure 4 from the repo root."""

import argparse
import copy
import json
import runpy
from collections import Counter
from pathlib import Path

import sith
import torch
import torch.nn.functional as F
from sith.datasets import BinaryWaterbirdsDataset, Flowers102Dataset, OxfordIIITPetDataset, StanfordCarsDataset
from sith.modeling import MultiheadAttentionWithOV, replace_attn
from sith.prompts.openai import FLOWERS102_TEMPLATES, IMAGENET_TEMPLATES, OXFORD_IIIT_PET_TEMPLATES, STANFORD_CARS_TEMPLATES
from torch.utils.data import DataLoader

OUT = Path(__file__).resolve().parent
from paths import DATA_ROOT, REPO as SOURCE, TOOLS
MODEL = "ViT-L-14"
WEIGHTS = "laion2b_s32b_b82k"
DATA = (DATA_ROOT / "models") / MODEL / WEIGHTS


def read_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def waterbirds(clip, transform, ablate_textspan=False):
    experiment = runpy.run_path(str(TOOLS / "evaluators/spurious/test_waterbirds.py"))
    data = BinaryWaterbirdsDataset(DATA_ROOT, "test", transform=transform, download=False)
    head = sith.create_classification_head(clip, classes=data.classes, templates=IMAGENET_TEMPLATES, device="cuda")
    loader = DataLoader(data, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    if ablate_textspan:
        # ViT-L/14 setting and geographic heads from the TextSpan authors'
        # compute_use_specific_heads.py, zero-ablated as in SITH Table 3.
        heads = {21: (1, 3, 6, 8, 11, 13, 14), 22: (2, 12, 13, 15), 23: (1, 3, 5, 6)}
        for layer, indices in heads.items():
            attn = clip.image_encoder.transformer.resblocks[layer].attn
            for index in indices:
                start = index * attn.head_dim
                attn.out_proj.weight[:, start:start + attn.head_dim].zero_()
    metrics = experiment["evaluate"](clip.image_encoder, head, loader, data, "cuda")
    groups = Counter(zip(data.labels, data.places_labels))
    return {"n": len(data), "group_sizes": {str(k): v for k, v in groups.items()},
            "worst_group": min(metrics[str(k)] for k in groups), "accuracy_pct": metrics}


def reconstruct(model, codes):
    # A.4 as implemented in compute_fidelity.py. Gather the few used atoms.
    dictionary = read_tensor(DATA / "dictionaries/conceptnet.pt")
    dictionary = F.normalize(dictionary, dim=-1)
    mean = dictionary.mean(dim=0)
    indices, scores = codes["indices"], codes["scores"]
    atoms = F.normalize(dictionary[indices] - mean, dim=-1)
    del dictionary
    text_rec = F.normalize((atoms * scores.unsqueeze(-1)).sum(-2), dim=-1)
    image_rec = F.normalize(text_rec + read_tensor(DATA / "image_mean.pt"), dim=-1)
    inverse = torch.linalg.pinv(model.proj.weight.detach().cpu().T)
    return F.normalize(image_rec @ inverse, dim=-1)


def figure4(clip, transform, dataset_name):
    choices = {"flowers": (Flowers102Dataset, FLOWERS102_TEMPLATES),
               "pets": (OxfordIIITPetDataset, OXFORD_IIIT_PET_TEMPLATES),
               "cars": (StanfordCarsDataset, STANFORD_CARS_TEMPLATES)}
    constructor, prompts = choices[dataset_name]
    data = constructor(DATA_ROOT, "test", transform=transform, download=False)
    head = sith.create_classification_head(clip, classes=data.classes, templates=prompts, device="cuda")
    model = clip.image_encoder
    blocks = model.transformer.resblocks
    if not model.transformer.batch_first:
        raise ValueError("This runner expects the batch-first ViT-L/14 checkpoint.")
    original = copy.deepcopy(blocks[-1])
    model.cpu()
    replace_attn(model, MultiheadAttentionWithOV, fold_ln=True, center_weights=True, layer_indices=[23])
    attn = blocks[-1].attn
    # Use FP32 CPU SVD and projection for consistency with the author's scorer.
    codes = read_tensor(DATA / "decompositions/layer-23_right_foldln_conceptnet_comp-0.3_sparsity-5.pt")
    rank = codes["scores"].shape[1]
    rec = reconstruct(model, codes)
    u, s, vh = sith.linalg.svd(attn.get_vo_matrix().cpu(), topk=rank)
    fid = F.cosine_similarity(rec, vh, dim=-1).mean().item()
    attn.set_vo_matrix((u * s.unsqueeze(-2)) @ rec)
    model.cuda()
    counts = dict.fromkeys(("original", "zero_ablation", "comp-0.3_K5"), 0)
    loader = DataLoader(data, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    for images, labels in loader:
        x = model._embeds(images.to("cuda"))
        for block in blocks[:-1]:
            x = block(x)
        # For zero head outputs the residual survives, followed by the block MLP.
        z = x + original.ls_2(original.mlp(original.ln_2(x)))
        for name, features in (("original", original(x)), ("zero_ablation", z),
                               ("comp-0.3_K5", blocks[-1](x))):
            pool, _ = model._pool(features)
            pred = head(model.proj(pool)).argmax(dim=1).cpu()
            counts[name] += int((pred == labels).sum())
    return {"n": len(data), "correct": counts, "fidelity_check": fid,
            "accuracy_pct": {k: 100 * v / len(data) for k, v in counts.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["waterbirds", "textspan", "flowers", "pets", "cars"])
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    with torch.inference_mode():
        clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
        clip.eval()
        if args.task in {"waterbirds", "textspan"}:
            result = waterbirds(clip, transform, ablate_textspan=args.task == "textspan")
            label = "table3-textspan" if args.task == "textspan" else "table3-base"
        else:
            result = figure4(clip, transform, args.task)
            label = "figure4-" + args.task
        (OUT / (label + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(label, result, flush=True)
