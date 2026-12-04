"""Sensitivity control for Table 5: permute task factors within each layer."""

import csv
import runpy

import sith
import torch
import torch.nn.functional as F
from sith.modeling import MultiheadAttention, replace_attn
from sith.sdl import coherent_orthogonal_matching_pursuit
from torch.utils.data import DataLoader

from cached_benchmarks import DATA, MODEL, OUT, SOURCE, WEIGHTS, read_tensor


def task_scales(clip, classes, dictionary, concepts):
    prompts = sith.get_tokenizer(MODEL)(classes).cuda()
    text = F.normalize(clip.encode_text(prompts), dim=-1)
    exclude = set(classes)
    keep = torch.tensor([c not in exclude for c in concepts])
    atoms = dictionary[keep].cuda()
    included = torch.zeros(len(atoms), device="cuda", dtype=torch.bool)
    for batch in text.split(8):
        codes = coherent_orthogonal_matching_pursuit(batch, atoms, max_sparsity=10, coh=0.3)
        included |= codes.any(dim=0)
    task = atoms[included]
    scales = []
    for layer in (20, 21, 22, 23):
        dec = read_tensor(DATA / f"decompositions/layer-{layer}_right_foldln_conceptnet_comp-0.3_sparsity-5.pt")
        similarities = (dictionary[dec["indices"]].cuda() @ task.T).amax(-1)
        scales.append(((similarities * dec["scores"].cuda()).sum(-1) + 0.3).clamp_min(0.8))
    return scales


@torch.inference_mode()
def run():
    exp = runpy.run_path(str(SOURCE / "experiments/classification/test.py"))
    concepts = (DATA.parents[2] / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    model = clip.image_encoder
    layers = [20, 21, 22, 23]
    replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=layers)
    # Re-factor exact VO into V=U and O=diag(s) @ Vh so each trial changes
    # only O, preserving query/key and the folded output bias for every seed.
    decomps = []
    for layer in layers:
        attn = model.transformer.resblocks[layer].attn
        attn.fold_value_bias()
        u, s, vh = sith.linalg.svd(attn.get_vo_matrix(), topk=attn.head_dim)
        attn.v_lin.weight.copy_(u.transpose(1, 2).reshape_as(attn.v_lin.weight))
        decomps.append((attn, s, vh))
    for dataset in ("flowers", "aircraft", "textures"):
        args = exp["get_parser"]().parse_args(["--dataset", dataset])
        data, templates = exp["get_dataset"](args, transform)
        classifier = sith.create_classification_head(clip, classes=data.classes, templates=templates, device="cuda")
        scales = task_scales(clip, data.classes, dictionary, concepts)
        trial_names = ["identity", "task", *(f"shuffle-{i}" for i in range(5))]
        multipliers = [[torch.ones_like(s) for s in scales], scales]
        for seed in range(5):
            gen = torch.Generator().manual_seed(seed)
            multipliers.append([s.flatten()[torch.randperm(s.numel(), generator=gen)].view_as(s) for s in scales])
        matrices = [[((s * factor).unsqueeze(-1) * vh).permute(2, 0, 1).reshape_as(attn.o_lin.weight).contiguous()
                     for (attn, s, vh), factor in zip(decomps, trial, strict=True)] for trial in multipliers]
        correct = torch.zeros(len(matrices), device="cuda", dtype=torch.long)
        loader = DataLoader(data, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
        for images, labels in loader:
            prefix = model._embeds(images.cuda())
            for block in model.transformer.resblocks[:20]:
                prefix = block(prefix)
            for j, trial in enumerate(matrices):
                x = prefix
                for block, weights in zip(model.transformer.resblocks[20:], trial, strict=True):
                    block.attn.o_lin.weight.copy_(weights)
                    x = block(x)
                pool, _ = model._pool(x)
                correct[j] += (classifier(model.proj(pool)).argmax(-1) == labels.cuda()).sum()
        with (OUT / f"table5-control-{dataset}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("setting", "n", "correct", "top1_pct"))
            for label, value in zip(trial_names, correct.tolist(), strict=True):
                writer.writerow((label, len(data), value, value * 100 / len(data)))
        print("completed", dataset, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    run()
