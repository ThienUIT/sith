"""Evaluate Table 5 with per-head Frobenius normalization. Run from the repo root."""

import argparse
import copy
import csv
import hashlib
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

import open_clip
import sith
import torch
import torch.nn.functional as F
from sith.modeling import MultiheadAttention, replace_attn
from torch.utils.data import DataLoader, Subset

from cached_benchmarks import (
    DATA, MODEL, OUT, SOURCE, WEIGHTS, STANFORD_CARS_TEMPLATES, StanfordCarsDataset, read_tensor,
)
from random_control import task_scales


LAYERS = (20, 21, 22, 23)
SEEDS = tuple(range(10))
N_IMAGES = {"aircraft": 3333, "flowers": 2463, "textures": 1692, "cars": 8041}
from paths import DATA_ROOT, RUN, TOOLS, recorded_path, source_commit

ENTRY = TOOLS / "evaluators/classification/test.py"


RESULTS = RUN / "sith-head-norm"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    expected = {Path(k): v for k, v in json.loads(
        (TOOLS.parent / "extensions/recorded-inputs.json").read_text(encoding="utf-8")
    )["head-normalization"].items()}
    from huggingface_hub import hf_hub_download

    model_repo = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
    weight_name = "model.safetensors"
    weight_hash = json.loads(
        (TOOLS.parent / "extensions/recorded-inputs.json").read_text(encoding="utf-8")
    )["weight_sha256"]
    weight = Path(hf_hub_download(model_repo, weight_name, revision="1627032197142fbe2a7cfec626f4ced3ae60d07a",
                                 local_files_only=True))
    if digest(weight) != weight_hash:
        raise RuntimeError(f"OpenCLIP weights differ from the recorded revision: {weight_name}")
    files = {str(p): digest(recorded_path(p)) for p in expected}
    assert all(files[str(p)] == val for p, val in expected.items()), "Input hash mismatch"
    for p in (Path(__file__), OUT / "random_control.py", OUT / "cached_benchmarks.py", ENTRY):
        files[str(p.resolve().relative_to(Path.cwd()))] = digest(p)
    config = dict(files=files, checkpoint_sha256=weight_hash, commit=source_commit(),
        model=MODEL, pretrained=WEIGHTS, torch=torch.__version__, open_clip=open_clip.__version__,
        python=sys.version, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
        layers=LAYERS, floor=0.8, offset=0.3, class_sparsity=10, batch_size=8,
        precision="high", seeds=SEEDS, formula="a / (norm(s*a)/norm(s)) per head",
        confirmatory_dataset="cars", bootstrap_seed=20261127, bootstrap_replicates=10000)
    path = RESULTS / "protocol.json"
    config = json.loads(json.dumps(config))
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("locked_utc")
        if previous != config:
            raise RuntimeError("Protocol differs from the recorded run")
    else:
        config["locked_utc"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(config, indent=2), encoding="utf8")


def head_gain(s, factor):
    base = s.double().norm(dim=-1, keepdim=True)
    edited = (s.double() * factor.double()).norm(dim=-1, keepdim=True)
    return torch.where(base > 0, edited / base.clamp_min(1e-300), 1.).to(s.dtype)


def make_trials(decomps, factors):
    names = ["identity", "sith", "gain_only", "normalized", *(f"shuffle_{i}" for i in SEEDS)]
    weights = {name: [] for name in [*names, "constant_check"]}
    generators = [torch.Generator().manual_seed(seed) for seed in SEEDS]
    diagnostics = []
    for layer, (attn, s, vh, folded_norm), a in zip(LAYERS, decomps, factors, strict=True):
        gain = head_gain(s, a)
        constant = torch.full_like(a, 0.8)
        multipliers = dict(identity=torch.ones_like(a), sith=a, gain_only=gain.expand_as(a),
                           normalized=a/gain, constant_check=constant/head_gain(s, constant))
        torch.testing.assert_close(s * multipliers["constant_check"], s, rtol=1e-6, atol=1e-7)
        for seed, generator in zip(SEEDS, generators, strict=True):
            idx = torch.stack([torch.randperm(a.shape[-1], generator=generator) for _ in a]).to(a.device)
            shuffled = a.gather(-1, idx)
            multipliers[f"shuffle_{seed}"] = shuffled / head_gain(s, shuffled)
        errors = {}
        u = attn.v_lin.weight.reshape(s.shape[0], s.shape[-1], -1).transpose(1, 2).double()
        original = (u @ (s.unsqueeze(-1) * vh).double()).norm(dim=(-2, -1))
        svd_error = ((original-folded_norm) / folded_norm.clamp_min(1e-30)).abs()
        for name, multiplier in multipliers.items():
            scaled = s * multiplier
            w = (scaled.unsqueeze(-1) * vh).permute(2, 0, 1).reshape_as(attn.o_lin.weight).contiguous()
            weights[name].append(w)
            if name == "normalized" or name.startswith("shuffle"):
                err = (head_gain(s, multiplier) - 1).abs().squeeze(-1)
                # Compare the actual edited VO with the unscaled VO at the stored precision.
                out = w.reshape(-1, s.shape[0], s.shape[-1]).permute(1, 2, 0).double()
                measured = (u @ out).norm(dim=(-2, -1))
                relative = ((measured-original) / original.clamp_min(1e-30)).abs()
                assert relative.max() < 2e-5 and err.max() < 1e-6, (name, relative.max(), err.max())
                errors[name] = relative.cpu().tolist()
        for h in range(a.shape[0]):
            diagnostics.append(dict(layer=layer, head=h, gain=float(gain[h, 0]),
                                    identity_svd_relative_error=float(svd_error[h]),
                                    at_floor=int((a[h] == 0.8).sum()), rank=a.shape[-1],
                                    norm_relative_error={n: val[h] for n, val in errors.items()}))
    return weights, diagnostics


def run_tail(model, blocks, x, classifier, weights=None):
    for i, block in enumerate(blocks):
        if weights is not None:
            block.attn.o_lin.weight.copy_(weights[i])
        x = block(x)
    pooled, _ = model._pool(x)
    return classifier(model.proj(pooled))


@torch.inference_mode()
def run(dataset):
    final = RESULTS / f"{dataset}-predictions.csv"
    if final.exists():
        print("Already completed", dataset, flush=True)
        return
    exp = runpy.run_path(str(ENTRY))
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    if dataset == "cars":
        data = StanfordCarsDataset(DATA_ROOT, "test", transform=transform, download=False)
        templates = STANFORD_CARS_TEMPLATES
    else:
        data, templates = exp["get_dataset"](exp["get_parser"]().parse_args(["--dataset", dataset]), transform)
    assert len(data) == N_IMAGES[dataset]
    classifier = sith.create_classification_head(clip, classes=data.classes, templates=templates, device="cuda")
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    concepts = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf8").splitlines()
    factors = task_scales(clip, data.classes, dictionary, concepts)
    del dictionary, concepts
    model = clip.image_encoder
    assert model.transformer.batch_first
    blocks = model.transformer.resblocks
    native_tail = copy.deepcopy(blocks[20:])
    replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=list(LAYERS))
    decomps = []
    for block in blocks[20:]:
        attn = block.attn
        attn.fold_value_bias()
        folded_vo = attn.get_vo_matrix()
        folded_norm = folded_vo.double().norm(dim=(-2, -1))
        u, s, vh = sith.linalg.svd(folded_vo, topk=attn.head_dim)
        attn.v_lin.weight.copy_(u.transpose(1, 2).reshape_as(attn.v_lin.weight))
        decomps.append((attn, s, vh, folded_norm))
    weights, diagnostics = make_trials(decomps, factors)
    constant = weights.pop("constant_check")
    paths = data._dataset._image_files if dataset == "aircraft" else data._files
    ids = [Path(p).as_posix() for p in paths]
    assert len(set(ids)) == len(data)
    partial = final.with_suffix(".partial.csv")
    fields = ["image_id", "label", "openclip", *weights]
    done = 0
    if partial.exists():
        with partial.open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            assert fields == reader.fieldnames
            for done, row in enumerate(reader, 1):
                assert row["image_id"] == ids[done-1] and int(row["label"]) == data.labels[done-1]
                assert all(0 <= int(row[k]) < len(data.classes) for k in fields[2:])
    assert done % 8 == 0 or done == len(data)
    loader = DataLoader(Subset(data, range(done, len(data))), batch_size=8, shuffle=False,
                        num_workers=0, pin_memory=True)
    with partial.open("a", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(fields)
        for images, labels in loader:
            prefix = model._embeds(images.cuda())
            for block in blocks[:20]:
                prefix = block(prefix)
            native = run_tail(model, native_tail, prefix, classifier)
            predictions = [native.argmax(-1)]
            for name, trial in weights.items():
                logits = run_tail(model, blocks[20:], prefix, classifier, trial)
                if done == 0 and name == "identity":
                    check = run_tail(model, blocks[20:], prefix, classifier, constant)
                    torch.testing.assert_close(check, logits, rtol=1e-5, atol=1e-5)
                    payload = dict(heads=diagnostics, classes=data.classes,
                                   check_batch=len(labels), constant_vs_identity_logits_max=float((check-logits).abs().max()))
                    (RESULTS / f"{dataset}-checks.json").write_text(json.dumps(payload, indent=2))
                predictions.append(logits.argmax(-1))
            pred = torch.stack(predictions, dim=1).cpu().tolist()
            writer.writerows([ids[done+i], int(y), *p] for i, (y, p) in enumerate(zip(labels, pred, strict=True)))
            done += len(labels)
            f.flush()
            if done % 256 == 0 or done == len(data):
                print(f"{dataset} {done}/{len(data)}", flush=True)
    assert done == len(data)
    partial.replace(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", choices=list(N_IMAGES), nargs="+")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    RESULTS.mkdir(exist_ok=True)
    freeze()
    if not args.check_inputs:
        for name in args.datasets:
            print("Starting", name, flush=True)
            run(name)
