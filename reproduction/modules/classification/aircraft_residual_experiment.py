"""Separate the directions and norms of FGVC-Aircraft attention head outputs."""

import argparse
import copy
import csv
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import open_clip
import sith
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sith.datasets import FGVCAircraftDataset
from sith.modeling import MultiheadAttention, replace_attn
from sith.prompts.openai import FGVC_AIRCRAFT_TEMPLATES
from torch.utils.data import DataLoader, Subset

from cached_benchmarks import DATA, MODEL, WEIGHTS, read_tensor
from head_norm_analysis import paired_intervals
from head_norm_experiment import LAYERS, SEEDS, digest, head_gain, run_tail
from paths import DATA_ROOT, RUN, TOOLS, recorded_path, source_commit
from random_control import task_scales


BATCH_SIZE = 8
REPLICATES = 10000
BOOTSTRAP_SEED = 20261204
MAJORITY = 0.5
EQUIVALENCE_PP = 0.30
MECHANISM = ("identity", "sith", "magnitude_only", "restore_magnitude", "semantic_sith")


@dataclass(frozen=True)
class Evaluation:
    split: str

    @property
    def count(self):
        return {"test": 3333, "train": 3334}[self.split]

    @property
    def seeds(self):
        return SEEDS if self.split == "test" else tuple(range(30))

    @property
    def shuffles(self):
        return tuple(f"matched_shuffle_{seed}" for seed in self.seeds)

    @property
    def practical(self):
        return self.split == "train"

    @property
    def arms(self):
        return (*MECHANISM, *self.shuffles, *(
            ("openclip", "np_sith", *(f"weight_{name}" for name in self.shuffles)) if self.practical else ()
        ))

    @property
    def fields(self):
        return ("image_id", "label", *self.arms, *(f"rms_ratio_l{i}" for i in LAYERS))


def save_json(path, payload):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    staging.replace(path)


def freeze(out, reference, evaluation, audit):
    manifest = json.loads((TOOLS.parent / "extensions/recorded-inputs.json").read_text())
    checkpoint = hf_hub_download(
        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "model.safetensors",
        revision="1627032197142fbe2a7cfec626f4ced3ae60d07a", local_files_only=True,
    )
    if digest(checkpoint) != manifest["weight_sha256"]:
        raise ValueError("The cached checkpoint differs from the reference checkpoint")
    fingerprints = {
        key: digest(recorded_path(key))
        for key in manifest["head-normalization"]
        if "fgvc-aircraft" in key or "conceptnet" in key
    }
    if any(value != manifest["head-normalization"][key] for key, value in fingerprints.items()):
        raise ValueError("An Aircraft input differs from the recorded protocol")
    split_key = f"data/fgvc-aircraft-2013b/data/images_variant_{evaluation.split}.txt"
    fingerprints[split_key] = digest(recorded_path(split_key))
    if evaluation.practical:
        audit_record = json.loads(audit.read_text(encoding="utf8"))
        if (audit_record["train_manifest_sha256"] != fingerprints[split_key]
                or audit_record["split_counts"]["train"] != evaluation.count
                or any(audit_record["split_overlaps"].values())
                or any(item["overlap_with_train"] for item in audit_record["prior_predictions"])):
            raise ValueError("The holdout audit is inconsistent with the current input or found overlap")
    protocol = dict(
        dataset=f"FGVC-Aircraft {evaluation.split}", analysis_scope=(
            "confirmation on new image IDs relative to the audited local experiments"
            if evaluation.practical else "diagnostic on a previously inspected test split"
        ),
        image_count=evaluation.count, batch_size=BATCH_SIZE, model=MODEL, pretrained=WEIGHTS,
        precision="high", layers=list(LAYERS), floor=0.8, offset=0.3, class_sparsity=10,
        seeds=list(evaluation.seeds), majority=MAJORITY, equivalence_pp=EQUIVALENCE_PP,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=REPLICATES,
        checkpoint_sha256=manifest["weight_sha256"], input_sha256=fingerprints,
        reference_predictions_sha256=digest(reference) if reference else None,
        holdout_audit_sha256=digest(audit) if audit else None,
        script_sha256=digest(__file__), prompt_sha256=digest(sys.modules["sith.prompts.openai"].__file__),
        git_head=source_commit(), torch=torch.__version__, open_clip=open_clip.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), python=sys.version,
        targets="Unchanged Identity/SITH reference forwards, indexed by image/layer/head/token",
        random_control="Within-head shuffled SITH factors, projected to match the final VO norm "
                       "and VO edit distance, with nonnegative spectra and Identity output norms.",
        weight_only_comparison="NP-SITH vs SITH, OpenCLIP, and matched shuffles without activation targets",
        openclip_noninferiority_margin_pp=-EQUIVALENCE_PP,
    )
    path = out / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf8"))
        previous.pop("locked_utc")
        if protocol != previous:
            raise ValueError(f"Protocol changed. Use a new output directory: {out}")
    else:
        save_json(path, {"locked_utc": datetime.now(timezone.utc).isoformat(), **protocol})
    print(f"Verified checkpoint/inputs and locked protocol in {out}", flush=True)


def match_spectrum(original, factors, edited, generator):
    """Use the shuffled tangent direction at the original spectrum on its norm sphere."""
    baseline = original.double().cpu()
    target = edited.double().cpu()
    coefficients = factors.double().cpu()
    matched = baseline.clone()
    rejected = 0
    for head, (base, factor, goal) in enumerate(zip(baseline, coefficients, target, strict=True)):
        radius = base.norm()
        if radius == 0:
            continue
        unit = base / radius
        chord = (goal / goal.norm() - unit).norm()
        if chord < 1e-12:
            continue
        cosine = 1 - chord.square() / 2
        sine = chord * (1 - chord.square() / 4).sqrt()
        for _ in range(256):
            candidate = base * factor[torch.randperm(factor.numel(), generator=generator)]
            tangent = candidate - candidate.dot(unit) * unit
            if tangent.norm() > 1e-12 * radius:
                trial = radius * (cosine * unit + sine * F.normalize(tangent, dim=0))
                if trial.min() >= 0:
                    matched[head] = trial
                    break
            rejected += 1
        else:
            raise ValueError(f"No admissible shuffle for head {head}")
    return matched.to(original), rejected


class HeadOutput:
    """Measure post-projection head norms and rescale each head before the shared sum/bias."""

    def __init__(self, attn, left, spectrum, right, factors, generators):
        self.spectra = {"identity": spectrum, "sith": spectrum * factors}
        normalized = spectrum * (factors / head_gain(spectrum, factors))
        self.spectra["normalized"] = normalized
        self.rejected = 0
        shuffle_names = tuple(generators)
        for name, generator in generators.items():
            self.spectra[name], rejected = match_spectrum(spectrum, factors, normalized, generator)
            self.rejected += rejected
        right_gram = right.double() @ right.double().mT
        self.gram_correction = (right_gram - torch.eye(right.shape[-2], device=right.device)).float()
        left_gram = left.double().mT @ left.double()
        weight_gram = left_gram * right_gram

        def weight_norm(values):
            values = values.double()
            return torch.einsum("hd,hde,he->h", values, weight_gram, values).sqrt()

        baseline_norm = weight_norm(spectrum)
        target_delta = weight_norm(normalized - spectrum)
        norm_error = torch.stack(
            [(weight_norm(self.spectra[name]) - baseline_norm).abs() for name in ("normalized", *shuffle_names)]
        ) / baseline_norm.clamp_min(1e-30)
        delta_error = torch.stack([
            (weight_norm(self.spectra[name] - spectrum) - target_delta).abs() for name in shuffle_names
        ]) / baseline_norm.clamp_min(1e-30)
        self.match_errors = {
            "relative_to_baseline_vo_norm": float(norm_error.max()),
            "delta_distance_error_relative_to_baseline_vo_norm": float(delta_error.max()),
        }
        if max(self.match_errors.values()) > 2e-5:
            raise ValueError(f"Weight controls did not match: {self.match_errors}")
        self.weights = {
            name: (values.unsqueeze(-1) * right).permute(2, 0, 1).reshape_as(attn.o_lin.weight).contiguous()
            for name, values in self.spectra.items()
        }
        self.attn = attn
        self.max_scale_error = torch.zeros((), device=spectrum.device)
        self.explicit_error = torch.zeros_like(self.max_scale_error)
        self.explicit_output_error = torch.zeros_like(self.max_scale_error)
        self.explicit_scaled_error = torch.zeros_like(self.max_scale_error)
        self.hook = attn.o_lin.register_forward_pre_hook(self.pre_projection)

    def set_arm(self, name, target=None, check=False, measure=True):
        self.attn.o_lin.weight.copy_(self.weights[name])
        self.spectrum = self.spectra[name]
        self.target = target
        self.check = check
        self.measure = measure
        self.norms = None

    def pre_projection(self, module, args):
        if not self.measure:
            return None
        flat = args[0]
        heads = flat.unflatten(-1, self.spectrum.shape)
        coefficients = heads * self.spectrum
        # Evaluate the diagonal part in FP32 and use matmul only for the small
        # correction, so reduced-precision GEMM cannot round the dominant term.
        norm = coefficients.square().sum(dim=-1) + torch.einsum(
            "bthd,hde,bthe->bth", coefficients, self.gram_correction, coefficients,
        )
        self.norms = norm.clamp_min(0).sqrt()
        if self.check:
            blocks = module.weight.unflatten(1, self.spectrum.shape).permute(1, 2, 0).double()
            writes = torch.einsum("bthd,hde->bthe", heads[:, :8].double(), blocks)
            explicit_norm = writes.norm(dim=-1)
            error = ((explicit_norm - self.norms[:, :8]).abs() / explicit_norm.clamp_min(1e-12)).max()
            self.explicit_error = torch.maximum(self.explicit_error, error)
            merged = writes.sum(dim=-2) + module.bias
            linear = F.linear(flat[:, :8].double(), module.weight.double(), module.bias.double())
            self.explicit_output_error = torch.maximum(self.explicit_output_error, (merged - linear).abs().max())
        if self.target is None:
            return None
        scale = self.target / self.norms.clamp_min(1e-12)
        scale = torch.where(self.target == self.norms, 1.0, scale)
        achieved = self.norms * scale
        error = ((achieved - self.target).abs() / self.target.clamp_min(1e-12)).max()
        self.max_scale_error = torch.maximum(self.max_scale_error, error)
        if self.check:
            actual = explicit_norm * scale[:, :8]
            target = self.target[:, :8]
            error = ((actual - target).abs() / target.clamp_min(1e-12)).max()
            self.explicit_scaled_error = torch.maximum(self.explicit_scaled_error, error)
        return ((heads * scale.unsqueeze(-1)).flatten(2),)


def evaluate_tail(blocks, controls, model, classifier, prefix, name, targets=None, check=False, measure=True):
    x = prefix
    magnitudes = []
    for i, (block, control) in enumerate(zip(blocks, controls, strict=True)):
        control.set_arm(name, None if targets is None else targets[i], check=check, measure=measure)
        x = block(x)
        magnitudes.append(control.norms)
    pooled, _ = model._pool(x)
    return classifier(model.proj(pooled)), magnitudes


def read_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def run(out, reference, smoke, evaluation):
    print("Loading OpenCLIP and building the Aircraft classifier", flush=True)
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    data = FGVCAircraftDataset(DATA_ROOT, evaluation.split, transform=transform, download=False)
    ids = [Path(path).name for path in data._dataset._image_files]
    if len(data) != evaluation.count or len(set(ids)) != evaluation.count:
        raise ValueError("Wrong size of Aircraft split")
    reference_rows = read_rows(reference) if reference else None
    if reference_rows is not None:
        for row, image, label in zip(reference_rows, ids, data.labels, strict=True):
            if Path(row["image_id"]).name != image or int(row["label"]) != label:
                raise ValueError(f"Reference image order or label differs at {image}")
    classifier = sith.create_classification_head(
        clip, classes=data.classes, templates=FGVC_AIRCRAFT_TEMPLATES, device="cuda",
    )
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    concepts = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf8").splitlines()
    factors = task_scales(clip, data.classes, dictionary, concepts)
    del dictionary, concepts
    model = clip.image_encoder
    blocks = model.transformer.resblocks
    assert model.transformer.batch_first
    native = copy.deepcopy(blocks[LAYERS[0]:]) if evaluation.practical else None
    replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=list(LAYERS))
    tail = blocks[LAYERS[0]:]
    controls = []
    generators = {name: torch.Generator().manual_seed(seed)
                  for name, seed in zip(evaluation.shuffles, evaluation.seeds, strict=True)}
    for block, factors_for_layer in zip(tail, factors, strict=True):
        attn = block.attn
        attn.fold_value_bias()
        left, spectrum, right = sith.linalg.svd(attn.get_vo_matrix(), topk=attn.head_dim)
        attn.v_lin.weight.copy_(left.transpose(1, 2).reshape_as(attn.v_lin.weight))
        controls.append(HeadOutput(attn, left, spectrum, right, factors_for_layer, generators))
    final = out / "aircraft-predictions.csv"
    partial = final.with_suffix(".partial.csv")
    previous = read_rows(partial) if partial.exists() and not smoke else []
    done = len(previous)
    for i, row in enumerate(previous):
        if row["image_id"] != ids[i] or int(row["label"]) != data.labels[i] or row != {
            field: row[field] for field in evaluation.fields
        } or any(not 0 <= int(row[arm]) < len(data.classes) for arm in evaluation.arms):
            raise ValueError(f"Cannot resume at invalid row {i + 1}")
    loader = DataLoader(Subset(data, range(done, BATCH_SIZE if smoke else evaluation.count)),
                        batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    print(f"Aircraft {evaluation.split}: {done}/{evaluation.count} restored predictions", flush=True)

    def evaluate_batch(images, labels, verify):
        prefix = model._embeds(images.cuda())
        for block in blocks[:LAYERS[0]]:
            prefix = block(prefix)

        def tail_forward(name, targets=None, check=False, measure=True):
            return evaluate_tail(tail, controls, model, classifier, prefix, name, targets, check, measure)

        identity, base_norms = tail_forward("identity", check=verify)
        sith_logits, sith_norms = tail_forward("sith", check=verify)
        magnitude_only, _ = tail_forward("identity", sith_norms)
        restored, _ = tail_forward("sith", base_norms, check=verify)
        semantic, _ = tail_forward("normalized", base_norms, check=verify)
        shuffled = [tail_forward(name, base_norms, check=verify and i == 0)[0]
                    for i, name in enumerate(evaluation.shuffles)]
        practical = []
        if native is not None:
            practical = [run_tail(model, native, prefix, classifier)] + [
                tail_forward(name, measure=False)[0] for name in ("normalized", *evaluation.shuffles)
            ]
        if verify:
            for control in controls:
                control.hook.remove()
            try:
                for arm, logits in (("identity", identity), ("sith", sith_logits)):
                    weights = [control.weights[arm] for control in controls]
                    reference_logits = run_tail(model, tail, prefix, classifier, weights)
                    torch.testing.assert_close(reference_logits, logits, atol=2e-6, rtol=2e-6)
                if practical:
                    for arm, logits in (("normalized", practical[1]), (evaluation.shuffles[0], practical[2])):
                        weights = [control.weights[arm] for control in controls]
                        reference_logits = run_tail(model, tail, prefix, classifier, weights)
                        torch.testing.assert_close(reference_logits, logits, atol=2e-6, rtol=2e-6)
            finally:
                for control in controls:
                    control.hook = control.attn.o_lin.register_forward_pre_hook(control.pre_projection)
            explicit = max(float(control.explicit_error) for control in controls)
            merge_error = max(float(control.explicit_output_error) for control in controls)
            scaled = max(float(control.explicit_scaled_error) for control in controls)
            if max(explicit, scaled) > 1e-5 or merge_error > 1e-9:
                raise ValueError(f"Explicit head projection check failed: {explicit}, {scaled}, {merge_error}")
            print(f"Smoke: explicit head norm error {explicit:.2e}; projection sum error {merge_error:.2e}; "
                  f"normalized-vs-raw restored logits error {(restored-semantic).abs().max():.2e}", flush=True)
        predictions = torch.stack([x.argmax(-1) for x in (
            identity, sith_logits, magnitude_only, restored, semantic, *shuffled, *practical,
        )], 1)
        scores = predictions.cpu().tolist()
        if reference_rows is not None:
            for i, row in enumerate(scores):
                expected = [int(reference_rows[done+i][arm]) for arm in MECHANISM[:2]]
                if row[:2] != expected:
                    raise ValueError(f"Historical Identity/SITH predictions differ at {ids[done+i]}: {row[:2]} != {expected}")
        ratios = torch.stack([
            (edited.square().mean(dim=(1, 2)) / base.square().mean(dim=(1, 2))).sqrt()
            for edited, base in zip(sith_norms, base_norms, strict=True)
        ], dim=1).cpu().tolist()
        return [(ids[done+i], int(label), *score, *ratio) for i, (label, score, ratio)
                in enumerate(zip(labels, scores, ratios, strict=True))]

    def checks():
        return [
            dict(layer=layer, **control.match_errors, rejected_shuffles=control.rejected,
                 max_relative_activation_norm_error=float(control.max_scale_error),
                 explicit_relative_head_norm_error=float(control.explicit_error),
                 explicit_scaled_head_norm_error=float(control.explicit_scaled_error),
                 explicit_projection_sum_max_abs_error=float(control.explicit_output_error))
            for layer, control in zip(LAYERS, controls, strict=True)
        ]

    if smoke:
        evaluate_batch(*next(iter(loader)), verify=True)
        payload = checks()
        if max(row["max_relative_activation_norm_error"] for row in payload) > 1e-5:
            raise ValueError("Smoke intervention missed a reference magnitude")
        save_json(out / "smoke-checks.json", payload)
        print("Smoke passed: Identity/SITH logits match the reference forward", flush=True)
        return
    start_time = time.monotonic()
    with partial.open("a" if done else "w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        if not done:
            writer.writerow(evaluation.fields)
        for index, (images, labels) in enumerate(loader):
            batch = evaluate_batch(images, labels, verify=index == 0)
            payload = checks()
            if max(row["max_relative_activation_norm_error"] for row in payload) > 1e-5:
                raise ValueError("A head output could not reach its target magnitude")
            if index == 0:
                save_json(out / "smoke-checks.json", payload)
                print("Reference logits and activation checks passed", flush=True)
            writer.writerows(batch)
            stream.flush()
            done += len(batch)
            if done % 128 == 0 or done == evaluation.count:
                save_json(out / "activation-checks.json", payload)
                print(f"Aircraft {evaluation.split}: {done}/{evaluation.count} "
                      f"({time.monotonic() - start_time:.1f}s)", flush=True)
    if done != evaluation.count:
        raise ValueError(f"Only evaluated {done}/{evaluation.count} images")
    partial.replace(final)


def crossed_semantic_interval(semantic, shuffled):
    """Resample paired images and whole shuffle seeds independently."""
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    n, seeds = shuffled.shape
    differences = np.empty(REPLICATES)
    for start in range(0, REPLICATES, 100):
        chunk = differences[start:start+100]
        images = rng.integers(n, size=(len(chunk), n))
        seed_counts = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=len(chunk))
        randomized = np.einsum("bij,bj->bi", shuffled[images], seed_counts) / seeds
        chunk[:] = (semantic[images] - randomized).mean(axis=1) * 100
    return np.quantile(differences, [0.025, 0.975]).tolist()


def analyze(out, evaluation):
    rows = read_rows(out / "aircraft-predictions.csv")
    assert len(rows) == evaluation.count == len({row["image_id"] for row in rows})
    correct = {arm: np.array([r[arm] == r["label"] for r in rows], dtype=float) for arm in evaluation.arms}
    shuffled = np.column_stack([correct[arm] for arm in evaluation.shuffles])
    identity, sith, magnitude_only, restored, semantic = (correct[key] for key in MECHANISM)
    drop = identity - sith
    induced = identity - magnitude_only
    recovered = restored - sith
    contrasts = dict(
        original_drop=drop, drop_from_changing_magnitude=induced, recovery_from_restoring_magnitude=recovered,
        induced_drop_above_half=induced-MAJORITY*drop, recovery_above_half=recovered-MAJORITY*drop,
        direction_change_at_original_magnitude=restored-identity,
        direction_change_at_sith_magnitude=sith-magnitude_only,
        direction_magnitude_interaction=(sith-magnitude_only)-(restored-identity),
        semantic_minus_matched_shuffle=semantic-shuffled.mean(axis=1),
    )
    if evaluation.practical:
        np_sith = correct["np_sith"]
        weight_shuffled = np.column_stack([correct[f"weight_{arm}"] for arm in evaluation.shuffles])
        contrasts.update(
            np_sith_minus_sith=np_sith-sith,
            np_sith_minus_openclip=np_sith-correct["openclip"],
            np_sith_minus_weight_shuffle=np_sith-weight_shuffled.mean(axis=1),
            sith_minus_openclip=sith-correct["openclip"],
        )
    matrix = np.column_stack(list(contrasts.values()))
    low, high = paired_intervals(matrix, np.random.default_rng(BOOTSTRAP_SEED), REPLICATES)
    summary = {
        "image_count": evaluation.count,
        "accuracies": {arm: {"correct": int(x.sum()), "top1_pct": float(100*x.mean())}
                       for arm, x in correct.items()},
        "matched_shuffle_mean_top1_pct": float(100 * shuffled.mean()),
        "paired_contrasts_pp": {
            key: {"estimate": float(100*matrix[:,i].mean()), "ci95_images": [low[i], high[i]]}
            for i, key in enumerate(contrasts)
        },
        "semantic_ci95_images_and_shuffle_seeds_pp": crossed_semantic_interval(semantic, shuffled),
        "fraction_of_drop_reproduced": float(induced.sum()/drop.sum()) if drop.sum() > 0 else None,
        "fraction_of_drop_recovered": float(recovered.sum()/drop.sum()) if drop.sum() > 0 else None,
        "mean_per_image_rms_head_output_ratio": {
            f"layer_{i}": float(np.mean([float(row[f"rms_ratio_l{i}"]) for row in rows])) for i in LAYERS
        },
    }
    if evaluation.practical:
        summary.update(
            weight_shuffle_mean_top1_pct=float(100 * weight_shuffled.mean()),
            weight_control_ci95_images_and_shuffle_seeds_pp=crossed_semantic_interval(np_sith, weight_shuffled),
        )
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--reference", type=Path, help="Archived Aircraft test head-norm predictions")
    parser.add_argument("--holdout-audit", type=Path, help="Local holdout history audit for the train split")
    parser.add_argument("--out", type=Path, default=RUN / "sith-aircraft-residual")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    evaluation = Evaluation(args.split)
    if args.split == "test" and not args.reference:
        parser.error("--reference is required for the archived test evaluation")
    if args.split == "train" and (not args.holdout_audit or args.reference):
        parser.error("The train evaluation requires --holdout-audit and uses its own reference forwards")
    if (args.out / "aircraft-predictions.csv").exists() and not args.smoke:
        protocol = json.loads((args.out / "protocol.json").read_text(encoding="utf8"))
        if protocol["dataset"] != f"FGVC-Aircraft {args.split}":
            parser.error("The existing output belongs to a different split")
        analyze(args.out, evaluation)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    freeze(args.out, args.reference, evaluation, args.holdout_audit)
    run(args.out, args.reference, args.smoke, evaluation)
    if not args.smoke:
        analyze(args.out, evaluation)


if __name__ == "__main__":
    main()
