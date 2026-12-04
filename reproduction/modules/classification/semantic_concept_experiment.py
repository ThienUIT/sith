"""Compare task concepts with matched wrong-task and within-band controls."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import open_clip
import sith
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sith.datasets import CUB200Dataset, FGVCAircraftDataset, StanfordCarsDataset
from sith.modeling import MultiheadAttention, replace_attn
from sith.prompts.openai import FGVC_AIRCRAFT_TEMPLATES, STANFORD_CARS_TEMPLATES
from sith.sdl import coherent_orthogonal_matching_pursuit
from torch.utils.data import DataLoader, Subset

from aircraft_residual_experiment import (
    BATCH_SIZE, BOOTSTRAP_SEED, EQUIVALENCE_PP, LAYERS, HeadOutput,
    crossed_semantic_interval, evaluate_tail, read_rows, save_json,
)
from cached_benchmarks import DATA, MODEL, WEIGHTS, read_tensor
from head_norm_analysis import paired_intervals
from head_norm_experiment import digest, run_tail
from paths import DATA_ROOT, TOOLS, recorded_path, source_commit
from random_control import task_scales


BAND_SIZE = 16
WRONG = tuple(f"wrong_{i:02d}" for i in range(10))
BAND = tuple(f"band_{i:02d}" for i in range(30))
CONTROLS = (*WRONG, *BAND)
ARMS = ("identity", "concept", *CONTROLS)
FIELDS = ("image_id", "label", *ARMS)


class CarsHoldout(StanfordCarsDataset):
    """Use the complete official training-image partition for frozen evaluation."""

    def __init__(self, root, split, *, transform=None, download=False):
        if split != "train+val":
            raise ValueError("Wrong Cars holdout partition")
        super().__init__(root, "train", transform=transform, download=download)
        validation = StanfordCarsDataset(root, "val", transform=transform, download=download)
        self._files.extend(validation._files)
        self._labels.extend(validation.labels)


DATASETS = {
    "aircraft": (FGVCAircraftDataset, "train", FGVC_AIRCRAFT_TEMPLATES, 3334),
    "cars": (StanfordCarsDataset, "test", STANFORD_CARS_TEMPLATES, 8041),
    "cars-holdout": (CarsHoldout, "train+val", STANFORD_CARS_TEMPLATES, 8144),
}


def make_dataset(name, transform=None):
    constructor, split, _, _ = DATASETS[name]
    return constructor(DATA_ROOT, split, transform=transform, download=False)


def task_bank(clip, classes, dictionary, concepts):
    tokens = sith.get_tokenizer(MODEL)(classes).cuda()
    text = F.normalize(clip.encode_text(tokens), dim=-1)
    exclusions = set(classes)
    source = torch.tensor([i for i, c in enumerate(concepts) if c not in exclusions])
    atoms = dictionary[source].cuda()
    included = torch.zeros(len(atoms), device="cuda", dtype=torch.bool)
    for batch in text.split(8):
        codes = coherent_orthogonal_matching_pursuit(batch, atoms, max_sparsity=10, coh=0.3)
        included |= codes.any(dim=0)
    return source[included.cpu()]


def concept_scales(dictionary, banks, *, clamp=True):
    """Score directions against one or more concept banks of the same size."""
    atoms = [dictionary[bank].cuda() for bank in banks]
    by_bank = [[] for _ in banks]
    for layer in LAYERS:
        dec = read_tensor(DATA / f"decompositions/layer-{layer}_right_foldln_conceptnet_comp-0.3_sparsity-5.pt")
        encoding = dictionary[dec["indices"]].cuda()
        scores = dec["scores"].cuda()
        for task, scales in zip(atoms, by_bank, strict=True):
            similarities = (encoding @ task.T).amax(-1)
            importance = (similarities * scores).sum(-1) + 0.3
            scales.append(importance.clamp_min(0.8) if clamp else importance)
    return by_bank


def reorder_bands(values, rank):
    shape = (values.shape[0], -1, BAND_SIZE)
    coefficients = values.reshape(shape)
    index = rank.reshape(shape).argsort(dim=-1, stable=True)
    return torch.empty_like(coefficients).scatter_(-1, index, coefficients.sort(dim=-1).values).reshape_as(values)


class MatchedSpectrum:
    """Set a candidate's angle to match the edit length at the original VO norm."""

    def __init__(self, original, target):
        self.baseline = original.double().cpu()
        self.target = target.double().cpu()
        self.radius = self.baseline.norm(dim=-1, keepdim=True)
        self.unit = self.baseline / self.radius.clamp_min(1e-30)
        chord = (F.normalize(self.target, dim=-1) - self.unit).norm(dim=-1, keepdim=True)
        self.cosine = 1 - chord.square() / 2
        self.sine = chord * (1 - chord.square() / 4).sqrt()
        self.active = (self.radius > 0) & (chord > 1e-12)

    def project(self, assignment):
        proposed = self.baseline * assignment.double().cpu()
        tangent = proposed - (proposed*self.unit).sum(dim=-1, keepdim=True) * self.unit
        tangent_norm = tangent.norm(dim=-1, keepdim=True)
        trial = self.radius * (self.cosine*self.unit + self.sine*F.normalize(tangent, dim=-1))
        good = (tangent_norm > 1e-12*self.radius) & (trial.amin(dim=-1, keepdim=True) >= 0)
        valid = good | ~self.active
        return torch.where(self.active, trial, self.baseline), bool(valid.all())


def shuffle_bands(factors, projection, generator):
    bands = factors.cpu().reshape(factors.shape[0], -1, BAND_SIZE)
    for attempt in range(256):
        indexes = torch.rand(bands.shape, generator=generator).argsort(-1)
        assigned = bands.gather(-1, indexes).reshape_as(factors)
        edited, valid = projection.project(assigned)
        if valid:
            return assigned, edited, attempt
    raise ValueError("No admissible within-band shuffle after 256 pre-inference draws")


def install_controls(control, left, right, factors, candidates):
    original = control.spectra["identity"]
    true_edit = control.spectra["normalized"] - original
    gram = (left.double().mT @ left.double()) * (right.double() @ right.double().mT)

    def vo_norm(s):
        return torch.einsum("hd,hde,he->h", s.double(), gram, s.double()).sqrt()

    baseline_norm = vo_norm(original).clamp_min(1e-30)
    edit_norm = vo_norm(true_edit)
    true_bands = true_edit.square().unflatten(-1, (-1, BAND_SIZE)).sum(-1)
    true_bands /= true_bands.sum(-1, keepdim=True).clamp_min(1e-30)
    diagnostics = {}
    for name, (assignment, spectrum) in candidates.items():
        spectrum = spectrum.to(original)
        if not torch.equal(assignment.cpu().unflatten(-1, (-1, BAND_SIZE)).sort(dim=-1).values,
                           factors.cpu().unflatten(-1, (-1, BAND_SIZE)).sort(dim=-1).values):
            raise ValueError(f"Within-band factor multiset differs: {name}")
        this_edit = spectrum - original
        this_bands = this_edit.square().unflatten(-1, (-1, BAND_SIZE)).sum(-1)
        this_bands /= this_bands.sum(-1, keepdim=True).clamp_min(1e-30)
        diagnostics[name] = {
            "changed_factor_positions": int((assignment.cpu() != factors.cpu()).sum()),
            "relative_vo_norm_error": float(((vo_norm(spectrum) - baseline_norm).abs()/baseline_norm).max()),
            "relative_vo_edit_error": float(((vo_norm(this_edit) - edit_norm).abs()/baseline_norm).max()),
            "mean_band_edit_energy_redistribution": float((this_bands-true_bands).abs().sum(-1).mean()/2),
        }
        if max(diagnostics[name][key] for key in ("relative_vo_norm_error", "relative_vo_edit_error")) > 2e-5:
            raise ValueError(f"Control did not match the VO constraints: {name} {diagnostics[name]}")
        control.spectra[name] = spectrum
        control.weights[name] = (spectrum.unsqueeze(-1) * right).permute(2, 0, 1).reshape_as(
            control.attn.o_lin.weight
        ).contiguous()
    return diagnostics


def verify_inputs(dataset):
    manifest = json.loads((TOOLS.parent / "extensions/recorded-inputs.json").read_text())
    checkpoint = hf_hub_download(
        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "model.safetensors",
        revision="1627032197142fbe2a7cfec626f4ced3ae60d07a", local_files_only=True,
    )
    if digest(checkpoint) != manifest["weight_sha256"]:
        raise ValueError("Wrong OpenCLIP checkpoint")
    hashes = {key: digest(recorded_path(key)) for key in manifest["head-normalization"]
              if "conceptnet" in key or (dataset.startswith("cars") and "stanford-cars" in key)}
    if any(hashes[key] != manifest["head-normalization"][key] for key in hashes):
        raise ValueError("A frozen input differs from the previous benchmark")
    if dataset == "aircraft":
        key = "data/fgvc-aircraft-2013b/data/images_variant_train.txt"
        hashes[key] = digest(recorded_path(key))
    return manifest["weight_sha256"], hashes


def lock(path, payload):
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        old.pop("locked_utc")
        if old != payload:
            raise ValueError("The run protocol changed; use a fresh output directory")
    else:
        save_json(path, {"locked_utc": datetime.now(timezone.utc).isoformat(), **payload})


def file_stems(dataset, name):
    paths = dataset._dataset._image_files if name == "aircraft" else dataset._files
    return [Path(path).name for path in paths]


@torch.inference_mode()
def run(name, out, reference, smoke, eligibility=None, pilot_banks=None):
    checkpoint_hash, hashes = verify_inputs(name)
    print(f"{name}: verified inputs; loading OpenCLIP", flush=True)
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    dataset = make_dataset(name, transform)
    expected_count = DATASETS[name][3]
    if eligibility:
        audit = json.loads(eligibility.read_text(encoding="utf8"))
        selected = set(audit["selected_relative_paths"])
        if (len(selected) != audit["selected_count"] or audit["duplicate_files_across_partitions"]
                or audit["overlap_with_archived_test"] or audit["split_sha256"] != hashes[
                    "data/stanford-cars/split_coop.csv"
                ]):
            raise ValueError("Cars holdout eligibility audit failed")
        root = DATA_ROOT / "stanford-cars"
        keep = [i for i, path in enumerate(dataset._files) if path.relative_to(root).as_posix() in selected]
        expected_count = len(selected)
        dataset._files = [dataset._files[i] for i in keep]
        dataset._labels = [dataset.labels[i] for i in keep]
    ids = file_stems(dataset, name)
    if len(dataset) != expected_count or len(set(ids)) != len(dataset):
        raise ValueError("Unexpected dataset size or duplicate image IDs")
    references = read_rows(reference) if reference else None
    if references is not None:
        for i, (row, image, label) in enumerate(zip(references, ids, dataset.labels, strict=True)):
            if Path(row["image_id"]).name != image or int(row["label"]) != label:
                raise ValueError(f"Archived prediction order differs at row {i} for {image}")
    classifier = sith.create_classification_head(
        clip, classes=dataset.classes, templates=DATASETS[name][2], device="cuda",
    )
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    concepts = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf8").splitlines()
    real_bank = task_bank(clip, dataset.classes, dictionary, concepts)
    factors = concept_scales(dictionary, [real_bank])[0]
    reference_factors = task_scales(clip, dataset.classes, dictionary, concepts)
    for observed, expected in zip(factors, reference_factors, strict=True):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    other = "cars" if name == "aircraft" else "aircraft"
    donor_classes = make_dataset(other).classes
    donor_bank = task_bank(clip, donor_classes, dictionary, concepts)
    pool_source = other
    if len(donor_bank) <= len(real_bank):
        bird_classes = CUB200Dataset(DATA_ROOT, "test").classes
        donor_classes = sorted(set(donor_classes).union(bird_classes))
        donor_bank = task_bank(clip, donor_classes, dictionary, concepts)
        pool_source += "+cub"
    if len(donor_bank) <= len(real_bank):
        raise ValueError(f"Wrong-task bank is too small: {len(donor_bank)} vs {len(real_bank)}")
    print(f"{name}: matched concept cardinality {len(real_bank)} from a pool of {len(donor_bank)} "
          f"({pool_source})", flush=True)

    model = clip.image_encoder
    blocks = model.transformer.resblocks
    assert model.transformer.batch_first
    replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=list(LAYERS))
    tail = blocks[LAYERS[0]:]
    layers = []
    for layer, block, scales in zip(LAYERS, tail, factors, strict=True):
        attn = block.attn
        attn.fold_value_bias()
        left, spectrum, right = sith.linalg.svd(attn.get_vo_matrix(), topk=attn.head_dim)
        attn.v_lin.weight.copy_(left.transpose(1, 2).reshape_as(attn.v_lin.weight))
        # Retain one legacy full-head control for the projection's existing QA checks.
        control = HeadOutput(attn, left, spectrum, right, scales, {"legacy": torch.Generator().manual_seed(0)})
        layers.append((layer, control, left, right, scales, MatchedSpectrum(spectrum, control.spectra["normalized"])))
    controls = [row[1] for row in layers]

    assignments = [dict() for _ in layers]
    bank_records = {}
    for name_wrong, seed in zip(WRONG, range(10), strict=True):
        generator = torch.Generator().manual_seed(1000+seed)
        for attempt in range(256):
            bank = donor_bank[torch.randperm(len(donor_bank), generator=generator)[:len(real_bank)]].sort().values
            if any(bank.tolist() == record["ids"] for record in bank_records.values()):
                continue
            ranks = concept_scales(dictionary, [bank], clamp=False)[0]
            alternatives = []
            for (_, _, _, _, original, projection), rank in zip(layers, ranks, strict=True):
                assignment = reorder_bands(original, rank)
                spectrum, valid = projection.project(assignment)
                alternatives.append((assignment, spectrum, valid))
            if all(row[2] for row in alternatives):
                bank_records[name_wrong] = {"seed": 1000+seed, "rejected_draws": attempt, "ids": bank.tolist()}
                for mapping, (assignment, spectrum, _) in zip(assignments, alternatives, strict=True):
                    mapping[name_wrong] = (assignment, spectrum)
                break
        else:
            raise ValueError(f"Could not find an admissible wrong-task bank for {name_wrong}")
    band_generators = {arm: torch.Generator().manual_seed(seed)
                       for seed, arm in enumerate(BAND)}
    diagnostics = {}
    for (layer, control, left, right, original, projection), mapping in zip(layers, assignments, strict=True):
        attempts = {}
        for arm, generator in band_generators.items():
            assignment, spectrum, rejected = shuffle_bands(original, projection, generator)
            mapping[arm] = assignment, spectrum
            attempts[arm] = rejected
        diag = install_controls(control, left, right, original, mapping)
        diagnostics[str(layer)] = {
            "informative_bands": int((original.unflatten(-1, (-1, BAND_SIZE)).amax(-1)
                                      != original.unflatten(-1, (-1, BAND_SIZE)).amin(-1)).sum()),
            "total_bands": original.numel()//BAND_SIZE, "control_errors": diag,
            "band_rejected_draws": attempts,
        }
    fixed_banks = {
        "right": {"ids": real_bank.tolist(), "concepts": [concepts[i] for i in real_bank.tolist()]},
        "wrong_source": pool_source, "source_classes": list(donor_classes),
        "wrong_pool_size": len(donor_bank),
        "wrong": {k: {**v, "concepts": [concepts[i] for i in v["ids"]]} for k, v in bank_records.items()},
    }
    bank_path = out / "concept-banks.json"
    if pilot_banks is not None and json.loads(pilot_banks.read_text(encoding="utf8")) != fixed_banks:
        raise ValueError("Cars holdout concept banks differ from the pilot")
    if bank_path.exists() and json.loads(bank_path.read_text(encoding="utf8")) != fixed_banks:
        raise ValueError("Concept banks changed between runs")
    save_json(bank_path, fixed_banks)
    lock(out / "protocol.json", dict(
        dataset=name, split=DATASETS[name][1], scope=(
            "Cars transfer confirmation on the audited training-image partition"
            if eligibility else "pilot on previously inspected local datasets"
        ),
        image_count=len(dataset), image_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        checkpoint_sha256=checkpoint_hash, input_sha256=hashes,
        reference_sha256=digest(reference) if reference else None,
        split_eligibility_sha256=digest(eligibility) if eligibility else None,
        pilot_banks_sha256=digest(pilot_banks) if pilot_banks else None,
        runner_sha256=digest(__file__), source_commit=source_commit(), banks_sha256=digest(bank_path),
        model=MODEL, weights=WEIGHTS, precision="high", batch_size=BATCH_SIZE, layers=list(LAYERS),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        open_clip=open_clip.__version__, band_size=BAND_SIZE, wrong_banks=len(WRONG), band_seeds=list(range(30)),
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=10000, practical_margin_pp=EQUIVALENCE_PP,
        wrong_rank="Order by unclipped wrong-task relevance to avoid ties from the coefficient floor",
        estimand="equal mean top-1 difference against the ten selected wrong-task banks; "
                 "uncertainty resamples paired images and whole control draws",
    ))
    save_json(out / "weight-checks.json", diagnostics)
    del dictionary, factors, reference_factors
    print(f"{name}: protocol and 40 controls locked before image inference", flush=True)

    def evaluate(images, start, verify):
        prefix = model._embeds(images.cuda())
        for block in blocks[:LAYERS[0]]:
            prefix = block(prefix)
        identity, target = evaluate_tail(tail, controls, model, classifier, prefix, "identity", check=verify)
        concept, _ = evaluate_tail(tail, controls, model, classifier, prefix, "normalized", target, verify)
        other_logits = [evaluate_tail(tail, controls, model, classifier, prefix, arm, target,
                                      verify and arm in (WRONG[0], BAND[0]))[0] for arm in CONTROLS]
        scored = torch.stack([x.argmax(-1) for x in (identity, concept, *other_logits)], dim=1).cpu().tolist()
        if references is not None:
            for i, prediction in enumerate(scored):
                row = references[start+i]
                if prediction[0] != int(row["identity"]):
                    raise ValueError(f"Archived identity differs at {ids[start+i]}")
                if name == "aircraft" and prediction[1] != int(row["semantic_sith"]):
                    raise ValueError(f"Archived semantic treatment differs at {ids[start+i]}")
        if verify and name == "cars":
            np_sith, _ = evaluate_tail(tail, controls, model, classifier, prefix, "normalized", measure=False)
            if np_sith.argmax(-1).cpu().tolist() != [int(row["normalized"]) for row in references[start:start+len(images)]]:
                raise ValueError("Archived Cars weight-only predictions differed on the smoke batch")
        if verify and eligibility:
            for control in controls:
                control.hook.remove()
            try:
                original_logits = run_tail(model, tail, prefix, classifier,
                                           [control.weights["identity"] for control in controls])
                torch.testing.assert_close(original_logits, identity, atol=2e-6, rtol=2e-6)
            finally:
                for control in controls:
                    control.hook = control.attn.o_lin.register_forward_pre_hook(control.pre_projection)
        metrics = {
            "max_relative_activation_error": max(float(c.max_scale_error) for c in controls),
            "explicit_head_norm_relative_error": max(float(c.explicit_error) for c in controls),
            "explicit_scaled_head_norm_relative_error": max(float(c.explicit_scaled_error) for c in controls),
            "explicit_head_sum_absolute_error": max(float(c.explicit_output_error) for c in controls),
        }
        if not all(math.isfinite(x) and x < 1e-5 for x in metrics.values()):
            raise ValueError(f"Activation checks failed: {metrics}")
        return scored, metrics

    final = out / "predictions.csv"
    partial = out / "predictions.partial.csv"
    old_rows = read_rows(partial) if partial.exists() and not smoke else []
    for i, row in enumerate(old_rows):
        if (tuple(row) != FIELDS or row["image_id"] != ids[i]
                or int(row["label"]) != dataset.labels[i]
                or any(not 0 <= int(row[arm]) < len(dataset.classes) for arm in ARMS)):
            raise ValueError(f"Cannot resume after invalid row {i+1}")
    done = len(old_rows)
    end = min(BATCH_SIZE, len(dataset)) if smoke else len(dataset)
    loader = DataLoader(Subset(dataset, range(done, end)), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    if smoke:
        _, checks = evaluate(next(iter(loader))[0], 0, True)
        save_json(out / "smoke-checks.json", checks)
        return
    started = time.monotonic()
    print(f"{name}: {done}/{end} restored predictions", flush=True)
    with partial.open("a" if done else "w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        if not done:
            writer.writerow(FIELDS)
        for i, (images, labels) in enumerate(loader):
            scores, checks = evaluate(images, done, verify=i == 0)
            if i == 0:
                save_json(out / "smoke-checks.json", checks)
                print(f"{name}: reference parity and activation smoke passed", flush=True)
            writer.writerows((ids[done+j], int(label), *score)
                             for j, (label, score) in enumerate(zip(labels, scores, strict=True)))
            stream.flush()
            done += len(scores)
            if done % 256 == 0 or done == end:
                save_json(out / "activation-checks.json", checks)
                print(f"{name}: {done}/{end} ({time.monotonic()-started:.1f}s)", flush=True)
    if done != end:
        raise ValueError(f"Incomplete predictions: {done}/{end}")
    partial.replace(final)


def analyze(out, name):
    rows = read_rows(out / "predictions.csv")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf8"))
    if protocol["dataset"] != name:
        raise ValueError("Completed predictions belong to a different dataset")
    n = protocol["image_count"]
    if len(rows) != n or len(set(row["image_id"] for row in rows)) != n:
        raise ValueError("Invalid final prediction file")
    outcomes = {arm: np.array([row[arm] == row["label"] for row in rows], dtype=float) for arm in ARMS}
    result = {"dataset": name, "count": n, "top1": {arm: float(100*x.mean()) for arm, x in outcomes.items()}}
    for key, arms in (("concept_vs_wrong", WRONG), ("concept_vs_band_shuffle", BAND)):
        control = np.column_stack([outcomes[arm] for arm in arms])
        deltas = outcomes["concept"][:, None] - control
        average = deltas.mean(axis=1)
        low, high = paired_intervals(average[:, None], np.random.default_rng(BOOTSTRAP_SEED), 10000)
        estimates = {"delta_pp": float(100*average.mean()), "control_mean_top1": float(100*control.mean()),
                     "ci95_paired_images_pp": [float(low[0]), float(high[0])],
                     "ci95_images_and_controls_pp": crossed_semantic_interval(outcomes["concept"], control)}
        if key == "concept_vs_wrong":
            column_means = deltas.mean(axis=0)
            residual = float(np.square(deltas-average[:, None]-column_means[None, :]+deltas.mean()).sum()
                             / ((n-1)*(len(arms)-1)))
            v_image = max(0, statistics.variance(average)-residual/len(arms))
            v_control = max(0, statistics.variance(column_means)-residual/n)
            estimates["variance_components"] = dict(images=v_image, controls=v_control, interaction=residual)
            estimates["expected_ci95_halfwidth_pp"] = {
                str(size): float(196*math.sqrt(v_image/size+v_control/len(arms)+residual/(size*len(arms))))
                for size in (3334, 8041, 10000, 15000, 20000, 25000)
            }
        result[key] = estimates
    save_json(out / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "top1"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--holdout-audit", type=Path)
    parser.add_argument("--pilot-banks", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.dataset == "cars-holdout":
        if not args.holdout_audit or not args.pilot_banks or args.reference:
            parser.error("The Cars holdout requires --holdout-audit and --pilot-banks")
    elif not args.reference or args.holdout_audit or args.pilot_banks:
        parser.error("The two pilot evaluations require their own --reference predictions")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    if not (args.out / "predictions.csv").exists() or args.smoke:
        run(args.dataset, args.out, args.reference, args.smoke, args.holdout_audit, args.pilot_banks)
    if not args.smoke:
        analyze(args.out, args.dataset)


if __name__ == "__main__":
    main()
