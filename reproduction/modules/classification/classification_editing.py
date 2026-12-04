"""Rank VO directions by class discrimination and evaluate zero-shot top-1."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path

import numpy as np
import sith
import torch
import torch.nn.functional as F
from sith.datasets import (
    DescribableTexturesDataset, FGVCAircraftDataset, Flowers102Dataset, OxfordIIITPetDataset,
)
from sith.modeling import MultiheadAttention, replace_attn
from sith.prompts.openai import (
    DESCRIBABLE_TEXTURES_TEMPLATES, FGVC_AIRCRAFT_TEMPLATES, FLOWERS102_TEMPLATES,
    OXFORD_IIIT_PET_TEMPLATES,
)
from sith.sdl import coherent_orthogonal_matching_pursuit
from torch.utils.data import DataLoader, Subset

from cached_benchmarks import DATA, MODEL, OUT, WEIGHTS, read_tensor
from head_norm_analysis import paired_intervals
from head_norm_experiment import LAYERS, digest, head_gain, run_tail

from paths import DATA_ROOT, RUN, recorded_path

RESULT = RUN / "sith-classification-editing"
GRID = tuple(itertools.product((0.30, 0.70), (0.80, 0.90, 0.98, 1.00)))
TESTSETS = {
    "aircraft-test": (FGVCAircraftDataset, FGVC_AIRCRAFT_TEMPLATES, 3333),
    "flowers-test": (Flowers102Dataset, FLOWERS102_TEMPLATES, 2463),
    "dtd-test": (DescribableTexturesDataset, DESCRIBABLE_TEXTURES_TEMPLATES, 1692),
    "pets-test": (OxfordIIITPetDataset, OXFORD_IIIT_PET_TEMPLATES, 3669),
}
NEIGHBORS = 5
SEED = 20261127
REPLICATES = 10000


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def freeze():
    previous = json.loads((RUN / "sith-head-norm/protocol.json").read_text(encoding="utf8"))
    files = {
        file: expected for file, expected in previous["files"].items()
        if any(token in file for token in ("conceptnet", "variant_test", "split_coop", "safetensors"))
        and "stanford-cars" not in file
    }
    new_files = [
        Path(__file__).resolve().relative_to(Path.cwd()),
        OUT.relative_to(Path.cwd()) / "head_norm_experiment.py",
        OUT.relative_to(Path.cwd()) / "head_norm_analysis.py",
        (DATA_ROOT / "fgvc-aircraft-2013b/data/images_variant_val.txt"),
        (DATA_ROOT / "oxford-iiit-pet/metadata.csv"),
        (DATA_ROOT / "oxford-iiit-pet/split_coop.csv"),
    ]
    for file, expected in files.items():
        if digest(recorded_path(file)) != expected:
            raise RuntimeError(f"Cache hash mismatch: {file}")
    files.update((str(f), digest(f)) for f in new_files)
    config = {
        "method": "R plus largest class-specific margin against five text-nearest classes",
        "factor_assignment": "Match histogram by rank within head, then match each paired SITH VO norm",
        "selection": "Highest Aircraft validation count independently for each family. Ties use grid order.",
        "grid": [list(pair) for pair in GRID],
        "layers": list(LAYERS), "neighbors": NEIGHBORS,
        "model": MODEL, "pretrained": WEIGHTS,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "seed": SEED, "bootstrap_replicates": REPLICATES, "files": files,
        "checkpoint_sha256": previous["checkpoint_sha256"],
    }
    path = RESULT / "protocol.json"
    if path.exists():
        recorded = json.loads(path.read_text(encoding="utf8"))
        recorded.pop("locked_utc")
        if recorded != config:
            raise RuntimeError("Recorded protocol differs from this run.")
    else:
        config["locked_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, config)


def score_modes(clip, classes):
    vocab = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf8").splitlines()
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    assert len(vocab) == len(dictionary)
    text = F.normalize(clip.encode_text(sith.get_tokenizer(MODEL)(classes).cuda()), dim=-1)
    excluded = set(classes)
    keep = torch.tensor([label not in excluded for label in vocab])
    filtered = dictionary[keep].cuda()
    chosen_indices, chosen_present = [], []
    class_union = torch.zeros(len(filtered), device="cuda", dtype=torch.bool)
    for query in text.split(8):
        codes = coherent_orthogonal_matching_pursuit(query, filtered, max_sparsity=10, coh=0.3)
        class_union |= codes.any(dim=0)
        best = codes.topk(10, dim=-1)
        chosen_indices.append(best.indices)
        chosen_present.append(best.values > 0)
    membership = torch.cat(chosen_present)
    assert membership.any(dim=-1).all()
    class_atoms = filtered[torch.cat(chosen_indices)]
    pooled_atoms = filtered[class_union]
    del filtered
    close = (text @ text.T).fill_diagonal_(-torch.inf).topk(NEIGHBORS, dim=-1).indices

    scores = []
    for layer in LAYERS:
        codes = read_tensor(DATA / f"decompositions/layer-{layer}_right_foldln_conceptnet_comp-0.3_sparsity-5.pt")
        used = dictionary[codes["indices"]].cuda()
        weights = codes["scores"].cuda()
        pooled = ((used @ pooled_atoms.T).amax(dim=-1) * weights).sum(dim=-1)
        shape = (*used.shape[:-1], len(classes), 10)
        sim = (used @ class_atoms.flatten(0, 1).T).reshape(shape)
        best_by_class = sim.masked_fill(~membership, -torch.inf).amax(dim=-1)
        by_class = (best_by_class * weights.unsqueeze(-1)).sum(dim=-2)
        # Compare each class with its strongest text-nearest competitor.
        margin = (by_class - by_class[..., close].amax(dim=-1)).amax(dim=-1).clamp_min(0)
        assert pooled.isfinite().all() and margin.isfinite().all()
        scores.append((pooled, margin))
    return scores


def ranked_factors(factors, score):
    order = score.argsort(dim=-1, stable=True)
    sorted_factors = factors.sort(dim=-1).values
    assigned = torch.empty_like(factors).scatter_(-1, order, sorted_factors)
    assert torch.equal(assigned.sort(dim=-1).values, sorted_factors)
    return assigned


def output_weights(blocks, scores, trials):
    matrices = {name: [] for name, _, _ in trials}
    margins = []
    for layer, block, (pool, margin) in zip(LAYERS, blocks, scores, strict=True):
        attn = block.attn
        attn.fold_value_bias()
        u, s, vh = sith.linalg.svd(attn.get_vo_matrix(), topk=attn.head_dim)
        attn.v_lin.weight.copy_(u.transpose(1, 2).reshape_as(attn.v_lin.weight))
        margins.append({"layer": layer, "positive_margins": int((margin > 0).sum()),
                        "mean_margin": float(margin.mean())})
        for name, mode, (offset, floor) in trials:
            original_factors = (pool + offset).clamp_min(floor)
            factors = original_factors
            if mode == "class":
                reassigned = ranked_factors(original_factors, pool + margin)
                reference_gain = head_gain(s, original_factors)
                factors = reassigned * (reference_gain / head_gain(s, reassigned))
                torch.testing.assert_close(head_gain(s, factors), reference_gain, rtol=1e-6, atol=1e-7)
            if mode == "normalized":
                factors = factors / head_gain(s, factors)
            edited = (s * factors).unsqueeze(-1) * vh
            matrices[name].append(edited.permute(2, 0, 1).reshape_as(attn.o_lin.weight).contiguous())
    return matrices, margins


@torch.inference_mode()
def evaluate(phase, transform, clip, trials, cache):
    final = RESULT / f"{phase}-predictions.csv"
    if final.exists():
        print(f"Using completed {phase}", flush=True)
        return
    constructor, templates, size = TESTSETS["aircraft-test" if phase == "aircraft-val" else phase]
    split = "val" if phase == "aircraft-val" else "test"
    data = constructor(DATA_ROOT, split, transform=transform, download=False)
    assert len(data) == size
    files = data._dataset._image_files if isinstance(data, FGVCAircraftDataset) else data._files
    ids = [Path(f).as_posix() for f in files]
    assert len(set(ids)) == len(ids) == size
    if constructor not in cache:
        print(f"Building text-only scores for {phase}", flush=True)
        cache[constructor] = (tuple(data.classes), score_modes(clip, data.classes))
    classes, scores = cache[constructor]
    assert classes == tuple(data.classes)
    classifier = sith.create_classification_head(clip, classes=data.classes, templates=templates, device="cuda")
    model = clip.image_encoder
    blocks = model.transformer.resblocks
    assert model.transformer.batch_first
    native = blocks[20:]
    for index in LAYERS:
        blocks[index] = copy.deepcopy(blocks[index])
    try:
        replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=list(LAYERS))
        edited = blocks[20:]
        weights, margins = output_weights(edited, scores, trials)
        write_json(RESULT / f"{phase}-diagnostics.json", {"classes": data.classes, "layers": margins})
        fields = ["image_id", "label", "openclip", *weights]
        partial = final.with_suffix(".partial.csv")
        done = 0
        if partial.exists():
            with partial.open(encoding="utf8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != fields:
                    raise ValueError(f"Wrong header in {partial}")
                for done, row in enumerate(reader, 1):
                    if row["image_id"] != ids[done-1] or int(row["label"]) != data.labels[done-1]:
                        raise ValueError(f"Unexpected row {done} in {partial}")
                    if not all(0 <= int(row[k]) < len(data.classes) for k in fields[2:]):
                        raise ValueError(f"Invalid prediction in row {done} of {partial}")
        mode = "a" if done else "w"
        loader = DataLoader(Subset(data, range(done, size)), batch_size=8, pin_memory=True)
        with partial.open(mode, encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            if not done:
                writer.writerow(fields)
                f.flush()
            for images, labels in loader:
                x = model._embeds(images.cuda())
                for block in blocks[:20]:
                    x = block(x)
                predictions = [run_tail(model, native, x, classifier).argmax(-1)]
                for trial in weights.values():
                    predictions.append(run_tail(model, edited, x, classifier, trial).argmax(-1))
                batch = torch.stack(predictions, dim=1).cpu().tolist()
                writer.writerows([ids[done+i], int(y), *p] for i, (y,p) in enumerate(zip(labels,batch,strict=True)))
                done += len(labels)
                f.flush()
                if done % 512 == 0 or done == size:
                    print(f"{phase} {done}/{size}", flush=True)
        assert done == size
        partial.replace(final)
    finally:
        for index, original in zip(LAYERS, native, strict=True):
            blocks[index] = original


def read_predictions(phase):
    with (RESULT / f"{phase}-predictions.csv").open(encoding="utf8", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames[2:]
        rows = list(reader)
    assert len(rows) == len({r["image_id"] for r in rows})
    correct = {key: np.array([r[key] == r["label"] for r in rows], dtype=np.int8) for key in names}
    return correct, {r["image_id"] for r in rows}


def select_config():
    correct, _ = read_predictions("aircraft-val")
    winners = {}
    for mode in ("sith", "class"):
        winner = max(range(len(GRID)), key=lambda i: int(correct[f"{mode}_{i}"].sum()))
        winners[mode] = {"grid_index": winner, "params": list(GRID[winner]),
                         "correct": int(correct[f"{mode}_{winner}"].sum())}
    path = RESULT / "selected-before-test.json"
    record = {"validation_sha256": digest(RESULT / "aircraft-val-predictions.csv"), "winners": winners}
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf8"))
        frozen.pop("locked_utc")
        if frozen != record:
            raise RuntimeError("Validation results do not match the frozen selection.")
    else:
        record["locked_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, record)
    print(f"Locked validation choices: {winners}", flush=True)
    return {mode: tuple(v["params"]) for mode, v in winners.items()}


def summarize():
    _, val_ids = read_predictions("aircraft-val")
    accuracy, comparisons = [], []
    for phase in ("aircraft-val", *TESTSETS):
        correct, ids = read_predictions(phase)
        if phase == "aircraft-test":
            assert not ids.intersection(val_ids)
        n = len(ids)
        for name, outcomes in correct.items():
            accuracy.append({"phase":phase,"setting":name,"n":n,
                             "correct":int(outcomes.sum()),"top1_pct":100*float(outcomes.mean())})
        if phase == "aircraft-val":
            continue
        references = ("openclip", "sith_default", "sith_selected", "sith_matched", "head_norm")
        x = np.column_stack([correct["class_selected"] - correct[k] for k in references])
        lower, upper = paired_intervals(x, np.random.default_rng(SEED), REPLICATES)
        for j, reference in enumerate(references):
            comparisons.append({"phase":phase,"setting":"class_selected","reference":reference,
                                "delta_pp":float(100*x[:,j].mean()),"ci95_low_pp":lower[j],
                                "ci95_high_pp":upper[j],"new_correct":int((x[:,j]>0).sum()),
                                "new_wrong":int((x[:,j]<0).sum())})
    for filename, rows in (("accuracy.csv", accuracy), ("paired-comparisons.csv", comparisons)):
        tmp = RESULT / (filename + ".tmp")
        with tmp.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(RESULT / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    RESULT.mkdir(exist_ok=True)
    freeze()
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    cache = {}
    all_trials = [(f"{mode}_{i}", mode, pair) for mode in ("sith", "class") for i,pair in enumerate(GRID)]
    all_trials += [("head_norm", "normalized", GRID[0])]
    evaluate("aircraft-val", transform, clip, all_trials, cache)
    selected = select_config()
    if not args.validation_only:
        trials = [
            ("sith_default", "sith", GRID[0]),
            ("head_norm", "normalized", GRID[0]),
            ("sith_selected", "sith", selected["sith"]),
            ("sith_matched", "sith", selected["class"]),
            ("class_selected", "class", selected["class"]),
        ]
        for phase in TESTSETS:
            evaluate(phase, transform, clip, trials, cache)
        summarize()
