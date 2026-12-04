"""Select one SITH classification-editing layer on validation, then evaluate locked test splits."""
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import sith
import torch
import torch.nn.functional as F
from sith.modeling import MultiheadAttention, replace_attn
from torch.utils.data import DataLoader, Subset

from cached_benchmarks import DATA, MODEL, OUT, WEIGHTS, read_tensor
from classification_editing import RESULT as PREVIOUS, TESTSETS, write_json
from head_norm_analysis import paired_intervals
from head_norm_experiment import LAYERS, digest, run_tail
from random_control import task_scales


from paths import DATA_ROOT, RUN, recorded_path

RESULT = RUN / "sith-layer-editing"
DATASETS = ("aircraft", "flowers", "dtd")
CANDIDATES = tuple(f"layer_{i}" for i in LAYERS)
ALL = "sith_all"
SEED = 20261128
REPLICATES = 10000


def freeze():
    previous = json.loads((PREVIOUS / "protocol.json").read_text(encoding="utf8"))
    selected_files = {
        file: checksum for file, checksum in previous["files"].items()
        if "data" in Path(file).parts and "oxford" not in file
    }
    # The checkpoint paths in the previous record can be outside the repo.
    selected_files.update((f, x) for f, x in previous["files"].items() if "safetensors" in f)
    extra = [
        Path(__file__), OUT / "random_control.py", OUT / "classification_editing.py",
        OUT / "head_norm_experiment.py", OUT / "head_norm_analysis.py", OUT / "cached_benchmarks.py",
        *(PREVIOUS / f"{k}-test-predictions.csv" for k in DATASETS),
    ]
    for file, expected in selected_files.items():
        if digest(recorded_path(file)) != expected:
            raise RuntimeError(f"Cache or split manifest differs: {file}")
    selected_files.update((p.name if p.parent == PREVIOUS else str(p.resolve().relative_to(Path.cwd())), digest(p))
                          for p in extra)
    config = {
        "model": MODEL, "pretrained": WEIGHTS, "layers": list(LAYERS),
        "offset": 0.3, "floor": 0.8, "class_sparsity": 10,
        "selection": "One layer per dataset: highest validation top-1, smaller layer number on ties.",
        "baselines": ["unmodified native", "SITH all 4 layers, same fixed offset and floor"],
        "datasets": list(DATASETS), "seed": SEED, "bootstrap_replicates": REPLICATES,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "files": selected_files,
        "checkpoint_sha256": previous["checkpoint_sha256"],
    }
    save_locked(RESULT / "protocol.json", config)


def save_locked(path, value):
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf8"))
        previous.pop("locked_utc")
        if previous != value:
            raise RuntimeError(f"Existing frozen record differs: {path}")
    else:
        write_json(path, {**value, "locked_utc": datetime.now(timezone.utc).isoformat()})


def edit_blocks(clip, classes, dictionary, vocab):
    factors = task_scales(clip, classes, dictionary, vocab)
    model = clip.image_encoder
    blocks = model.transformer.resblocks
    original = list(blocks[20:])
    try:
        for i in LAYERS:
            blocks[i] = copy.deepcopy(blocks[i])
        replace_attn(model, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=list(LAYERS))
        edited = list(blocks[20:])
        for block, factor in zip(edited, factors, strict=True):
            a = block.attn
            a.fold_value_bias()
            u, s, vh = sith.linalg.svd(a.get_vo_matrix(), topk=a.head_dim)
            a.v_lin.weight.copy_(u.transpose(1, 2).reshape_as(a.v_lin.weight))
            target = ((factor*s).unsqueeze(-1)*vh).permute(2, 0, 1).reshape_as(a.o_lin.weight)
            a.o_lin.weight.copy_(target)
        return original, edited
    finally:
        for i, old in zip(LAYERS, original, strict=True):
            blocks[i] = old


def load_data(key, split, transform):
    constructor, templates, n_test = TESTSETS[f"{key}-test"]
    obj = constructor(DATA_ROOT, split, transform=transform, download=False)
    assert split != "test" or len(obj) == n_test
    files = obj._dataset._image_files if key == "aircraft" else obj._files
    ids = [Path(f).as_posix() for f in files]
    assert len(set(ids)) == len(ids) == len(obj)
    return obj, ids, templates


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def correct_total(data, key):
    return sum(r[key] == r["label"] for r in data)


def choose():
    chosen = {}
    for key in DATASETS:
        path = RESULT / f"{key}-val-predictions.csv"
        data = rows(path)
        accuracies = {k: correct_total(data, k) for k in ("openclip", ALL, *CANDIDATES)}
        winner = max(CANDIDATES, key=lambda k: accuracies[k])
        chosen[key] = {"variant": winner, "n": len(data), "correct": accuracies,
                       "validation_sha256": digest(path)}
    save_locked(RESULT / "selected-before-test.json", {"datasets":chosen})
    print("Frozen layer selection", json.dumps(chosen), flush=True)
    return chosen


def execute_split(clip, data, ids, classifier, stages, path):
    if path.exists():
        print(f"Completed already: {path.stem}", flush=True)
        return
    partial = path.with_suffix(".partial.csv")
    fields = ["image_id", "label", *stages]
    done = 0
    if partial.exists():
        with partial.open(newline="", encoding="utf8") as f:
            reader = csv.DictReader(f)
            if list(reader.fieldnames or ()) != fields:
                raise ValueError(f"Unexpected columns in {partial}")
            for done, row in enumerate(reader, 1):
                if row["image_id"] != ids[done-1] or int(row["label"]) != data.labels[done-1]:
                    raise ValueError(f"Validation of the resume row failed: {partial}:{done}")
                if not all(0 <= int(row[k]) < len(data.classes) for k in fields[2:]):
                    raise ValueError(f"Invalid prediction in {partial}:{done}")
    loader = DataLoader(Subset(data, range(done, len(data))), batch_size=8, pin_memory=True)
    model = clip.image_encoder
    assert model.transformer.batch_first
    prefix = list(model.transformer.resblocks[:20])
    with partial.open("a" if done else "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(fields)
            f.flush()
        for images, labels in loader:
            x = model._embeds(images.cuda())
            for block in prefix:
                x = block(x)
            predicted = [run_tail(model, blocks, x, classifier).argmax(-1) for blocks in stages.values()]
            predicted = torch.stack(predicted, dim=1).cpu().tolist()
            writer.writerows([ids[done+i], int(y), *p] for i,(y,p) in enumerate(zip(labels,predicted,strict=True)))
            done += len(labels)
            f.flush()
            if done % 512 == 0 or done == len(data):
                print(path.stem, f"{done}/{len(data)}", flush=True)
    assert done == len(data)
    partial.replace(path)


def read_test(key, variant):
    earlier = rows(PREVIOUS / f"{key}-test-predictions.csv")
    current = rows(RESULT / f"{key}-test-predictions.csv")
    val_ids = {r["image_id"] for r in rows(RESULT / f"{key}-val-predictions.csv")}
    assert not {r["image_id"] for r in current}.intersection(val_ids)
    assert len({r["image_id"] for r in current}) == len(current)
    expected_keys = {"openclip": "openclip", ALL: "sith_default"}
    paired = {"openclip": [], ALL: [], variant: [], "sith_previous_tuned": []}
    for raw, cached in zip(current, earlier, strict=True):
        assert (raw["image_id"],raw["label"]) == (cached["image_id"],cached["label"])
        for name, stored in expected_keys.items():
            if raw[name] != cached[stored]:
                raise RuntimeError(f"Baseline prediction differs for {key}: {raw['image_id']} {name}")
        for name in ("openclip", ALL, variant):
            paired[name].append(raw[name] == raw["label"])
        paired["sith_previous_tuned"].append(cached["sith_selected"] == raw["label"])
    return {k: np.asarray(v, dtype=np.int8) for k, v in paired.items()}


def summarize(chosen):
    comparison = []
    summary = []
    for key, record in chosen.items():
        variant = record["variant"]
        metrics = read_test(key, variant)
        n = len(metrics[variant])
        for name,a in metrics.items():
            summary.append({"dataset":key,"setting":name,"n":n,"correct":int(a.sum()),
                            "top1_pct":100*float(a.mean())})
        refs = ("openclip", ALL, "sith_previous_tuned")
        diff = np.column_stack([metrics[variant]-metrics[ref] for ref in refs])
        lo,hi = paired_intervals(diff, np.random.default_rng(SEED), REPLICATES)
        for i, ref in enumerate(refs):
            comparison.append({"dataset":key,"setting":variant,"reference":ref,
                               "n":n,"delta_pp":100*float(diff[:,i].mean()),
                               "ci95_low_pp":float(lo[i]),"ci95_high_pp":float(hi[i]),
                               "fixed":int((diff[:,i]>0).sum()),"regressed":int((diff[:,i]<0).sum())})
    for name, records in (("test-accuracy.csv",summary),("paired-test.csv",comparison)):
        path = RESULT / name
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(path)


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("high")
    RESULT.mkdir(exist_ok=True)
    freeze()
    clip, _, transform = sith.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    clip.eval()
    dictionary = F.normalize(read_tensor(DATA / "dictionaries/conceptnet.pt"), dim=-1)
    vocab = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf8").splitlines()
    cache = {}
    for key in DATASETS:
        val, ids, templates = load_data(key, "val", transform)
        print(f"Preparing {key}: {len(ids)} validation images", flush=True)
        original, edited = edit_blocks(clip, val.classes, dictionary, vocab)
        classifier = sith.create_classification_head(clip, classes=val.classes, templates=templates, device="cuda")
        variants = {"openclip": original, ALL: edited}
        for pos, candidate in enumerate(CANDIDATES):
            variants[candidate] = [edited[i] if i==pos else b for i,b in enumerate(original)]
        cache[key] = (tuple(val.classes), classifier, variants)
        execute_split(clip, val, ids, classifier, variants, RESULT / f"{key}-val-predictions.csv")
    chosen = choose()
    for key in DATASETS:
        test, ids, _ = load_data(key, "test", transform)
        classes, classifier, variants = cache[key]
        assert classes == tuple(test.classes)
        subset = {k: variants[k] for k in ("openclip", ALL, chosen[key]["variant"])}
        execute_split(clip, test, ids, classifier, subset, RESULT / f"{key}-test-predictions.csv")
    summarize(chosen)


if __name__=="__main__":
    main()
