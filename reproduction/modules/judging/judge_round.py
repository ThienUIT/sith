"""Prepare the Colab input bundle and summarize its returned scores on local."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from judge_paths import coherence_pilot_scores

from coherence_packet import (
    CODE_DIR, DICTIONARY, HEADS, JUDGE_MODEL, JUDGE_REVISION, PACKET_SCHEMA, RANK, ROOT,
    format_concepts, load_json, save_json, sha256, validate_results, validate_scores,
)


PILOT = ROOT / "coherence-packet.json"
PILOT_SCORES = coherence_pilot_scores()
FIGURE6 = ROOT / "cc12m-grounding"
INPUTS = {
    "coherence": ROOT / "coherence-remaining-packet.json",
    "figure6": FIGURE6 / "figure6-judge-input.zip",
    "figure8": ROOT / "figure8-judge-input.json",
}
VLM = "Qwen/Qwen2.5-VL-3B-Instruct"
VLM_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
PAPER6 = {
    "textspan": (40.625, 34.375, 43.75, 43.75),
    "textspan-conceptnet": (21.875, 43.75, 34.375, 25.0),
    "sith": (59.52, 61.33, 62.35, 76.71),
}


def config(row):
    return int(row["layer"]), row.get("side", "right"), row["method"], int(row["k"])


def grid():
    path = ROOT / "local-completion" / "coherence-grid.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 88 or len({config(row) for row in rows}) != 88:
        raise ValueError("Expected 88 distinct entries from Figures 3, 10 and 11.")
    return rows


def prepare():
    import torch

    pilot = load_json(PILOT)
    key = load_json(ROOT / "coherence-key.json")
    checked = validate_scores(PILOT, PILOT_SCORES)
    if key["packet_sha256"] != checked["packet_sha256"]:
        raise ValueError("The pilot key differs from the verified input.")
    slots = [(row["head"], row["sv"]) for row in key["svs"]]
    done = {config(row) for row in key["mapping"].values()}
    if (len(slots), len(set(slots)), len(done)) != (12, 12, 10):
        raise ValueError("Unexpected pilot coverage.")
    dictionary = DICTIONARY.read_text(encoding="utf-8").splitlines()
    if sha256(DICTIONARY) != pilot["dictionary_sha256"]:
        raise ValueError("The dictionary differs from the pilot.")
    items = []
    for row in grid():
        layer, side, method, k = config(row)
        if (layer, side, method, k) in done:
            continue
        path = CODE_DIR / f"layer-{layer}_{side}_foldln_conceptnet_{method}_sparsity-{k}.pt"
        if sha256(path) != row["code_sha256"]:
            raise ValueError(f"Codes differ from the coherence grid at {path.name}.")
        data = torch.load(path, weights_only=True, map_location="cpu")
        weights, indices = data["scores"], data["indices"]
        if weights.shape != indices.shape or tuple(weights.shape) != (HEADS, RANK, k):
            raise ValueError(f"Unexpected code shape at {path.name}.")
        for head, sv in slots:
            items.append((format_concepts(weights[head, sv], indices[head, sv], dictionary),
                          {"layer": layer, "side": side, "method": method, "k": k,
                           "head": head, "sv": sv, "figure": int(row["figure"])}))
    if len(items) != 936:
        raise ValueError(f"Expected 936 new clusters, found {len(items)}.")
    random.Random(53).shuffle(items)
    mapping, rows = {}, []
    for index, (concepts, ref) in enumerate(items):
        uid = f"cohx-{index:04d}"
        mapping[uid] = ref
        rows.append({"id": uid, "concepts": concepts})
    packet = INPUTS["coherence"]
    save_json(packet, {"schema": PACKET_SCHEMA, "task": "coherence-missing-configurations",
                       "commit": pilot["commit"], "prompt": pilot["prompt"], "rows": rows})
    save_json(ROOT / "coherence-remaining-key.json", {
        "packet_sha256": sha256(packet), "pilot_scores_sha256": sha256(PILOT_SCORES),
        "slots": key["svs"], "mapping": mapping,
    })
    bundle = ROOT / "SITH-Judge-Inputs.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        for path in INPUTS.values():
            archive.write(path, path.name)
    print(f"Created {bundle.name} with 936 new coherence inputs and the Figure 6 and 8 inputs.")


def validate_rows(result, task, input_hash, ids):
    if (result.get("schema"), result.get("job"), result.get("input_sha256")) != (
        "sith-judge-scores-v1", task, input_hash,
    ):
        raise ValueError(f"{task} scores refer to the wrong input.")
    model, revision, method, max_score = (
        (VLM, VLM_REVISION, "image-concept-next-token-0-to-2", 2) if task == "figure6" else
        (JUDGE_MODEL, JUDGE_REVISION, "domain-alignment-next-token-no-yes", 1)
    )
    judge = result["judge"]
    if (judge["model"], judge["revision"], judge["method"]) != (model, revision, method):
        raise ValueError(f"Unexpected {task} judge.")
    rows = {}
    for row in result["rows"]:
        uid, score = row["id"], row["score"]
        if uid in rows or type(score) is not int or not 0 <= score <= max_score:
            raise ValueError(f"Duplicate or invalid {task} judgment at {uid}.")
        rows[uid] = score
    if rows.keys() != ids:
        raise ValueError(f"Missing or extra {task} IDs.")
    return rows


def summarize(bundle):
    hashes = {task: sha256(path) for task, path in INPUTS.items()}
    with ZipFile(bundle) as archive:
        coherence = json.loads(archive.read(f"coherence-scores-{hashes['coherence'][:12]}.json"))
        vision = json.loads(archive.read(f"figure6-scores-{hashes['figure6'][:12]}.json"))
        alignment = json.loads(archive.read(f"figure8-scores-{hashes['figure8'][:12]}.json"))

    a = validate_scores(PILOT, PILOT_SCORES)
    b = validate_results(load_json(INPUTS["coherence"]), hashes["coherence"], coherence)
    more = load_json(ROOT / "coherence-remaining-key.json")
    if (more["packet_sha256"], more["pilot_scores_sha256"]) != (hashes["coherence"], sha256(PILOT_SCORES)):
        raise ValueError("Coherence keys do not match the inputs.")
    if a["judge"] != b["judge"]:
        raise ValueError("The two coherence runs used different judges.")
    groups = defaultdict(list)
    for result, key in ((a, load_json(ROOT / "coherence-key.json")["mapping"]), (b, more["mapping"])):
        for uid, answer in result["ordered"].items():
            groups[config(key[uid])].append(answer["score"])
    if len(groups) != 88 or {len(items) for items in groups.values()} != {12}:
        raise ValueError("Expected 12 judgments in each of the 88 coherence configurations.")
    coherence_summary = []
    for row in grid():
        observed = mean(groups[config(row)])
        paper = float(row["paper_coherence"])
        coherence_summary.append({**{k: row[k] for k in ("figure", "layer", "side", "method", "k")},
                                  "n": 12, "qwen_mean": observed, "paper_mean": paper, "difference": observed - paper})

    key6 = load_json(FIGURE6 / "judge-key.json")
    with ZipFile(INPUTS["figure6"]) as archive:
        ids6 = {row["id"] for row in json.loads(archive.read("judge-packet.json"))}
    if key6.keys() != ids6:
        raise ValueError("The Figure 6 key does not cover the 96 packaged inputs.")
    scores6 = validate_rows(vision, "figure6", hashes["figure6"], ids6)
    groups.clear()
    for uid, val in scores6.items():
        row = key6[uid]
        groups[(row["layer"], row["method"])].append(val)
    if len(groups) != 12 or {len(items) for items in groups.values()} != {8}:
        raise ValueError("Expected eight collages in each of the 12 Figure 6 groups.")
    figure6_summary = []
    for (layer, method), values in sorted(groups.items()):
        observed = mean(values) * 50
        paper = PAPER6[method][layer - 20]
        figure6_summary.append({"layer": layer, "method": method, "n": 8, "mean_score_0_to_2": mean(values),
                                "local_pct": observed, "paper_approx_pct": paper, "difference_pp": observed - paper})

    key8 = load_json(ROOT / "figure8-judge-key.json")
    ids8 = {row["id"] for row in load_json(INPUTS["figure8"])["items"]}
    if key8["packet_sha256"] != hashes["figure8"] or key8["items"].keys() != ids8:
        raise ValueError("The Figure 8 key differs from the packaged inputs.")
    scores8 = validate_rows(alignment, "figure8", hashes["figure8"], ids8)
    groups.clear()
    for uid, val in scores8.items():
        groups[key8["items"][uid]["job"]].append(val)
    if len(groups) != 6 or {len(items) for items in groups.values()} != {512}:
        raise ValueError("Expected 512 judgments for each of the six Figure 8 configurations.")
    figure8_summary = []
    for job, values in sorted(groups.items()):
        observed = mean(values) * 100
        paper = key8["paper_alignment_pct"][job]
        figure8_summary.append({"job": job, "n": 512, "yes": sum(values), "local_yes_pct": observed,
                                "paper_approx_yes_pct": paper, "difference_pp": observed - paper})

    output = ROOT / "local-completion" / "judge-round-summary.json"
    save_json(output, {"score_zip_sha256": sha256(bundle), "input_sha256": hashes,
                       "protocols": {
                           "coherence": {"judge": b["judge"], "n": 1056, "coverage": "recorded cohort"},
                           "figure6": {"judge": vision["judge"], "n": len(scores6),
                                       "coverage": "exploratory", "controls": "not assessed by this run"},
                           "figure8": {"judge": alignment["judge"], "n": len(scores8),
                                       "coverage": "complete alternate cohort", "controls": "separate retry protocol"},
                       },
                       "figures_3_10_11": coherence_summary, "figure6": figure6_summary, "figure8": figure8_summary})
    print(f"Validated the three score files and wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("summarize").add_argument("scores", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        summarize(args.scores)
