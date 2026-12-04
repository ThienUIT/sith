"""Export blind layer-23 concept clusters for Colab coherence scoring and validate/summarize results."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from paths import TOOLS, source_commit

from waterbirds_packet import (
    CODE_DIR,
    DICTIONARY,
    HEADS,
    JUDGE_MODEL,
    JUDGE_REVISION,
    RANK,
    ROOT,
    git,
    load_json,
    save_json,
    sha256,
)

LAYER = 23
METHODS = ("topk", "omp", "comp-0.2", "comp-0.3", "comp-0.4")
KS = (5, 20)
N_PILOT_SVS = 12
N_ROWS = N_PILOT_SVS * len(METHODS) * len(KS)  # 120
PACKET_SCHEMA = "sith-coherence-judge-input-v1"
SCORE_SCHEMA = "sith-coherence-judge-scores-v1"
PROMPT_PATH = TOOLS / "evaluators/fidelity/prompt.txt"


def code_path(method: str, k: int) -> Path:
    return CODE_DIR / f"layer-{LAYER}_right_foldln_conceptnet_{method}_sparsity-{k}.pt"


def sample_pilot_svs(seed: int = 11) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    # Sample 12 distinct (head, sv) pairs spread across heads.
    heads = rng.sample(range(HEADS), N_PILOT_SVS)
    return [(head, rng.randrange(RANK)) for head in heads]


def format_concepts(weights, indices, dictionary: list[str]) -> str:
    pairs = sorted(zip(weights.tolist(), indices.tolist()), reverse=True)
    lines = []
    for weight, index in pairs:
        if weight > 0:
            concept = " ".join(dictionary[index].split()).replace("<|", "〈|")
            lines.append(f"- {weight:.2f} {concept}")
    if not lines:
        raise ValueError("Cluster has no positive concept weights.")
    return "\n".join(lines)


def export_packet(packet_path: Path, key_path: Path) -> None:
    import torch

    dictionary = DICTIONARY.read_text(encoding="utf-8").splitlines()
    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    if prompt.count("{concepts}") != 1:
        raise ValueError("Expected a single {concepts} placeholder in experiments/fidelity/prompt.txt.")

    svs = sample_pilot_svs(seed=11)
    raw_items = []
    code_hashes = {}
    for method in METHODS:
        for k in KS:
            path = code_path(method, k)
            key_name = f"{method}/k={k}"
            code_hashes[key_name] = sha256(path)
            codes = torch.load(path, weights_only=True, map_location="cpu")
            weights, indices = codes["scores"], codes["indices"]
            if tuple(weights.shape) != (HEADS, RANK, k) or weights.shape != indices.shape:
                raise ValueError(f"Unexpected tensor shape in {path.name}.")
            for head, sv in svs:
                concepts = format_concepts(weights[head, sv], indices[head, sv], dictionary)
                raw_items.append({
                    "method": method,
                    "k": k,
                    "layer": LAYER,
                    "head": head,
                    "sv": sv,
                    "concepts": concepts,
                })

    rng = random.Random(23)
    order = list(range(len(raw_items)))
    rng.shuffle(order)

    rows = []
    key_map = {}
    for idx, src_idx in enumerate(order):
        item = raw_items[src_idx]
        cid = f"coh-{idx:03d}"
        rows.append({"id": cid, "concepts": item["concepts"]})
        key_map[cid] = {
            "method": item["method"],
            "k": item["k"],
            "layer": item["layer"],
            "head": item["head"],
            "sv": item["sv"],
        }

    packet = {
        "schema": PACKET_SCHEMA,
        "task": "layer23-coherence-pilot",
        "commit": source_commit(),
        "prompt": prompt,
        "dictionary_sha256": sha256(DICTIONARY),
        "code_sha256": code_hashes,
        "rows": rows,
    }
    key_data = {
        "packet_sha256": None,
        "svs": [{"head": h, "sv": s} for h, s in svs],
        "mapping": key_map,
    }

    if packet_path.exists():
        if load_json(packet_path) != packet:
            raise FileExistsError(f"Use a new output name for the changed input packet: {packet_path}")
    else:
        save_json(packet_path, packet)

    key_data["packet_sha256"] = sha256(packet_path)
    save_json(key_path, key_data)
    print(f"Exported {len(rows)} blind clusters ({N_PILOT_SVS} SVs x {len(METHODS)} methods x {len(KS)} K) to {packet_path}")
    print(f"Saved unblinding key to {key_path}")
    print(f"Packet SHA-256: {key_data['packet_sha256']}")


def validate_scores(packet_path: Path, scores_path: Path) -> dict:
    return validate_results(load_json(packet_path), sha256(packet_path), load_json(scores_path))


def validate_results(packet, packet_sha256, results) -> dict:
    tasks = {"layer23-coherence-pilot", "coherence-missing-configurations"}
    if packet.get("schema") != PACKET_SCHEMA or packet.get("task") not in tasks:
        raise ValueError("Unexpected coherence packet schema or task.")
    if results.get("schema") != SCORE_SCHEMA or results.get("packet_sha256") != packet_sha256:
        raise ValueError("Scores do not refer to this exact coherence packet.")
    judge = results.get("judge", {})
    if (judge.get("model"), judge.get("revision"), judge.get("method")) != (
        JUDGE_MODEL,
        JUDGE_REVISION,
        "theme-then-next-token-argmax-1-to-5",
    ):
        raise ValueError("Unexpected judge checkpoint or scoring procedure.")

    expected = [row["id"] for row in packet["rows"]]
    ordered = {}
    for row in results["rows"]:
        cid = row["id"]
        probs = row["probabilities"]
        if cid in ordered or len(probs) != 5 or not all(
            isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in probs
        ) or abs(sum(probs) - 1) > 1e-5:
            raise ValueError(f"Duplicate ID or invalid probabilities at {cid}.")
        score = max(range(5), key=probs.__getitem__) + 1
        if type(row["score"]) is not int or row["score"] != score:
            raise ValueError(f"Score disagrees with probabilities at {cid}.")
        if not isinstance(row.get("theme"), str) or not row["theme"].strip():
            raise ValueError(f"Missing theme at {cid}.")
        expected_score = sum((rank + 1) * p for rank, p in enumerate(probs))
        ordered[cid] = {"score": score, "expected": expected_score, "theme": row["theme"].strip()}

    if ordered.keys() != set(expected):
        missing = len(set(expected) - ordered.keys())
        unexpected = len(ordered.keys() - set(expected))
        raise ValueError(f"Expected {len(expected)} scores, missing {missing}, unexpected {unexpected}.")

    return {"judge": judge, "ordered": ordered, "packet_sha256": packet_sha256}


def summarize_scores(packet_path: Path, key_path: Path, scores_path: Path) -> None:
    validated = validate_scores(packet_path, scores_path)
    key_data = load_json(key_path)
    if key_data.get("packet_sha256") != validated["packet_sha256"]:
        raise ValueError("Unblinding key does not match packet SHA-256.")

    buckets = defaultdict(list)
    for cid, entry in validated["ordered"].items():
        meta = key_data["mapping"][cid]
        buckets[(meta["method"], meta["k"])].append(entry)

    print(f"Coherence summary ({validated['judge']['model']}, {len(validated['ordered'])} clusters):")
    print(f"{'Method':<10} {'K':>3} {'N':>4} {'MeanScore':>10} {'Expected':>10} {'Scores (1..5)':>18}")
    for method in METHODS:
        for k in KS:
            items = buckets[(method, k)]
            mean_s = sum(x["score"] for x in items) / len(items)
            mean_e = sum(x["expected"] for x in items) / len(items)
            counts = [sum(1 for x in items if x["score"] == s) for s in range(1, 6)]
            print(f"{method:<10} {k:>3} {len(items):>4} {mean_s:>10.2f} {mean_e:>10.2f} {str(counts):>18}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    exp = modes.add_parser("export")
    exp.add_argument("--packet", type=Path, default=ROOT / "coherence-packet.json")
    exp.add_argument("--key", type=Path, default=ROOT / "coherence-key.json")

    val = modes.add_parser("validate")
    val.add_argument("scores", type=Path)
    val.add_argument("--packet", type=Path, default=ROOT / "coherence-packet.json")

    summ = modes.add_parser("summarize")
    summ.add_argument("scores", type=Path)
    summ.add_argument("--packet", type=Path, default=ROOT / "coherence-packet.json")
    summ.add_argument("--key", type=Path, default=ROOT / "coherence-key.json")

    args = parser.parse_args()
    if args.mode == "export":
        export_packet(args.packet, args.key)
    elif args.mode == "validate":
        res = validate_scores(args.packet, args.scores)
        print(f"Validated {len(res['ordered'])} coherence scores from {res['judge']['model']}.")
    else:
        summarize_scores(args.packet, args.key, args.scores)


if __name__ == "__main__":
    main()
