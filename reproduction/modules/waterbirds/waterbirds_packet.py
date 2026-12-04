"""Export the public concept inputs and validate the Colab answers locally."""

from paths import DATA_ROOT
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path


from paths import CODES, REPO, RUN, TOOLS, source_commit

ROOT = RUN / "hybrid"
LAYERS = (20, 21, 22, 23)
HEADS, RANK = 16, 64
N_ROWS = len(LAYERS) * HEADS * RANK
PACKET_SCHEMA = "sith-waterbirds-judge-input-v1"
SCORE_SCHEMA = "sith-waterbirds-judge-scores-v1"
PROMPT_PATH = TOOLS / "evaluators/spurious/prompt.txt"
DICTIONARY = DATA_ROOT / "dictionaries/conceptnet.txt"
CODE_DIR = CODES
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
JUDGE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode("utf-8").strip()


def code_path(layer):
    return CODE_DIR / f"layer-{layer}_right_foldln_conceptnet_comp-0.3_sparsity-5.pt"


def row_id(layer, head, sv):
    return f"{layer}/{head}/{sv}"


def expected_ids():
    return [row_id(layer, head, sv) for layer in LAYERS for head in range(HEADS) for sv in range(RANK)]


def export_packet(path):
    import torch

    dictionary = DICTIONARY.read_text(encoding="utf-8").splitlines()
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    if prompt.count("{concepts}") != 1:
        raise ValueError("Expected a single {concepts} placeholder in the indexed prompt.")
    entries = []
    for layer in LAYERS:
        codes = torch.load(code_path(layer), weights_only=True, map_location="cpu")
        weights, indices = codes["scores"], codes["indices"]
        if weights.shape != indices.shape or tuple(weights.shape) != (HEADS, RANK, 5):
            raise ValueError(f"Unexpected code shape at layer {layer}.")
        if not torch.isfinite(weights).all() or not weights.gt(0).any(dim=-1).all():
            raise ValueError(f"Invalid concept weights at layer {layer}.")
        if indices.dtype != torch.long or indices.min() < 0 or indices.max() >= len(dictionary):
            raise ValueError(f"Index outside the concept dictionary at layer {layer}.")
        for head in range(HEADS):
            for sv in range(RANK):
                concepts = sorted(zip(weights[head, sv].tolist(), indices[head, sv].tolist()), reverse=True)
                # Limit concepts to one line and neutralize chat-template delimiters.
                lines = []
                for weight, index in concepts:
                    if weight > 0:
                        concept = " ".join(dictionary[index].split()).replace("<|", "〈|")
                        lines.append(f"- {weight:.2f} {concept}")
                entries.append({"id": row_id(layer, head, sv), "concepts": "\n".join(lines)})
    data = {"schema": PACKET_SCHEMA, "task": "waterbirds-background", "commit": source_commit(),
            "prompt": prompt, "dictionary_sha256": sha256(DICTIONARY),
            "code_sha256": {str(layer): sha256(code_path(layer)) for layer in LAYERS}, "rows": entries}
    if path.exists():
        if load_json(path) != data:
            raise FileExistsError(f"Use a new output name for the changed input packet: {path}")
    else:
        save_json(path, data)
    print(f"Exported {len(entries)} vectors from checkout {data['commit'][:7]} to {path}")
    print(f"Packet SHA-256: {sha256(path)}")


def import_scores(packet_path, scores_path):
    packet, results = load_json(packet_path), load_json(scores_path)
    if packet.get("schema") != PACKET_SCHEMA or packet.get("task") != "waterbirds-background":
        raise ValueError("Unexpected input packet schema or task.")
    if results.get("schema") != SCORE_SCHEMA or results.get("packet_sha256") != sha256(packet_path):
        raise ValueError("Scores do not refer to this exact input packet.")
    ids = expected_ids()
    if [row["id"] for row in packet["rows"]] != ids or packet["commit"] != source_commit():
        raise ValueError("The packet does not match the current checkout and vector order.")
    if packet["dictionary_sha256"] != sha256(DICTIONARY) or packet["code_sha256"] != {
        str(layer): sha256(code_path(layer)) for layer in LAYERS
    }:
        raise ValueError("Input tensors or vocabulary changed after export.")
    judge = results.get("judge", {})
    if (judge.get("model"), judge.get("revision"), judge.get("method")) != (
        JUDGE_MODEL, JUDGE_REVISION, "next-token-argmax-1-to-5",
    ):
        raise ValueError("Unexpected judge checkpoint or scoring procedure.")
    ordered = {}
    for row in results["rows"]:
        key, probabilities = row["id"], row["probabilities"]
        if key in ordered or len(probabilities) != 5 or not all(
            isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in probabilities
        ) or abs(sum(probabilities) - 1) > 1e-5:
            raise ValueError(f"Duplicate ID or invalid probabilities at {key}.")
        score = max(range(5), key=probabilities.__getitem__) + 1
        if type(row["score"]) is not int or row["score"] != score:
            raise ValueError(f"Score disagrees with the probabilities at {key}.")
        expected = sum((rank + 1) * p for rank, p in enumerate(probabilities))
        ordered[key] = (score, expected)
    if ordered.keys() != set(ids):
        missing = len(set(ids) - ordered.keys())
        unexpected = len(ordered.keys() - set(ids))
        raise ValueError(f"Expected {N_ROWS} complete scores, missing {missing}, unexpected {unexpected}.")
    return {"judge": judge, "values": [ordered[id_] for id_ in ids], "packet_sha256": sha256(packet_path),
            "scores_sha256": sha256(scores_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("export")
    export.add_argument("--packet", type=Path, default=ROOT / "waterbirds-packet.json")
    validate = modes.add_parser("validate")
    validate.add_argument("scores", type=Path)
    validate.add_argument("--packet", type=Path, default=ROOT / "waterbirds-packet.json")
    args = parser.parse_args()
    if args.mode == "export":
        export_packet(args.packet)
    else:
        result = import_scores(args.packet, args.scores)
        print(f"Validated {len(result['values'])} scores from {result['judge']['model']}.")


if __name__ == "__main__":
    main()
