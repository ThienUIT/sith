"""Build the Figures 6 and 8 Colab recheck and review its ZIPs locally."""

import argparse
import hashlib
import inspect
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from build_coherence_notebook import cell
from judge_round import FIGURE6, INPUTS, JUDGE_MODEL, JUDGE_REVISION, PAPER6, ROOT, VLM, VLM_REVISION
from judge_round import load_json, save_json, sha256


TASKS = ("figure6", "figure8")
INPUT_BUNDLE = ROOT / "SITH-Judge-Recheck-Inputs.zip"
GATE = ROOT / "SITH-Judge-Recheck-Gate.json"
NOTEBOOK = ROOT / "SITH-Judge-Recheck-Colab.ipynb"
RETRY_NOTEBOOK = ROOT / "SITH-Judge-Recheck-Retry-Colab.ipynb"
FIGURE8_CONTROLS = {
    "flowers-102": {"f8-0058": 1, "f8-0066": 1, "f8-0101": 1,
                    "f8-0070": 0, "f8-0083": 0, "f8-0084": 0},
    "oxford-iiit-pet": {"f8-0251": 1, "f8-0887": 1, "f8-1068": 1,
                       "f8-0064": 0, "f8-0076": 0, "f8-0088": 0},
    "cub-200": {"f8-0043": 1, "f8-0073": 1, "f8-0085": 1,
                "f8-0078": 0, "f8-0080": 0, "f8-0097": 0},
}
CRITICAL_PET_IDS = ("f8-0251", "f8-1068")
INSTALL = "%pip install -q transformers==4.51.3 accelerate==1.6.0"
RETRY_INSTALL = "%pip install -q transformers==4.57.3 accelerate==1.6.0"
RETRY_TEXT = ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1")
RETRY_VISION = ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17")
RECORDED_CONTROL_INPUTS = {
    "figure6": "cc8744cd1482c8ace6496eb926dbf753700cc0c1b3c2448cd8f359297a5042a0",
    "figure8": "48fa05f88e86fe854e65ac6862d13d5e4a619bd2183fc40f518bcb0243e919cb",
}


def parse_score(task, response):
    if task == "figure6":
        label = re.fullmatch(r"\s*(?:(?:score|decision)\s*:\s*)?([012])\s*[.!]?\s*", response, re.I)
        return int(label[1]) if label else None
    label = re.fullmatch(r"\s*(?:decision\s*:\s*)?(yes|no)\s*[.!]?\s*", response, re.I)
    return int(label[1].lower() == "yes") if label else None


def packets():
    with ZipFile(INPUTS["figure6"]) as archive:
        rows6 = json.loads(archive.read("judge-packet.json"))
    rows8 = load_json(INPUTS["figure8"])["items"]
    inputs = {"figure6": {row["id"]: row for row in rows6}, "figure8": {row["id"]: row for row in rows8}}
    if (len(rows6), len(rows8), len(inputs["figure6"]), len(inputs["figure8"])) != (96, 3072, 96, 3072):
        raise ValueError("Unexpected input counts or duplicate IDs.")
    return inputs


def controls(inputs):
    audit = load_json(FIGURE6 / "figure6-audit-seed107.json")
    if audit.get("packet_sha256", RECORDED_CONTROL_INPUTS["figure6"]) != sha256(INPUTS["figure6"]):
        raise ValueError("The Figure 6 controls must be independently labeled for this packet.")
    gold6 = {row["id"]: row["audit_score"] for row in audit["rows"]}
    if not gold6.keys() <= inputs["figure6"].keys() or sorted(gold6.values()) != [0, 1, 1, 1, 1, 2, 2, 2]:
        raise ValueError("Unexpected Figure 6 controls.")
    gold8 = {}
    for domain, labels in figure8_controls()[0].items():
        if len(labels) != 6 or sum(labels.values()) != 3 or set(labels.values()) != {0, 1}:
            raise ValueError(f"Unbalanced controls for {domain}.")
        if any(inputs["figure8"][uid]["domain"] != domain for uid in labels):
            raise ValueError(f"Control outside domain {domain}.")
        gold8.update(labels)
    return {"figure6": gold6, "figure8": gold8}


def figure8_controls():
    packet_hash = sha256(INPUTS["figure8"])
    if packet_hash == RECORDED_CONTROL_INPUTS["figure8"]:
        return FIGURE8_CONTROLS, CRITICAL_PET_IDS
    audit = load_json(ROOT / "figure8-controls.json")
    if audit["packet_sha256"] != packet_hash:
        raise ValueError("The Figure 8 controls must be independently labeled for this packet.")
    anchors, critical = audit["domains"], audit["critical_pet_ids"]
    if (anchors.keys() != FIGURE8_CONTROLS.keys() or len(set(critical)) != 2
        or any(anchors["oxford-iiit-pet"].get(uid) != 1 for uid in critical)):
        raise ValueError("The Figure 8 controls need three domains and two positive critical Pets items.")
    return anchors, critical


def protocol(gold, retry=False):
    source = Path(__file__).with_name("colab_judge_recheck.py").read_text(encoding="utf-8")
    parts = re.split(r"^# %% ([a-z]+)\n", source, flags=re.MULTILINE)
    cells = dict(zip(parts[1::2], parts[2::2], strict=True))
    cells["setup"] = inspect.getsource(parse_score) + "\n\n" + cells["setup"]
    if retry:
        cells["setup"] = cells["setup"].replace("Qwen2_5_VLForConditionalGeneration",
                                                 "Qwen3VLForConditionalGeneration")
        cells["setup"] += '\nOUTPUT = WORK / "sith-judge-recheck-retry"\n'
        cells["run"] = cells["run"].replace("SITH-Judge-Recheck-Pilot.zip", "SITH-Judge-Recheck-Retry-Pilot.zip")
        cells["run"] = cells["run"].replace("SITH-Judge-Recheck-Scores.zip", "SITH-Judge-Recheck-Retry-Scores.zip")
    roster = json.dumps({task: sorted(gold[task]) for task in TASKS}, sort_keys=True).encode()
    hashes = {task: sha256(INPUTS[task]) for task in TASKS}
    code_hash = hashlib.sha256(json.dumps([RETRY_INSTALL if retry else INSTALL, cells], sort_keys=True).encode()).hexdigest()
    return cells, roster, {"protocol_sha256": code_hash, "roster_sha256": hashlib.sha256(roster).hexdigest()}, hashes


def prepare(retry=False):
    cells, roster, identity, hashes = protocol(controls(packets()), retry=retry)
    if INPUT_BUNDLE.is_file():
        with ZipFile(INPUT_BUNDLE) as archive:
            if (archive.read("pilot-roster.json") != roster or any(
                hashlib.sha256(archive.read(INPUTS[task].name)).hexdigest() != hashes[task] for task in TASKS
            )):
                raise ValueError("Existing input bundle differs from the recorded inputs.")
    else:
        with ZipFile(INPUT_BUNDLE, "w", compression=ZIP_DEFLATED) as out:
            for task in TASKS:
                out.write(INPUTS[task], INPUTS[task].name)
            out.writestr("pilot-roster.json", roster)
    text = RETRY_TEXT if retry else (JUDGE_MODEL, JUDGE_REVISION)
    vision = RETRY_VISION if retry else (VLM, VLM_REVISION)
    constants = (
        f"TEXT_MODEL = {text!r}\nVISION_MODEL = {vision!r}\n"
        f"INPUT_FILENAMES = { {task: INPUTS[task].name for task in TASKS}!r}\nINPUT_SHA256 = {hashes!r}\n"
        f"PROTOCOL_SHA256 = {identity['protocol_sha256']!r}\nROSTER_SHA256 = {identity['roster_sha256']!r}\n"
    )
    overview = """
# SITH · Kiểm tra lại judge Figures 6 và 8

1. Chọn Colab GPU. Tải `SITH-Judge-Recheck-Inputs.zip` lên `/content/` và bấm **Run All** với `MODE = "pilot"`.
2. Tải `/content/sith-judge-recheck/SITH-Judge-Recheck-Pilot.zip` về thư mục `hybrid`. Dùng lệnh `judge_recheck.py review` trong checklist để đối chiếu với nhãn local.
3. Nếu local xuất `SITH-Judge-Recheck-Gate.json`, tải tệp đó lên `/content/`, chọn `MODE = "full"` và chạy lại. Chỉ các job đã đạt pilot với cùng checkpoint được chạy. Tải `SITH-Judge-Recheck-Scores.zip` về để tổng hợp local.

Điểm và câu trả lời gốc được lưu sau từng batch. Khi dừng giữa chừng, chạy lại cùng chế độ, checkpoint và thư mục output. Nếu thiếu VRAM, giảm `IMAGE_BATCH` hoặc `TEXT_BATCH` xuống 1.
"""
    if retry:
        overview = overview.replace("sith-judge-recheck/", "sith-judge-recheck-retry/")
        overview = overview.replace("SITH-Judge-Recheck-Pilot.zip", "SITH-Judge-Recheck-Retry-Pilot.zip")
        overview = overview.replace("SITH-Judge-Recheck-Scores.zip", "SITH-Judge-Recheck-Retry-Scores.zip")
        overview = overview.replace("judge_recheck.py review", "judge_recheck.py review --retry")
        overview += ("\nLượt này dùng Qwen3‑VL‑4B cho Figure 6 và Qwen2.5‑3B cho Figure 8. "
                     "Dùng runtime Colab GPU mới để nạp đúng phiên bản Transformers.\n")
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3",
                                                          "language": "python"}},
        "cells": [
            cell("markdown", "overview", overview),
            cell("code", "install", RETRY_INSTALL if retry else INSTALL),
            cell("code", "setup", constants + cells["setup"]),
            cell("code", "run", cells["run"]),
        ],
    }
    path = RETRY_NOTEBOOK if retry else NOTEBOOK
    save_json(path, notebook)
    print(path)
    print(INPUT_BUNDLE)


def read_results(bundle, mode, expected_ids, identity, hashes, retry):
    results = {}
    with ZipFile(bundle) as archive:
        allowed = {f"{task}.json" for task in TASKS}
        members = archive.namelist()
        if not members or len(set(members)) != len(members) or not set(members) <= allowed:
            raise ValueError("Unexpected files in the result ZIP.")
        for member in members:
            task = Path(member).stem
            raw = archive.read(member)
            result = json.loads(raw)
            expected = {"schema": "sith-judge-recheck-scores-v1", "job": task, "mode": mode,
                        "input_sha256": hashes[task], **identity}
            if any(result.get(key) != val for key, val in expected.items()):
                raise ValueError(f"Input or protocol mismatch for {task}.")
            judge = result["judge"]
            expected_judges = {"figure6": RETRY_VISION, "figure8": RETRY_TEXT} if retry else {
                "figure6": (VLM, VLM_REVISION), "figure8": (JUDGE_MODEL, JUDGE_REVISION),
            }
            if (judge.get("method") != "generate-rubric-label-v1"
                or (judge.get("model"), judge.get("revision")) != expected_judges[task]):
                raise ValueError(f"Unexpected judge identity for {task}.")
            rows = {}
            for row in result["rows"]:
                uid, score = row["id"], row["score"]
                if (uid in rows or (score is not None and type(score) is not int)
                    or score != parse_score(task, row["response"])):
                    raise ValueError(f"Invalid or duplicate judgment for {uid}.")
                rows[uid] = score
            if rows.keys() != expected_ids[task].keys():
                raise ValueError(f"Unexpected IDs for {task}.")
            results[task] = (result, rows, hashlib.sha256(raw).hexdigest())
    return results


def review(bundle, retry=False):
    gold = controls(packets())
    _, _, identity, hashes = protocol(gold, retry=retry)
    results = read_results(bundle, "pilot", gold, identity, hashes, retry)
    approved = {}
    for task, (result, rows, result_sha) in sorted(results.items()):
        if result["pilot_sha256"] is not None:
            raise ValueError(f"Unexpected prior pilot hash in {task}.")
        exact = sum(rows[uid] == score for uid, score in gold[task].items())
        valid = sum(value is not None for value in rows.values())
        if task == "figure6":
            clear = all(rows[uid] == score for uid, score in gold[task].items() if score != 1)
            passed = clear and exact >= 6 and valid == len(rows)
        else:
            anchors, critical_pet_ids = figure8_controls()
            per_domain = {domain: sum(rows[uid] == score for uid, score in labels.items())
                          for domain, labels in anchors.items()}
            print(f"Figure 8 matches by domain (out of 6): {per_domain}")
            passed = (min(per_domain.values()) >= 5 and valid == len(rows)
                      and all(rows[uid] == 1 for uid in critical_pet_ids))
        misses = [uid for uid, score in gold[task].items() if rows[uid] != score]
        print(f"{task}: {'PASS' if passed else 'FAIL'}, {exact}/{len(rows)} exact, "
              f"{valid} valid responses, mismatches: {misses}")
        if passed:
            approved[task] = {"judge": result["judge"], "input_sha256": hashes[task], "pilot_sha256": result_sha}
    if not approved:
        raise SystemExit("No job passed. Use the pilot responses to choose the next judge or prompt.")
    gate = ROOT / "local-completion" / "judge-recheck-gates" / sha256(bundle)[:12] / GATE.name
    gate.parent.mkdir(parents=True, exist_ok=True)
    save_json(gate, {"schema": "sith-judge-recheck-gate-v1", **identity, "approved": approved})
    print(f"Upload {gate} to /content/ on Colab.")


def summarize(bundle, gate_path, retry=False):
    inputs = packets()
    _, _, identity, hashes = protocol(controls(inputs), retry=retry)
    gate = load_json(gate_path)
    if gate.get("schema") != "sith-judge-recheck-gate-v1" or any(gate.get(k) != v for k, v in identity.items()):
        raise ValueError("Gate protocol mismatch.")
    results = read_results(bundle, "full", inputs, identity, hashes, retry)
    key6 = load_json(FIGURE6 / "judge-key.json")
    key8 = load_json(ROOT / "figure8-judge-key.json")
    if (key6.keys() != inputs["figure6"].keys() or key8["items"].keys() != inputs["figure8"].keys()
        or key8["packet_sha256"] != hashes["figure8"]):
        raise ValueError("Local comparison keys do not match the inputs.")
    output = {}
    for task, (result, rows, _) in sorted(results.items()):
        expected_gate = {"judge": result["judge"], "input_sha256": hashes[task], "pilot_sha256": result["pilot_sha256"]}
        if gate["approved"].get(task) != expected_gate:
            raise ValueError(f"The {task} result does not match its passing pilot.")
        grouped = defaultdict(list)
        for uid, score in rows.items():
            if task == "figure6":
                layer, method = key6[uid]["layer"], key6[uid]["method"]
                group = (f"layer {layer} {method}", PAPER6[method][layer - 20])
            else:
                job = key8["items"][uid]["job"]
                group = (job, key8["paper_alignment_pct"][job])
            grouped[group].append(score)
        scale, expected_sizes = (50, [8] * 12) if task == "figure6" else (100, [512] * 6)
        if sorted(map(len, grouped.values())) != expected_sizes:
            raise ValueError(f"Unexpected group coverage for {task}.")
        summary = []
        for (name, paper), values in sorted(grouped.items()):
            valid = [value for value in values if value is not None]
            local = mean(valid) * scale if valid else None
            summary.append({"group": name, "n": len(values), "n_valid": len(valid), "local_pct": local,
                            "paper_approx_pct": paper, "difference_pp": local - paper if valid else None,
                            "missing_score_bounds_pct": [sum(valid) * scale / len(values),
                                                         (sum(valid) * scale + (len(values) - len(valid)) * 100)
                                                         / len(values)]})
        output[task] = {"judge": result["judge"], "groups": summary}
    path = ROOT / "local-completion" / f"judge-recheck-summary-{sha256(bundle)[:12]}.json"
    save_json(path, {"score_zip_sha256": sha256(bundle), **identity, **output})
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    review_command = commands.add_parser("review")
    review_command.add_argument("scores", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("scores", type=Path)
    summary.add_argument("gate", type=Path)
    for command in (prepare_command, review_command, summary):
        command.add_argument("--retry", action="store_true", help="Use the second pilot notebook protocol.")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(retry=args.retry)
    elif args.command == "review":
        review(args.scores, retry=args.retry)
    else:
        summarize(args.scores, args.gate, retry=args.retry)
