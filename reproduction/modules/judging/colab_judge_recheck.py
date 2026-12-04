"""Cell source for SITH-Judge-Recheck-Colab.ipynb."""

# %% setup
import gc
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

MODE = "pilot"  # Change to "full" after reviewing the pilot on local.
WORK = Path("/content")
INPUT = WORK / "SITH-Judge-Recheck-Inputs.zip"
GATE = WORK / "SITH-Judge-Recheck-Gate.json"
OUTPUT = WORK / "sith-judge-recheck"
TEXT_BATCH, IMAGE_BATCH = 16, 2

# Optional Figure 8 checkpoint for a fresh pilot with a larger text judge:
# TEXT_MODEL = ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def judge_identity(task):
    model, revision = VISION_MODEL if task == "figure6" else TEXT_MODEL
    return {"model": model, "revision": revision, "method": "generate-rubric-label-v1",
            "dtype": "float16", "transformers": transformers.__version__}


def load_model(task, judge):
    args = {"revision": judge["revision"], "torch_dtype": torch.float16, "use_safetensors": True,
            "attn_implementation": "sdpa", "device_map": {"": "cuda"}}
    model_id = judge["model"]
    if task == "figure6":
        processor = AutoProcessor.from_pretrained(model_id, revision=judge["revision"])
        processor.tokenizer.padding_side = "left"
        return processor, Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **args).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=judge["revision"], padding_side="left")
    return tokenizer, AutoModelForCausalLM.from_pretrained(model_id, **args).eval()


VISION_RUBRIC = (
    "Judge the relation between the concepts and the four-panel collage. "
    "Use 2 if at least two images show the same relevant theme, or one shows a listed concept clearly "
    "and the other images do not contradict it. Use 1 for weak or unclear evidence. "
    "Use 0 for no reasonable relation. Output only 0, 1, or 2.\n"
)


def prompt_for(task, frontend, packet, row):
    concepts = [value.replace("<|", "〈|") for value in row["concepts"]]
    if task == "figure6":
        content = [{"type": "image"}, {"type": "text", "text": VISION_RUBRIC + "Concepts: " + ", ".join(concepts)}]
    else:
        content = "\n".join([packet["rubrics"][row["domain"]], packet["instruction"],
                             *("- " + value for value in concepts)])
    return frontend.apply_chat_template([{"role": "user", "content": content}],
                                        tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate(task, frontend, model, packet, archive, rows):
    prompts = [prompt_for(task, frontend, packet, row) for row in rows]
    if task == "figure6":
        images = []
        for row in rows:
            with Image.open(io.BytesIO(archive.read(row["image"]))) as image:
                images.append(image.convert("RGB"))
        inputs = frontend(text=prompts, images=images, padding=True, return_tensors="pt")
        tokenizer = frontend.tokenizer
    else:
        inputs = frontend(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        tokenizer = frontend
    inputs = inputs.to("cuda")
    generated = model.generate(**inputs, max_new_tokens=16, do_sample=False, use_cache=True,
                               pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# %% run
def score_rows(task, rows, packet, archive, judge, pilot_sha):
    ids = {row["id"] for row in rows}
    identity = {"schema": "sith-judge-recheck-scores-v1", "job": task, "mode": MODE,
                "input_sha256": INPUT_SHA256[task], "protocol_sha256": PROTOCOL_SHA256,
                "roster_sha256": ROSTER_SHA256, "judge": judge, "pilot_sha256": pilot_sha}
    digest = sha256(json.dumps(identity, sort_keys=True).encode())
    path = OUTPUT / f"{task}-{MODE}-{digest[:16]}.json"
    result = json.loads(path.read_bytes()) if path.is_file() else {**identity, "rows": []}
    if any(result.get(key) != val for key, val in identity.items()):
        raise ValueError(f"Checkpoint identity differs for {task}.")
    saved = {row["id"]: row for row in result["rows"]}
    if len(ids) != len(rows) or len(saved) != len(result["rows"]) or not saved.keys() <= ids:
        raise ValueError(f"Duplicate or unexpected IDs for {task}.")
    todo = [row for row in rows if row["id"] not in saved]
    if todo:
        frontend, model = load_model(task, judge)
        batch = IMAGE_BATCH if task == "figure6" else TEXT_BATCH
        for start in range(0, len(todo), batch):
            items = todo[start:start + batch]
            for row, response in zip(items, generate(task, frontend, model, packet, archive, items), strict=True):
                saved[row["id"]] = {"id": row["id"], "score": parse_score(task, response), "response": response}
            result["rows"] = [saved[row["id"]] for row in rows if row["id"] in saved]
            write_json(path, result)
            if len(saved) == len(rows) or len(saved) % 128 < batch:
                print(f"{task}: {len(saved)}/{len(rows)}", flush=True)
    return path


def run_task(task, raw, roster, judge, pilot_sha):
    if task == "figure6":
        with ZipFile(io.BytesIO(raw)) as archive:
            rows = json.loads(archive.read("judge-packet.json"))
            if MODE == "pilot":
                rows = [row for row in rows if row["id"] in roster]
            return score_rows(task, rows, None, archive, judge, pilot_sha)
    packet = json.loads(raw)
    rows = packet["items"]
    if MODE == "pilot":
        rows = [row for row in rows if row["id"] in roster]
    return score_rows(task, rows, packet, None, judge, pilot_sha)


def main():
    if MODE not in {"pilot", "full"} or min(TEXT_BATCH, IMAGE_BATCH) < 1:
        raise ValueError("Choose pilot or full and positive batch sizes.")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime.")
    if not INPUT.is_file():
        raise FileNotFoundError(f"Upload {INPUT.name} to {WORK}.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gate = None
    if MODE == "full":
        if not GATE.is_file():
            raise FileNotFoundError(f"Upload {GATE.name} exported by the local pilot review.")
        gate = json.loads(GATE.read_bytes())
        if (gate.get("schema"), gate.get("protocol_sha256"), gate.get("roster_sha256")) != (
            "sith-judge-recheck-gate-v1", PROTOCOL_SHA256, ROSTER_SHA256,
        ):
            raise ValueError("This gate does not match the notebook and pilot roster.")

    completed, failures = {}, {}
    with ZipFile(INPUT) as bundle:
        raw_roster = bundle.read("pilot-roster.json")
        if sha256(raw_roster) != ROSTER_SHA256:
            raise ValueError("The pilot roster differs from the generated input bundle.")
        roster = json.loads(raw_roster)
        for task, name in INPUT_FILENAMES.items():
            judge = judge_identity(task)
            pilot_sha = None
            if gate is not None:
                approved = gate["approved"].get(task)
                if approved is None or approved["judge"] != judge or approved["input_sha256"] != INPUT_SHA256[task]:
                    print(f"{task}: awaiting a passing pilot for this judge.", flush=True)
                    continue
                pilot_sha = approved["pilot_sha256"]
            try:
                raw = bundle.read(name)
                if sha256(raw) != INPUT_SHA256[task]:
                    raise ValueError(f"Input SHA-256 mismatch for {task}.")
                completed[task] = run_task(task, raw, set(roster[task]), judge, pilot_sha)
            except Exception as error:
                failures[task] = f"{type(error).__name__}: {error}"
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    if completed:
        path = OUTPUT / ("SITH-Judge-Recheck-Pilot.zip" if MODE == "pilot" else "SITH-Judge-Recheck-Scores.zip")
        pending = path.with_suffix(".tmp")
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            for task, source in completed.items():
                archive.write(source, f"{task}.json")
        pending.replace(path)
        print(f"Download {path}", flush=True)
    if failures or not completed:
        raise RuntimeError(f"Completed {list(completed)}. Jobs to resolve: {failures or 'no approved jobs'}.")


main()
