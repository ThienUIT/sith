"""Colab notebook cells for blind coherence scoring (Layer 23 pilot)."""

# %% setup
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

PACKET_PATH = Path("/content/coherence-packet.json")
USE_COLAB_WEB_UI = False  # Đặt True khi chạy trong trang web Colab.
USE_DRIVE_CHECKPOINT = False
BATCH_SIZE = 16
PILOT_OK = False

if not torch.cuda.is_available():
    raise RuntimeError("VS Code cần kernel Colab có GPU. Trên web Colab, chọn Runtime > Change runtime type > GPU.")
print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
if USE_DRIVE_CHECKPOINT:
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.is_dir() and USE_COLAB_WEB_UI:
        from google.colab import drive

        drive.mount("/content/drive")
    if not drive_root.is_dir():
        raise FileNotFoundError("Trong VS Code, chạy Colab: Mount Google Drive to Server... rồi chạy cell được chèn.")
    output_dir = drive_root / "SITH-Coherence"
else:
    output_dir = Path("/content/sith-coherence")
output_dir.mkdir(parents=True, exist_ok=True)

# %% input
if PACKET_PATH.is_file():
    packet_bytes = PACKET_PATH.read_bytes()
elif USE_COLAB_WEB_UI:
    from google.colab import files

    print("Chọn coherence-packet.json đã xuất từ repo SITH.")
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Chọn đúng một gói JSON.")
    packet_bytes = next(iter(uploaded.values()))
else:
    raise FileNotFoundError(f"Thiếu {PACKET_PATH}. Trong VS Code, bấm phải coherence-packet.json > Upload to Colab.")

packet_sha = hashlib.sha256(packet_bytes).hexdigest()
packet = json.loads(packet_bytes)
expected_ids = [f"coh-{i:03d}" for i in range(120)]
if (packet.get("schema"), packet.get("task")) != ("sith-coherence-judge-input-v1", "layer23-coherence-pilot"):
    raise ValueError("Gói đầu vào không đúng schema/task.")
if [row["id"] for row in packet["rows"]] != expected_ids or packet["prompt"].count("{concepts}") != 1:
    raise ValueError("Gói đầu vào phải có đúng 120 ID (coh-000..coh-119) và một placeholder {concepts}.")
print(f"{len(expected_ids)} clusters | commit {packet['commit'][:7]} | SHA-256 {packet_sha}")

# %% model
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=REVISION, torch_dtype=torch.float16, use_safetensors=True,
    attn_implementation="sdpa",
).to("cuda").eval()

digit_tokens = [tokenizer.encode(str(score), add_special_tokens=False) for score in range(1, 6)]
if any(len(tokens) != 1 for tokens in digit_tokens) or len({tokens[0] for tokens in digit_tokens}) != 5:
    raise ValueError("Unexpected tokenization for the five score labels.")
digit_ids = torch.tensor([tokens[0] for tokens in digit_tokens], device="cuda")


def render_theme_prefix(concepts: str) -> str:
    prompt = packet["prompt"].replace("{concepts}", concepts)
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True) + "Theme: "


example_score_prompt = render_theme_prefix(packet["rows"][0]["concepts"]) + "none\nScore: "
base_tokens = tokenizer.encode(example_score_prompt, add_special_tokens=False)
for score, tokens in enumerate(digit_tokens, 1):
    if tokenizer.encode(example_score_prompt + str(score), add_special_tokens=False) != base_tokens + tokens:
        raise ValueError("The score token must be a single continuation after 'Score: '.")


@torch.inference_mode()
def score_batch(rows):
    prefixes = [render_theme_prefix(row["concepts"]) for row in rows]
    gen_inputs = tokenizer(prefixes, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
    prompt_len = gen_inputs["input_ids"].shape[1]
    generated = model.generate(
        **gen_inputs,
        max_new_tokens=16,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    themes = []
    score_prompts = []
    for prefix, seq in zip(prefixes, generated[:, prompt_len:], strict=True):
        raw = tokenizer.decode(seq, skip_special_tokens=True)
        first_line = raw.splitlines()[0].strip() if raw.strip() else "none"
        theme = first_line.removeprefix("Theme:").strip() or "none"
        themes.append(theme)
        score_prompts.append(f"{prefix}{theme}\nScore: ")

    batch = tokenizer(score_prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
    positions = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    logits = model(**batch, position_ids=positions, logits_to_keep=1, use_cache=False).logits[:, -1]
    probabilities = logits.index_select(-1, digit_ids).float().softmax(dim=-1).cpu().tolist()
    return [
        {"id": row["id"], "theme": theme, "score": max(range(5), key=p.__getitem__) + 1, "probabilities": p}
        for row, theme, p in zip(rows, themes, probabilities, strict=True)
    ]


judge = {"model": MODEL_ID, "revision": REVISION, "method": "theme-then-next-token-argmax-1-to-5",
         "transformers": transformers.__version__, "dtype": "float16"}
output = output_dir / f"coherence-scores-{packet_sha[:12]}.json"
result = {"schema": "sith-coherence-judge-scores-v1", "packet_sha256": packet_sha, "judge": judge,
          "runtimes": [], "rows": []}
if output.exists():
    existing = json.loads(output.read_text(encoding="utf-8"))
    for key in ("schema", "packet_sha256", "judge"):
        if existing[key] != result[key]:
            raise ValueError(f"Checkpoint differs in {key}: {output}")
    result = existing
scored = {row["id"]: row for row in result["rows"]}
runtime = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
if runtime not in result["runtimes"]:
    result["runtimes"].append(runtime)


def save_scores():
    result["rows"] = [scored[id_] for id_ in expected_ids if id_ in scored]
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)


def score_pending(rows):
    pending = [row for row in rows if row["id"] not in scored]
    for offset in range(0, len(pending), BATCH_SIZE):
        batch = pending[offset:offset + BATCH_SIZE]
        for answer in score_batch(batch):
            scored[answer["id"]] = answer
        save_scores()
        print(f"Saved {len(scored)}/{len(expected_ids)} scores", flush=True)

# %% pilot
PILOT_OK = False
synthetic = [
    {"id": "coherent-control", "concepts": "- 0.32 cat whiskers\n- 0.20 feline fur\n- 0.15 purring sound"},
    {"id": "incoherent-control", "concepts": "- 0.29 quantum tunneling\n- 0.21 vintage toaster\n- 0.19 municipal zoning\n- 0.12 hiking trail"},
]
checks = score_batch(synthetic)
print("Rubric checks:", [(row["id"], row["theme"], row["score"]) for row in checks])
if checks[0]["score"] < 4 or checks[1]["score"] > 2:
    raise RuntimeError("Judge failed a simple coherence rubric control. Review before full scoring.")
sample = packet["rows"][:8]
score_pending(sample)
for row in sample:
    ans = scored[row["id"]]
    print(row["id"], ans["score"], f"[{ans['theme']}]", row["concepts"].replace("\n", " | "))
PILOT_OK = True

# %% full
RUN_FULL = False  # Bật True sau khi xem kết quả pilot.
if RUN_FULL:
    if not PILOT_OK:
        raise RuntimeError("Run the pilot cell successfully before full scoring.")
    score_pending(packet["rows"])
    if set(scored) != set(expected_ids):
        raise RuntimeError("The run is incomplete.")
    save_scores()
    print(f"Đã lưu {len(scored)} điểm tại {output}")
    if USE_COLAB_WEB_UI:
        from google.colab import files

        files.download(str(output))
    elif not USE_DRIVE_CHECKPOINT:
        print("Mở thanh Colab trong VS Code > sith-coherence > bấm phải file điểm > Download…")
else:
    print("Để chấm toàn bộ 120 cụm, đặt RUN_FULL = True và chạy lại cell này.")
