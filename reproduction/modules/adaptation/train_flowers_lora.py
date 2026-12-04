"""Train and export the recorded SITH adaptation protocol."""

import os
from pathlib import Path

PROFILE = os.environ.get("SITH_TRAIN_PROFILE", "full")
SEED = 11
MICROBATCH = 4
EVAL_BATCH = 16
EFFECTIVE_BATCH = 64
WORKERS = int(os.environ.get("SITH_TRAIN_WORKERS", "2"))
OUTPUT_ROOT = Path("/content/sith-lora-flowers")
# Optional after mounting Drive: Path("/content/drive/MyDrive/SITH-LoRA")
LAYERS = (20, 21, 22, 23)
LORA_RANK, LORA_ALPHA = 8, 16
LR = 1e-4
WEIGHT_MODEL = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
WEIGHT_REVISION = "1627032197142fbe2a7cfec626f4ced3ae60d07a"
WEIGHT_SHA256 = "5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b"
FLOWERS_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
FLOWERS_MD5 = "52808999861908f626f3c1f4e79d11fa"

if PROFILE not in ("pilot", "full"):
    raise ValueError("PROFILE must be pilot or full.")
if MICROBATCH < 1 or EFFECTIVE_BATCH % MICROBATCH:
    raise ValueError("MICROBATCH must divide the effective batch size.")
if EVAL_BATCH < 1:
    raise ValueError("EVAL_BATCH must be positive.")
EPOCHS, FRACTION = (1, .20) if PROFILE == "pilot" else (10, 1.0)
ACCUMULATE = EFFECTIVE_BATCH // MICROBATCH
RUN = OUTPUT_ROOT / f"{PROFILE}-seed{SEED}"
OUTPUT_ROOT = Path(os.environ.get("SITH_TRAIN_OUTPUT", str(OUTPUT_ROOT)))
RUN = OUTPUT_ROOT / f"{PROFILE}-seed{SEED}"


import hashlib
import json
import os
from pathlib import Path

BUNDLE_PATH = Path(os.environ["SITH_TRAIN_BUNDLE"])
BUNDLE_INFO = json.loads(Path(str(BUNDLE_PATH) + ".json").read_text(encoding="utf-8"))
SOURCE_COMMIT = BUNDLE_INFO["source_commit"]
SOURCE_IDENTITY = BUNDLE_INFO["source_identity"]
BUNDLE_SHA256 = BUNDLE_INFO["bundle_sha256"]
TRAINING_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
if BUNDLE_INFO["training"][Path(__file__).name] != TRAINING_SHA256:
    raise ValueError("Training runner does not match the source bundle.")
LOCAL_RESULTS = {}


import base64
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import PurePosixPath

import torch
from huggingface_hub import hf_hub_download

if sys.version_info < (3, 12):
    raise RuntimeError("The current SITH checkout needs Python 3.12 or later. Select a recent Colab runtime.")
if not torch.cuda.is_available():
    raise RuntimeError("Select a Colab GPU kernel and restart from the first cell.")
DRIVE_ROOT = Path("/content/drive/MyDrive")
if OUTPUT_ROOT.is_relative_to(DRIVE_ROOT) and not DRIVE_ROOT.is_dir():
    raise FileNotFoundError("Mount Google Drive in Colab before choosing a Drive checkpoint path.")
LOCAL_ASSETS = Path("/content/sith-lora-assets")
DATA = LOCAL_ASSETS / "data"
FLOWERS = DATA / "flowers-102"
print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, flush=True)


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def prepare_assets():
    bundle = BUNDLE_PATH.read_bytes()
    if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Source/data manifest SHA-256 mismatch.")
    source_dir = LOCAL_ASSETS / SOURCE_COMMIT / BUNDLE_SHA256[:12]
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for name in archive.namelist():
            internal = PurePosixPath(name)
            if internal.is_absolute() or ".." in internal.parts:
                raise ValueError(f"Invalid entry in the embedded bundle: {name}")
        archive.extractall(source_dir)
    if str(source_dir / "src") not in sys.path:
        sys.path.insert(0, str(source_dir / "src"))
    FLOWERS.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "split_coop.csv"):
        (FLOWERS / name).write_bytes((source_dir / "flowers-102" / name).read_bytes())
    with (FLOWERS / "split_coop.csv").open(newline="", encoding="utf-8") as file:
        image_names = {row["filename"] for row in csv.DictReader(file)}
    if len(image_names) != 8189 or any(not re.fullmatch(r"image_\d{5}\.jpg", name) for name in image_names):
        raise ValueError("Unexpected Flowers 102 split filenames.")
    if not all((FLOWERS / "jpg" / name).is_file() for name in image_names):
        archive_path = LOCAL_ASSETS / "102flowers.tgz"
        if not archive_path.is_file() or digest(archive_path, "md5") != FLOWERS_MD5:
            pending = archive_path.with_suffix(".part")
            print("Downloading the Oxford Flowers 102 images", flush=True)
            urllib.request.urlretrieve(FLOWERS_URL, pending)
            if digest(pending, "md5") != FLOWERS_MD5:
                raise ValueError("Oxford image archive checksum mismatch.")
            pending.replace(archive_path)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = [member for member in archive.getmembers() if member.isfile()
                       and PurePosixPath(member.name).parent == PurePosixPath("jpg")
                       and PurePosixPath(member.name).name in image_names]
            if {PurePosixPath(member.name).name for member in members} != image_names:
                raise ValueError("Oxford archive is missing images required by the checkout splits.")
            archive.extractall(FLOWERS, members=members, filter="data")
    print("Loading the pinned ViT-L/14 checkpoint", flush=True)
    checkpoint_path = Path(hf_hub_download(WEIGHT_MODEL, "open_clip_pytorch_model.bin", revision=WEIGHT_REVISION))
    if digest(checkpoint_path) != WEIGHT_SHA256:
        raise ValueError("OpenCLIP checkpoint SHA-256 mismatch.")
    return source_dir, checkpoint_path


SOURCE_DIR, CHECKPOINT_PATH = prepare_assets()

import math
import random
import time
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import sith
from sith.datasets import Flowers102Dataset
from sith.modeling import MultiheadAttention, replace_attn, replace_linear_with_lora
from sith.prompts.openai import FLOWERS102_TEMPLATES

if not Path(sith.__file__).is_relative_to(SOURCE_DIR / "src"):
    raise RuntimeError("Restart the kernel so the notebook uses the embedded checkout.")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stratified_subset(labels, fraction, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    return sorted(i for group in groups.values() for i in rng.sample(group, max(1, round(fraction * len(group)))))


def build_model(checkpoint_path, data_root):
    seed_everything(SEED)
    torch.set_float32_matmul_precision("highest")
    clip, train_transform, eval_transform = sith.create_model_and_transforms(
        "ViT-L-14", str(checkpoint_path), device="cuda",
    )
    train = Flowers102Dataset(data_root, "train", transform=train_transform)
    val = Flowers102Dataset(data_root, "val", transform=eval_transform)
    if (len(train), len(val), len(train.classes)) != (4093, 1633, 102) or val.classes != train.classes:
        raise ValueError("Train and validation do not match the embedded Flowers splits.")
    indices = stratified_subset(train.labels, FRACTION, SEED)
    train_subset = Subset(train, indices)
    head = sith.create_classification_head(clip.eval(), train.classes, templates=FLOWERS102_TEMPLATES,
                                          quiet=True, device="cuda").eval().requires_grad_(False)
    encoder = clip.image_encoder
    del clip
    preview = torch.stack([val[i][0] for i in range(2)]).cuda()
    with torch.no_grad():
        reference = head(encoder(preview))
    replace_attn(encoder, MultiheadAttention, layer_indices=list(LAYERS))
    replace_linear_with_lora(encoder, LORA_RANK, LORA_ALPHA, ["v", "o"], layer_indices=list(LAYERS))
    encoder.eval().requires_grad_(False)
    adapters = {name: p.requires_grad_(True) for name, p in encoder.named_parameters()
                if name.endswith((".lora_a", ".lora_b"))}
    if len(adapters) != len(LAYERS) * 4 or any(not p.is_floating_point() for p in adapters.values()):
        raise RuntimeError("Unexpected trainable parameters.")
    with torch.no_grad():
        patched = head(encoder(preview))
        torch.testing.assert_close(patched, reference, atol=0.005, rtol=0.001)
        parity = (patched - reference).abs().max().item()
    return encoder, head, adapters, train_subset, val, eval_transform, parity


def loader(dataset, *, shuffle=False, seed=SEED, batch_size=MICROBATCH):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True, num_workers=WORKERS,
                      generator=torch.Generator().manual_seed(seed))


def train_epoch(encoder, head, batches, optimizer, scaler, dtype):
    encoder.train()
    optimizer.zero_grad(set_to_none=True)
    samples = len(batches.dataset)
    seen, correct, steps, skipped = 0, 0, 0, 0
    losses = 0.
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step, (images, labels) in enumerate(batches):
        images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
        window_start = (step // ACCUMULATE) * EFFECTIVE_BATCH
        window_size = min(EFFECTIVE_BATCH, samples - window_start)
        with torch.autocast("cuda", dtype=dtype):
            logits = head(encoder(images))
        loss = F.cross_entropy(logits.float(), labels, reduction="sum")
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")
        scaler.scale(loss / window_size).backward()
        losses += loss.detach().item()
        correct += int((logits.detach().argmax(1) == labels).sum())
        seen += len(labels)
        if (step + 1) % ACCUMULATE == 0 or step + 1 == len(batches):
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < scale)
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            if steps in (2, 5) or seen == samples:
                print(f"steps {steps} | images {seen}/{samples} | {seen/(time.monotonic()-started):.1f} img/s",
                      flush=True)
    if seen != samples or steps <= skipped:
        raise RuntimeError("Failed to complete a valid training epoch.")
    return {"n": seen, "loss": losses / seen, "accuracy_pct": 100 * correct / seen,
            "optimizer_updates": steps - skipped, "overflow_skips": skipped,
            "seconds": round(time.monotonic() - started, 2), "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


@torch.inference_mode()
def evaluate(encoder, head, dataset, dtype):
    encoder.eval()
    correct, total, loss = 0, 0, 0.
    for images, labels in loader(dataset, batch_size=EVAL_BATCH):
        images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            logits = head(encoder(images))
        loss += F.cross_entropy(logits.float(), labels, reduction="sum").item()
        correct += int((logits.argmax(1) == labels).sum())
        total += len(labels)
    if total != len(dataset) or total == 0 or not math.isfinite(loss):
        raise RuntimeError("Invalid evaluation coverage or loss.")
    return {"n": total, "correct": correct, "accuracy_pct": 100 * correct / total, "loss": loss / total}


encoder, head, adapters, train, validation, eval_transform, parity = build_model(CHECKPOINT_PATH, DATA)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
print(f"Train {len(train)} | val {len(validation)} | AMP {dtype} | "
      f"adapter parameters {sum(p.numel() for p in adapters.values()):,} | initial max logit delta {parity:.6g}")

def atomic_write(path, write):
    pending = path.with_suffix(path.suffix + ".tmp")
    write(pending)
    pending.replace(path)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"))


RUN.mkdir(parents=True, exist_ok=True)
manifest = {"profile": PROFILE, "source_commit": SOURCE_COMMIT, "source_identity": SOURCE_IDENTITY, "source_bundle_sha256": BUNDLE_SHA256,
            "training_sha256": TRAINING_SHA256, "backbone": "ViT-L-14", "weight_sha256": WEIGHT_SHA256,
            "split_sha256": digest(FLOWERS / "split_coop.csv"), "metadata_sha256": digest(FLOWERS / "metadata.csv"),
            "seed": SEED, "layers": list(LAYERS), "rank": LORA_RANK, "alpha": LORA_ALPHA,
            "lr": LR, "optimizer": "AdamW", "weight_decay": 0., "epochs": EPOCHS,
            "train_fraction": FRACTION, "microbatch": MICROBATCH, "eval_batch": EVAL_BATCH,
            "effective_batch": EFFECTIVE_BATCH,
            "train_indices": list(train.indices), "amp": str(dtype), "workers": WORKERS,
            "eval_transform": repr(eval_transform), "torch": str(torch.__version__),
            "torchvision": version("torchvision"), "open_clip": version("open-clip-torch"),
            "gpu": torch.cuda.get_device_name()}
manifest_path = RUN / "manifest.json"
if manifest_path.is_file() and json.loads(manifest_path.read_bytes()) != manifest:
    raise ValueError(f"Run settings changed. Choose a new OUTPUT_ROOT or SEED before writing to {RUN}.")
if not manifest_path.is_file():
    write_json(manifest_path, manifest)

optimizer = torch.optim.AdamW(adapters.values(), lr=LR, weight_decay=0.)
scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
checkpoint = RUN / "lora-resume.pt"
if checkpoint.is_file():
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if set(state["adapters"]) != set(adapters):
        raise ValueError("Checkpoint adapter keys do not match.")
    with torch.no_grad():
        for name, param in adapters.items():
            param.copy_(state["adapters"][name])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    history = state["history"]
else:
    print("Evaluating the zero-initialized adapters on validation", flush=True)
    history = [{"epoch": 0, "validation": evaluate(encoder, head, validation, dtype)}]

for epoch in range(history[-1]["epoch"] + 1, EPOCHS + 1):
    seed_everything(SEED + epoch)
    print(f"Training epoch {epoch}/{EPOCHS}", flush=True)
    train_metrics = train_epoch(encoder, head, loader(train, shuffle=True, seed=SEED + epoch), optimizer, scaler, dtype)
    val_metrics = evaluate(encoder, head, validation, dtype)
    if not any(torch.count_nonzero(p).item() for name, p in adapters.items() if name.endswith(".lora_b")):
        raise RuntimeError("The adapter B matrices did not update.")
    history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
    state = {"adapters": {name: p.detach().cpu() for name, p in adapters.items()},
             "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history}
    atomic_write(checkpoint, lambda p: torch.save(state, p))
    write_json(RUN / "metrics.json", {"history": history})
    print(f"Validation accuracy {val_metrics['accuracy_pct']:.2f}%", flush=True)

def vo_factors(attention, v, o):
    h, r, d = attention.num_heads, attention.head_dim, attention.embed_dim
    return v.float().reshape(h, r, d).transpose(1, 2), o.float().reshape(d, h, r).permute(1, 2, 0)


def compact_svd(a, b):
    # A B = Qa (Ra Rb^T) Qb^T. The core is 64x64 for VO and 128x128 for delta VO.
    qa, ra = torch.linalg.qr(a, mode="reduced")
    qb, rb = torch.linalg.qr(b.transpose(-2, -1), mode="reduced")
    core_u, s, core_vh = torch.linalg.svd(ra @ rb.transpose(-2, -1), full_matrices=False)
    u, vh = qa @ core_u, core_vh @ qb.transpose(-2, -1)
    pivot = u.abs().argmax(dim=-2, keepdim=True)
    sign = u.gather(-2, pivot).sign().transpose(-2, -1)
    return s, vh * sign


def spectral_cosine(s_pre, v_pre, s_post, v_post):
    weighted = (v_pre @ v_post.transpose(-2, -1)).abs().clamp_max(1)
    weighted = (weighted * s_pre.unsqueeze(-1) * s_post.unsqueeze(-2)).double().cpu().numpy()
    h, rank, _ = weighted.shape
    head = np.arange(h)
    energy = np.zeros(h, dtype=np.float64)
    for _ in range(rank):
        best = weighted.reshape(h, -1).argmax(axis=1)
        row, col = best // rank, best % rank
        energy += weighted[head, row, col] ** 2
        weighted[head, row, :] = -np.inf
        weighted[head, :, col] = -np.inf
    denominator = (s_pre.double() * s_post.double()).square().sum(-1).cpu().numpy()
    if np.any(denominator <= 0):
        raise ValueError("Cannot score a zero-energy VO matrix.")
    scores = np.sqrt(energy / denominator)
    if np.any(scores > 1.0001):
        raise ValueError("Spectral cosine exceeds the numerical tolerance for [0, 1].")
    return np.minimum(scores, 1.)


@torch.inference_mode()
def analyze(encoder):
    torch.set_float32_matmul_precision("highest")
    rows, deltas = [], {}
    for layer in LAYERS:
        attention = encoder.transformer.resblocks[layer].attn
        v, o = attention.v_lin, attention.o_lin
        pre_a, pre_b = vo_factors(attention, v.linear.weight, o.linear.weight)
        da, db = vo_factors(attention, v.scaling * (v.lora_b @ v.lora_a), o.scaling * (o.lora_b @ o.lora_a))
        post_a, post_b = pre_a + da, pre_b + db
        pre_s, pre_vh = compact_svd(pre_a, pre_b)
        post_s, post_vh = compact_svd(post_a, post_b)
        similarities = spectral_cosine(pre_s, pre_vh, post_s, post_vh)
        # Delta is dA B_post + A_pre dB. Factor it without subtracting two large VO matrices.
        delta_s, delta_vh = compact_svd(torch.cat([da, pre_a], dim=-1), torch.cat([post_b, db], dim=-2))
        rank_mask = (delta_s[:, :1] > 0) & (delta_s >= delta_s[:, :1] * 1e-4)
        effective = rank_mask.sum(dim=-1)
        deltas[layer] = {"right_vectors": delta_vh[:, :8].cpu(), "singular_values": delta_s[:, :8].cpu(),
                         "valid": rank_mask[:, :8].cpu()}
        ratios = (delta_s.norm(dim=-1) / pre_s.norm(dim=-1)).cpu().tolist()
        for h, (score, rank, ratio) in enumerate(zip(similarities, effective.tolist(), ratios, strict=True)):
            rows.append({"layer": layer, "head": h, "spectral_cosine": float(score),
                         "delta_effective_rank": rank, "relative_delta_vo_frobenius": ratio})
    if len(rows) != 64 or not all(math.isfinite(row["spectral_cosine"]) for row in rows):
        raise ValueError("Expected 64 finite per-head geometry rows.")
    if not any(row["delta_effective_rank"] for row in rows):
        raise ValueError("No task directions were detected.")
    return rows, deltas


encoder.eval()
rows, deltas = analyze(encoder)
with (RUN / "figure7-spectral.csv").open("w", newline="", encoding="utf-8") as file:
    out = csv.DictWriter(file, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
torch.save({"layout": "layer -> head, vector, residual_dim", "fold_ln": False, "layers": deltas}, RUN / "figure8-delta-vo.pt")
metrics = {"history": history, "mean_spectral_cosine": float(np.mean([r["spectral_cosine"] for r in rows]))}
if PROFILE == "full":
    test = Flowers102Dataset(DATA, "test", transform=eval_transform)
    if len(test) != 2463 or test.classes != validation.classes:
        raise ValueError("Test does not match the embedded Flowers split.")
    metrics["test"] = evaluate(encoder, head, test, dtype)
write_json(RUN / "metrics.json", metrics)

bundle_path = RUN / "SITH-LoRA-Flowers-results.zip"
with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for name in ("manifest.json", "metrics.json", "figure7-spectral.csv", "figure8-delta-vo.pt", "lora-resume.pt"):
        bundle.write(RUN / name, name)
print(f"Mean spectral cosine {metrics['mean_spectral_cosine']:.6f}")
print(f"In VS Code, use the Colab sidebar to download {bundle_path}")
