"""Train and export the recorded SITH adaptation protocol."""

"""CUB-200-2011 asset checks and validation split shared by Colab and local."""

import hashlib
import json
import tarfile
from pathlib import PurePosixPath


CUB_DATASET = "CUB_200_2011"
CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
CUB_MD5 = "97eceeb196236b17998738112f37df78"
CUB_SIZES = (4794, 1200, 5794, 200)
CUB_METADATA = ("classes.txt", "images.txt", "image_class_labels.txt", "train_test_split.txt")


def cub_file_hash(path, algorithm="sha256"):
    if hasattr(hashlib, "file_digest"):
        with path.open("rb") as file:
            return hashlib.file_digest(file, algorithm).hexdigest()
    h = hashlib.new(algorithm)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cub_ready(root):
    dataset = root / CUB_DATASET
    if not all((dataset / name).is_file() for name in CUB_METADATA):
        return False
    paths = [(dataset / "images" / line.split(maxsplit=1)[1])
             for line in (dataset / "images.txt").read_text(encoding="utf-8").splitlines()]
    return len(paths) == len(set(paths)) == sum(CUB_SIZES[:3]) and all(p.is_file() for p in paths)


def extract_cub(archive_path, root):
    if cub_file_hash(archive_path, "md5") != CUB_MD5:
        raise ValueError("CUB-200-2011 archive MD5 does not match Caltech's record.")
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or not path.parts or path.parts[0] != CUB_DATASET:
                continue
            metadata = len(path.parts) == 2 and path.name in CUB_METADATA
            image = len(path.parts) == 4 and path.parts[1] == "images" and path.suffix.lower() == ".jpg"
            if metadata or image:
                import inspect
                kw = {"filter": "data"} if "filter" in inspect.signature(archive.extract).parameters else {}
                archive.extract(member, root, **kw)
    if not cub_ready(root):
        raise ValueError("The extracted CUB dataset is missing official metadata or images.")


def cub_train_val_split(labels, seed):
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    if len(groups) != CUB_SIZES[3] or any(len(group) <= 6 for group in groups.values()):
        raise ValueError("Unexpected class counts in the official CUB training split.")

    # Index ordering follows the repository's CUB200Dataset loader.
    validation = set()
    for label, group in groups.items():
        ordered = sorted(group, key=lambda i: hashlib.sha256(f"{seed}:{label}:{i}".encode()).digest())
        validation.update(ordered[:6])
    train = [index for index in range(len(labels)) if index not in validation]
    if (len(train), len(validation)) != CUB_SIZES[:2]:
        raise ValueError("Unexpected CUB training or validation split length.")
    return train, sorted(validation)


def cub_input_hashes(root, train_indices, validation_indices):
    files = {name: cub_file_hash(root / CUB_DATASET / name) for name in CUB_METADATA}
    split = {"official": files["train_test_split.txt"], "train": train_indices, "val": validation_indices}
    split_sha256 = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    metadata_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return split_sha256, metadata_sha256

import os
from pathlib import Path

JOBS_TO_RUN = tuple(os.environ.get("SITH_TRAIN_JOBS", "cub-lora,cub-full-vo").split(","))
PROFILE = os.environ.get("SITH_TRAIN_PROFILE", "full")
SKIP_LOCAL_RESULTS = False  # Train unless a matching checkpoint exists on this runtime.
MICROBATCH, EVAL_BATCH = 4, 16
EFFECTIVE_BATCH = 64
IS_KAGGLE = Path("/kaggle/working").is_dir()
OUTPUT_ROOT = Path("/kaggle/working/sith-adaptation") if IS_KAGGLE else Path("/content/sith-adaptation")
# To keep checkpoints between sessions, mount Drive and set
# OUTPUT_ROOT = Path("/content/drive/MyDrive/SITH-Adaptation")

JOBS = {
    "flowers-full-vo": ("flowers-102", "full-vo"),
    "pets-lora": ("oxford-iiit-pet", "lora"),
    "pets-full-vo": ("oxford-iiit-pet", "full-vo"),
    "cub-lora": (CUB_DATASET, "lora"),
    "cub-full-vo": (CUB_DATASET, "full-vo"),
}
if not JOBS_TO_RUN or not set(JOBS_TO_RUN).issubset(JOBS) or len(set(JOBS_TO_RUN)) != len(JOBS_TO_RUN):
    raise ValueError("Choose a nonempty, unique list of jobs from JOBS.")
if PROFILE not in ("pilot", "full"):
    raise ValueError("PROFILE must be full or pilot.")
if MICROBATCH < 1 or EFFECTIVE_BATCH % MICROBATCH or EVAL_BATCH < 1:
    raise ValueError("MICROBATCH must divide EFFECTIVE_BATCH; EVAL_BATCH must be positive.")
SEED, WORKERS = 11, int(os.environ.get("SITH_TRAIN_WORKERS", "2"))
LR, LAYERS = 1e-4, (20, 21, 22, 23)
LORA_RANK, LORA_ALPHA = 8, 16
EPOCHS, FRACTION = (10, 1.0) if PROFILE == "full" else (1, .20)
ACCUMULATE = EFFECTIVE_BATCH // MICROBATCH
OUTPUT_ROOT = Path(os.environ.get("SITH_TRAIN_OUTPUT", str(OUTPUT_ROOT)))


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


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


import base64
import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import PurePosixPath

import torch
from huggingface_hub import hf_hub_download

WEIGHT_MODEL = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
WEIGHT_REVISION = "1627032197142fbe2a7cfec626f4ced3ae60d07a"
WEIGHT_SHA256 = "5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b"
ASSETS = {
    "flowers-102": (
        "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
        "52808999861908f626f3c1f4e79d11fa", "jpg", 8189,
    ),
    "oxford-iiit-pet": (
        "https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz",
        "5c4f3ee8e5d25df40f4fd59a7f44e54c", "images", 7349,
    ),
}
LOCAL_ASSETS = Path("/kaggle/working/sith-lora-assets") if Path("/kaggle/working").is_dir() else Path("/content/sith-lora-assets")
DATA = LOCAL_ASSETS / "data"


def prepare_source():
    if sys.version_info < (3, 10) or not torch.cuda.is_available():
        raise RuntimeError("Use Python 3.10 or later with a GPU runtime (Colab or Kaggle).")
    drive = Path("/content/drive/MyDrive")
    if OUTPUT_ROOT.is_relative_to(drive) and not drive.is_dir():
        raise FileNotFoundError("Mount Drive before choosing a checkpoint path under MyDrive.")

    bundle = BUNDLE_PATH.read_bytes()
    if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Source digest mismatch.")
    source = LOCAL_ASSETS / SOURCE_COMMIT / BUNDLE_SHA256[:12]
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Invalid bundle entry {name}")
        archive.extractall(source)
    sys.path.insert(0, str(source / "src"))
    return source


def prepare_dataset(dataset):
    if dataset == CUB_DATASET:
        if not cub_ready(DATA):
            DATA.mkdir(parents=True, exist_ok=True)
            kaggle_input = Path("/kaggle/input")
            if kaggle_input.is_dir():
                for cand in [kaggle_input, *kaggle_input.glob("*"), *kaggle_input.glob("*/*")]:
                    if not cand.is_dir():
                        continue
                    if (cand / CUB_DATASET).is_dir() and cub_ready(cand):
                        target = DATA / CUB_DATASET
                        if not target.exists():
                            target.symlink_to(cand / CUB_DATASET)
                        print(f"Using Kaggle extracted CUB at {cand / CUB_DATASET}", flush=True)
                        return
                    if cand.name != CUB_DATASET and all((cand / m).is_file() for m in CUB_METADATA) and (cand / "images").is_dir():
                        target = DATA / CUB_DATASET
                        if not target.exists():
                            target.symlink_to(cand)
                        if cub_ready(DATA):
                            print(f"Using Kaggle CUB directory at {cand}", flush=True)
                            return
                        target.unlink(missing_ok=True)
                for tgz in kaggle_input.rglob("*.tgz"):
                    if cub_file_hash(tgz, "md5") == CUB_MD5:
                        print(f"Extracting Kaggle CUB archive {tgz}", flush=True)
                        extract_cub(tgz, DATA)
                        return
            archive_file = LOCAL_ASSETS / f"{CUB_DATASET}.tgz"
            if not archive_file.is_file():
                pending = archive_file.with_suffix(".part")
                print("Downloading CUB-200-2011 from Caltech", flush=True)
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--retry", "2", "--output", str(pending), CUB_URL], check=True)
                if cub_file_hash(pending, "md5") != CUB_MD5:
                    raise ValueError("CUB-200-2011 archive MD5 does not match Caltech's record.")
                pending.replace(archive_file)
            extract_cub(archive_file, DATA)
        return

    dataset_dir = DATA / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "split_coop.csv"):
        (dataset_dir / name).write_bytes((SOURCE_DIR / dataset / name).read_bytes())

    url, md5, image_dir, image_count = ASSETS[dataset]
    with (dataset_dir / "split_coop.csv").open(newline="", encoding="utf-8") as file:
        filenames = {PurePosixPath(row["filename"]).name for row in csv.DictReader(file)}
    if len(filenames) != image_count:
        raise ValueError("Unexpected number of unique filenames in the embedded split.")
    if not all((dataset_dir / image_dir / name).is_file() for name in filenames):
        archive_file = LOCAL_ASSETS / (dataset + ".tar.gz")
        if not archive_file.is_file() or digest(archive_file, "md5") != md5:
            pending = archive_file.with_suffix(".part")
            print(f"Downloading images for {dataset}", flush=True)
            urllib.request.urlretrieve(url, pending)
            if digest(pending, "md5") != md5:
                raise ValueError("Oxford image archive checksum mismatch.")
            pending.replace(archive_file)
        with tarfile.open(archive_file, "r:gz") as archive:
            members = [m for m in archive.getmembers() if m.isfile()
                       and PurePosixPath(m.name).parent == PurePosixPath(image_dir)
                       and PurePosixPath(m.name).name in filenames]
            if {PurePosixPath(m.name).name for m in members} != filenames:
                raise ValueError("Image archive is missing files required by the split.")
            archive.extractall(dataset_dir, members=members, filter="data")


def prepare_checkpoint():
    weights = Path(hf_hub_download(WEIGHT_MODEL, "open_clip_pytorch_model.bin", revision=WEIGHT_REVISION))
    if digest(weights) != WEIGHT_SHA256:
        raise ValueError("OpenCLIP checkpoint SHA-256 mismatch.")
    return weights


SOURCE_DIR = prepare_source()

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


import math
import random
import time
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import sith
from sith.datasets import CUB200Dataset, Flowers102Dataset, OxfordIIITPetDataset
from sith.modeling import MultiheadAttention, replace_attn, replace_linear_with_lora
from sith.prompts.openai import BIRDSNAP_TEMPLATES, FLOWERS102_TEMPLATES, OXFORD_IIIT_PET_TEMPLATES

if not Path(sith.__file__).is_relative_to(SOURCE_DIR / "src"):
    raise RuntimeError("Restart your kernel before running the notebook with its bundled SITH source.")

DATASETS = {
    "flowers-102": (Flowers102Dataset, FLOWERS102_TEMPLATES, (4093, 1633, 2463, 102)),
    "oxford-iiit-pet": (OxfordIIITPetDataset, OXFORD_IIIT_PET_TEMPLATES, (2944, 736, 3669, 37)),
    CUB_DATASET: (CUB200Dataset, BIRDSNAP_TEMPLATES, CUB_SIZES),
}


def build_model(dataset, method, checkpoint_path):
    seed_everything(SEED)
    torch.set_float32_matmul_precision("highest")
    clip, train_transform, eval_transform = sith.create_model_and_transforms(
        "ViT-L-14", str(checkpoint_path), device="cuda",
    )
    dataset_type, templates, sizes = DATASETS[dataset]
    train_set = dataset_type(DATA, "train", transform=train_transform)
    test = dataset_type(DATA, "test", transform=eval_transform)
    if dataset == CUB_DATASET:
        val_set = dataset_type(DATA, "train", transform=eval_transform)
        train_indices, val_indices = cub_train_val_split(train_set.labels, SEED)
    else:
        val_set = dataset_type(DATA, "val", transform=eval_transform)
        train_indices, val_indices = list(range(len(train_set))), list(range(len(val_set)))
    if (len(train_indices), len(val_indices), len(test), len(train_set.classes)) != sizes:
        raise ValueError(f"Unexpected split sizes for {dataset}")
    if train_set.classes != val_set.classes or train_set.classes != test.classes:
        raise ValueError("Label mapping differs across dataset splits.")
    selected = stratified_subset([train_set.labels[i] for i in train_indices], FRACTION, SEED)
    train = Subset(train_set, [train_indices[i] for i in selected])
    validation = Subset(val_set, val_indices)
    head = sith.create_classification_head(
        clip.eval(), train_set.classes, templates=templates, quiet=True, device="cuda",
    ).eval().requires_grad_(False)
    encoder = clip.image_encoder
    del clip

    preview = torch.stack([validation[i][0] for i in range(2)]).cuda()
    with torch.no_grad():
        reference = head(encoder(preview))
    replace_attn(encoder, MultiheadAttention, layer_indices=list(LAYERS))
    base = {}
    for layer in LAYERS:
        attn = encoder.transformer.resblocks[layer].attn
        base[layer] = (attn.v_lin.weight.detach().clone(), attn.o_lin.weight.detach().clone())

    if method == "lora":
        replace_linear_with_lora(encoder, LORA_RANK, LORA_ALPHA, ["v", "o"], layer_indices=list(LAYERS))
        names = {f"transformer.resblocks.{i}.attn.{m}_lin.lora_{suffix}"
                 for i in LAYERS for m in ("v", "o") for suffix in ("a", "b")}
    else:
        names = {f"transformer.resblocks.{i}.attn.{m}_lin.weight" for i in LAYERS for m in ("v", "o")}

    encoder.eval().requires_grad_(False)
    params = dict(encoder.named_parameters())
    trainable = {name: params[name].requires_grad_(True) for name in sorted(names)}
    with torch.no_grad():
        torch.testing.assert_close(head(encoder(preview)), reference, atol=0.005, rtol=0.001)
    return encoder, head, trainable, base, train, validation, test, eval_transform

def atomic_write(path, write):
    pending = path.with_suffix(path.suffix + ".tmp")
    write(pending)
    pending.replace(path)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8"))


DTYPE = torch.float16  # Match the completed Flowers 102 LoRA run on T4.
# The manual notebook used the same initialization, training loop, and output schema.
COMPATIBLE_TRAINING = {
    TRAINING_SHA256,
    "a74e485b7724a89e593b78b49809261fcf364756ec49c766f680645dea0dbbca",
    "58a38f0ea46a5df3eefb848f80352076db948d44bf3eeeefb4438f09b2f4a187",
}


def protocol(job):
    dataset, method = JOBS[job]
    data_dir = SOURCE_DIR / dataset
    if dataset == CUB_DATASET:
        train = CUB200Dataset(DATA, "train")
        train_indices, val_indices = cub_train_val_split(train.labels, SEED)
        split_hash, metadata_hash = cub_input_hashes(DATA, train_indices, val_indices)
    else:
        split_hash = digest(data_dir / "split_coop.csv")
        metadata_hash = digest(data_dir / "metadata.csv")
    return {
        "job": job, "dataset": dataset, "method": method, "profile": PROFILE,
        "source_commit": SOURCE_COMMIT, "source_identity": SOURCE_IDENTITY, "source_bundle_sha256": BUNDLE_SHA256,
        "backbone": "ViT-L-14", "weight_sha256": WEIGHT_SHA256,
        "split_sha256": split_hash, "metadata_sha256": metadata_hash,
        "layers": list(LAYERS), "fold_ln": False, "rank": LORA_RANK if method == "lora" else None,
        "alpha": LORA_ALPHA if method == "lora" else None, "seed": SEED, "epochs": EPOCHS,
        "optimizer": "AdamW", "weight_decay": 0.0, "lr": LR, "microbatch": MICROBATCH,
        "effective_batch": EFFECTIVE_BATCH, "eval_batch": EVAL_BATCH, "amp": str(DTYPE),
        "train_fraction": FRACTION, "workers": WORKERS,
    }


def train_job(run, settings, encoder, head, trainable, train, validation, eval_transform):
    run.mkdir(parents=True, exist_ok=True)
    manifest = {
        **settings, "training_sha256": TRAINING_SHA256, "train_indices": list(train.indices),
        "trainable": {name: list(param.shape) for name, param in trainable.items()},
        "eval_transform": repr(eval_transform), "torch": str(torch.__version__),
        "torchvision": version("torchvision"), "open_clip": version("open-clip-torch"),
        "gpu": torch.cuda.get_device_name(),
    }
    manifest_file = run / "manifest.json"
    if manifest_file.is_file():
        saved = json.loads(manifest_file.read_bytes())
        if saved.get("training_sha256") not in COMPATIBLE_TRAINING or {
            **saved, "training_sha256": TRAINING_SHA256,
        } != manifest:
            raise ValueError(f"Run settings changed for {run}. Use the previous settings or a different OUTPUT_ROOT.")
    else:
        write_json(manifest_file, manifest)

    optimizer = torch.optim.AdamW(trainable.values(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    resume = run / "adaptation-resume.pt"
    if resume.is_file():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if set(state["parameters"]) != set(trainable):
            raise ValueError("Resume checkpoint parameter keys differ from the current job.")
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(state["parameters"][name])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        del state
    else:
        history = [{"epoch": 0, "validation": evaluate(encoder, head, validation, DTYPE)}]

    for epoch in range(history[-1]["epoch"] + 1, EPOCHS + 1):
        seed_everything(SEED + epoch)
        print(f"{settings['job']}, epoch {epoch}/{EPOCHS}", flush=True)
        train_metrics = train_epoch(encoder, head, loader(train, shuffle=True, seed=SEED + epoch),
                                    optimizer, scaler, DTYPE)
        val_metrics = evaluate(encoder, head, validation, DTYPE)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        state = {"parameters": {name: p.detach().cpu() for name, p in trainable.items()},
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history}
        atomic_write(resume, lambda path: torch.save(state, path))
        del state
        write_json(run / "metrics.json", {"history": history})
        print(f"Validation accuracy {val_metrics['accuracy_pct']:.2f}%", flush=True)
    return history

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
def adaptation_geometry(encoder, base, method):
    torch.set_float32_matmul_precision("highest")
    rows, deltas = [], {}
    for layer, (base_v, base_o) in base.items():
        attn = encoder.transformer.resblocks[layer].attn
        pre_a, pre_b = vo_factors(attn, base_v, base_o)
        if method == "lora":
            v, o = attn.v_lin, attn.o_lin
            delta_v = v.scaling * (v.lora_b @ v.lora_a)
            delta_o = o.scaling * (o.lora_b @ o.lora_a)
        else:
            delta_v, delta_o = attn.v_lin.weight - base_v, attn.o_lin.weight - base_o
        da, db = vo_factors(attn, delta_v, delta_o)
        post_a, post_b = pre_a + da, pre_b + db
        pre_s, pre_right = compact_svd(pre_a, pre_b)
        post_s, post_right = compact_svd(post_a, post_b)
        similarity = spectral_cosine(pre_s, pre_right, post_s, post_right)
        # VO_post - VO_pre = dV O_post + V_pre dO.
        ds, right = compact_svd(torch.cat((da, pre_a), -1), torch.cat((post_b, db), -2))
        valid = (ds[:, :1] > 0) & (ds >= ds[:, :1] * 1e-4)
        ranks = valid.sum(-1).tolist()
        ratios = (ds.norm(dim=-1) / pre_s.norm(dim=-1)).tolist()
        deltas[layer] = {"right_vectors": right[:, :8].cpu(), "singular_values": ds[:, :8].cpu(),
                         "valid": valid[:, :8].cpu()}
        for h, (score, rank, ratio) in enumerate(zip(similarity, ranks, ratios, strict=True)):
            rows.append({"layer": layer, "head": h, "spectral_cosine": float(score),
                         "delta_effective_rank": rank, "relative_delta_vo_frobenius": ratio})
    if len(rows) != 64 or not all(math.isfinite(r["spectral_cosine"]) for r in rows):
        raise ValueError("Expected 64 finite geometric scores.")
    if not all(any(r["delta_effective_rank"] > 0 for r in rows if r["layer"] == i) for i in base):
        raise ValueError("At least one requested layer did not change.")
    return rows, deltas


RESULT_FILES = ("manifest.json", "metrics.json", "figure7-spectral.csv",
                "figure8-delta-vo.pt", "adaptation-weights.pt")


def export_result(bundle_path, settings, encoder, head, trainable, base, test, history):
    if history[-1]["epoch"] != EPOCHS:
        raise ValueError("Complete training before exporting the result.")
    run = bundle_path.parent
    encoder.eval()
    rows, deltas = adaptation_geometry(encoder, base, settings["method"])
    with (run / "figure7-spectral.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(run / "figure8-delta-vo.pt", lambda path: torch.save(
        {"layout": "layer -> head, vector, residual_dim", "fold_ln": False, "layers": deltas}, path,
    ))
    atomic_write(run / "adaptation-weights.pt", lambda path: torch.save(
        {"parameters": {name: p.detach().cpu() for name, p in trainable.items()},
         "job": settings["job"], "epoch": EPOCHS, "source_commit": SOURCE_COMMIT}, path,
    ))
    metrics = {"history": history, "mean_spectral_cosine": float(np.mean([r["spectral_cosine"] for r in rows]))}
    if PROFILE == "full":
        metrics["test"] = evaluate(encoder, head, test, DTYPE)
        print(f"Test {metrics['test']['correct']}/{metrics['test']['n']}", flush=True)
    write_json(run / "metrics.json", metrics)

    def pack_result(path):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in RESULT_FILES:
                archive.write(run / name, name)

    atomic_write(bundle_path, pack_result)

import gc
import traceback


def complete_result(manifest, metrics, settings):
    if manifest.get("training_sha256") not in COMPATIBLE_TRAINING or any(
        manifest.get(key) != value for key, value in settings.items()
    ):
        return False
    if metrics.get("last_epoch") != EPOCHS:
        return False
    if PROFILE == "pilot":
        return True
    test = metrics.get("test", {})
    n = DATASETS[settings["dataset"]][2][2]
    return test.get("n") == n and 0 <= test.get("correct", -1) <= n


def existing_result(bundle_path, settings):
    if not bundle_path.is_file():
        return False
    with zipfile.ZipFile(bundle_path) as archive:
        if set(archive.namelist()) != set(RESULT_FILES) or archive.testzip() is not None:
            raise ValueError(f"Incomplete or damaged ZIP at {bundle_path}.")
        manifest = json.loads(archive.read("manifest.json"))
        metrics = json.loads(archive.read("metrics.json"))
        metrics["last_epoch"] = metrics["history"][-1]["epoch"]
    if not complete_result(manifest, metrics, settings):
        raise ValueError(f"Existing ZIP at {bundle_path} has a different configuration.")
    return True


def run_job(bundle_path, settings, checkpoint_path):
    dataset, method = settings["dataset"], settings["method"]
    if dataset != CUB_DATASET:
        prepare_dataset(dataset)
    encoder, head, trainable, base, train, val, test, transform = build_model(dataset, method, checkpoint_path)
    print(f"{settings['job']}: {len(train)} train, {len(val)} val, {len(test)} test, "
          f"{sum(p.numel() for p in trainable.values()):,} trainable parameters", flush=True)
    history = train_job(bundle_path.parent, settings, encoder, head, trainable, train, val, transform)
    export_result(bundle_path, settings, encoder, head, trainable, base, test, history)


def run_queue():
    checkpoint_path = None
    results, failures = {}, []
    for job in JOBS_TO_RUN:
        print(f"=== {job} ===", flush=True)
        try:
            if JOBS[job][0] == CUB_DATASET:
                prepare_dataset(CUB_DATASET)
            settings = protocol(job)
            name = f"{job}-{PROFILE}-seed{SEED}"
            bundle_path = OUTPUT_ROOT / name / f"SITH-{name}-results.zip"
            saved = LOCAL_RESULTS.get(job)
            if SKIP_LOCAL_RESULTS and saved and complete_result(saved["manifest"], saved["metrics"], settings):
                results[job] = f"Da luu tren may local: {saved['file']}"
            elif existing_result(bundle_path, settings):
                results[job] = f"Da hoan tat, tai ZIP: {bundle_path}"
            else:
                if checkpoint_path is None:
                    checkpoint_path = prepare_checkpoint()
                run_job(bundle_path, settings, checkpoint_path)
                results[job] = f"Tai ZIP: {bundle_path}"
            print(results[job], flush=True)
        except Exception:
            failures.append(job)
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== Tong ket ===", flush=True)
    for job, result in results.items():
        print(f"{job}: {result}", flush=True)
    if failures:
        raise RuntimeError(f"Jobs chua hoan tat: {', '.join(failures)}. Xem loi phia tren va chay lai Run All.")


run_queue()
