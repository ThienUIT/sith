"""Verify the Colab Flowers LoRA export and explain its task directions offline."""

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
import zipfile
from pathlib import Path
from statistics import mean

from offline_run import REPO, RUN, configure_offline
from paths import DATA_ROOT

configure_offline()

import numpy as np
import sith
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sith.datasets import Flowers102Dataset
from sith.modeling import MultiheadAttention, replace_attn, replace_linear_with_lora
from sith.prompts.openai import FLOWERS102_TEMPLATES
from torch.utils.data import DataLoader

from fidelity_grid import get_codes


HYBRID = RUN / "hybrid"
EXPORT = HYBRID / "SITH-LoRA-Flowers-results"
OUTPUT = HYBRID / "runs"
LAYERS = (20, 21, 22, 23)
DOMAIN_PROMPTS = (
    "a flower or bloom",
    "a flowering plant",
    "leaves and other parts of a plant",
    "wild plants in a natural habitat",
    "the natural world",
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def verified_analysis(manifest, weights):
    assert sha256(weights) == manifest["weight_sha256"]
    assert tuple(manifest["layers"]) == LAYERS
    assert [manifest[key] for key in ("profile", "epochs", "rank", "alpha", "effective_batch", "lr")] == [
        "full", 10, 8, 16, 64, 0.0001,
    ]
    assert manifest["train_indices"] == list(range(4093))

    if bundle := os.environ.get("SITH_ADAPTATION_BUNDLE"):
        from bundle import geometry, verified_runner

        script = verified_runner("flowers-lora", Path(bundle), manifest)
        split = DATA_ROOT / "flowers-102"
        assert sha256(split / "split_coop.csv") == manifest["split_sha256"]
        assert sha256(split / "metadata.csv") == manifest["metadata_sha256"]
        return geometry(script, {"vo_factors", "compact_svd", "spectral_cosine", "analyze"},
                        torch=torch, np=np, math=math, LAYERS=LAYERS)

    historical = REPO / "reports/ars-local-20261129/hybrid"
    script = historical / "colab_lora_flowers.py"
    assert sha256(script) == manifest["training_sha256"]
    notebook = read_json(historical / "SITH-LoRA-Flowers-Colab.ipynb")
    bundle_source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "bundle")
    assignments = {
        statement.targets[0].id: ast.literal_eval(statement.value)
        for statement in ast.parse(bundle_source).body
    }
    bundle = base64.b64decode(assignments["SOURCE_BUNDLE"])
    assert hashlib.sha256(bundle).hexdigest() == manifest["source_bundle_sha256"]
    assert assignments["TRAINING_SHA256"] == manifest["training_sha256"]
    assert assignments["SOURCE_COMMIT"] == manifest["source_commit"]
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for entry in archive.namelist():
            local = (DATA_ROOT if entry.startswith("flowers-102/") else REPO) / entry
            assert archive.read(entry) == local.read_bytes(), entry
        for name, key in (("split_coop.csv", "split_sha256"), ("metadata.csv", "metadata_sha256")):
            assert hashlib.sha256(archive.read(f"flowers-102/{name}")).hexdigest() == manifest[key]

    # Load only the analysis functions from the verified local training source.
    names = {"vo_factors", "compact_svd", "spectral_cosine", "analyze"}
    functions = [node for node in ast.parse(script.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {function.name for function in functions} == names
    namespace = {"torch": torch, "np": np, "math": math, "LAYERS": LAYERS}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(script), "exec"), namespace)
    return namespace


def compare_geometry(encoder, analysis):
    rows, delta = analysis["analyze"](encoder)
    source = torch.load(EXPORT / "figure8-delta-vo.pt", weights_only=True, map_location="cpu")
    assert source["fold_ln"] is False and set(source["layers"]) == set(LAYERS)
    with (EXPORT / "figure7-spectral.csv").open(encoding="utf-8", newline="") as file:
        original_rows = list(csv.DictReader(file))

    assert len(rows) == len(original_rows) == 64
    for local, colab in zip(rows, original_rows, strict=True):
        for key in ("layer", "head", "delta_effective_rank"):
            assert local[key] == int(colab[key])
    spectral_error = max(abs(local["spectral_cosine"] - float(colab["spectral_cosine"]))
                         for local, colab in zip(rows, original_rows, strict=True))
    ratio_error = max(abs(local["relative_delta_vo_frobenius"] - float(colab["relative_delta_vo_frobenius"]))
                      for local, colab in zip(rows, original_rows, strict=True))
    assert spectral_error < 0.002 and ratio_error < 1e-5
    min_cosine = 1.0
    max_s_error = 0.0
    pre_vectors = {}
    for layer in LAYERS:
        local, colab = delta[layer], source["layers"][layer]
        assert local["right_vectors"].shape == colab["right_vectors"].shape == (16, 8, 1024)
        assert torch.equal(local["valid"], colab["valid"]) and colab["valid"].all()
        torch.testing.assert_close(local["singular_values"], colab["singular_values"], atol=1e-5, rtol=1e-4)
        cosine = F.cosine_similarity(local["right_vectors"], colab["right_vectors"], dim=-1)
        assert cosine.abs().min().item() > 0.999
        min_cosine = min(min_cosine, cosine.abs().min().item())
        max_s_error = max(max_s_error, (local["singular_values"] - colab["singular_values"]).abs().max().item())

        attn = encoder.transformer.resblocks[layer].attn
        pre_factors = analysis["vo_factors"](attn, attn.v_lin.linear.weight, attn.o_lin.linear.weight)
        _, right = analysis["compact_svd"](*pre_factors)
        pre_vectors[layer] = right[:, :8].cpu()

    geometry = {
        "rows": rows,
        "mean": mean(row["spectral_cosine"] for row in rows),
        "max_spectral_cosine_error": spectral_error,
        "max_relative_delta_vo_frobenius_error": ratio_error,
        "max_delta_singular_value_error": max_s_error,
        "min_abs_delta_vector_cosine": min_cosine,
    }
    return geometry, source["layers"], pre_vectors


def evaluate(encoder, classifier, test):
    predictions, labels = [], []
    for batch, targets in DataLoader(test, batch_size=16, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            adapted = classifier(encoder(batch.cuda(non_blocking=True)))
        predictions.extend(adapted.argmax(-1).cpu().tolist())
        labels.extend(targets.tolist())
    assert labels == list(test.labels)
    correct = sum(pred == label for pred, label in zip(predictions, labels, strict=True))
    return {"correct": correct, "n": len(labels), "accuracy_pct": 100 * correct / len(labels)}


def explain(layer, vectors, project, image_mean, dictionary, domain_cosines, names):
    x = F.normalize(F.normalize(project(vectors.flatten(0, 1).cuda()), dim=-1) - image_mean, dim=-1)
    rows = []
    for batch in x.split(32):
        scores, indices = get_codes(batch, dictionary, "comp-0.3", [5])[5]
        assert torch.isfinite(scores).all() and scores.any(dim=1).all()
        for coefs, entries, cosines in zip(scores.cpu(), indices.cpu(), domain_cosines[indices].cpu(), strict=True):
            selected = coefs > 0
            related = cosines[selected]
            position = len(rows)
            rows.append({
                "layer": layer, "head": position // 8, "rank": position % 8 + 1,
                "concepts": [names[index] for index in entries[selected].tolist()],
                "coefficients": coefs[selected].tolist(),
                "domain_max_cosine": related.max().item(),
            })
    return rows


def blind_sample(explanations, seed=11):
    rng = random.Random(seed)
    choices = [(layer, index) for layer in LAYERS for index in rng.sample(range(128), 4)]
    pair = {(layer, index // 8, index % 8 + 1) for layer, index in choices}
    records = [row for row in explanations if (row["layer"], row["head"], row["rank"]) in pair]
    rng.shuffle(records)
    blind, key = [], []
    for index, row in enumerate(records, 1):
        blind.append({"id": index, "concepts": row["concepts"]})
        key.append({"id": index, **{name: row[name] for name in ("arm", "layer", "head", "rank")}})
    return blind, key


@torch.inference_mode()
def main():
    global EXPORT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=EXPORT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    EXPORT = args.folder
    prefix = "flowers-lora-full-seed11"
    verified_path = args.output_dir / f"{prefix}-verified.json"
    blind_path = args.output_dir / f"{prefix}-blind.json"
    for path in (verified_path, blind_path):
        if path.exists():
            raise FileExistsError(path)

    manifest = read_json(EXPORT / "manifest.json")
    metrics = read_json(EXPORT / "metrics.json")
    checkpoint = torch.load(EXPORT / "lora-resume.pt", weights_only=True, map_location="cpu")
    assert list(range(11)) == [row["epoch"] for row in metrics["history"]]
    assert checkpoint["history"] == metrics["history"]
    for record in metrics["history"]:
        val = record["validation"]
        assert val["n"] == 1633 and abs(val["accuracy_pct"] - 100 * val["correct"] / val["n"]) < 1e-10
        if "train" in record:
            train = record["train"]
            assert (train["n"], train["optimizer_updates"], train["overflow_skips"]) == (4093, 64, 0)

    weights = Path(hf_hub_download(
        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "open_clip_pytorch_model.bin",
        revision="1627032197142fbe2a7cfec626f4ced3ae60d07a",
        local_files_only=True,
    ))
    analysis = verified_analysis(manifest, weights)
    torch.set_float32_matmul_precision("highest")
    clip, _, transform = sith.create_model_and_transforms("ViT-L-14", str(weights), device="cuda")
    clip.eval()
    test = Flowers102Dataset(DATA_ROOT, "test", transform=transform, download=False)
    assert len(test) == metrics["test"]["n"] == 2463 and len(test.classes) == 102
    assert repr(transform) == manifest["eval_transform"]
    classifier = sith.create_classification_head(
        clip, test.classes, templates=FLOWERS102_TEMPLATES, device="cuda", quiet=True,
    ).eval()
    domain = F.normalize(
        F.normalize(clip.encode_text(sith.get_tokenizer(clip.model_name)(list(DOMAIN_PROMPTS)).cuda()), dim=-1)
        .mean(dim=0), dim=0,
    )
    encoder = clip.image_encoder
    del clip
    replace_attn(encoder, MultiheadAttention, layer_indices=list(LAYERS))
    replace_linear_with_lora(encoder, manifest["rank"], manifest["alpha"], ["v", "o"], layer_indices=list(LAYERS))
    adapters = {name: p for name, p in encoder.named_parameters() if name.endswith((".lora_a", ".lora_b"))}
    assert set(adapters) == set(checkpoint["adapters"]) and len(adapters) == 16
    for name, param in adapters.items():
        assert checkpoint["adapters"][name].shape == param.shape
        param.copy_(checkpoint["adapters"][name])
    encoder.eval()

    geometry, deltas, pre_vectors = compare_geometry(encoder, analysis)
    assert abs(mean(float(row["spectral_cosine"]) for row in csv.DictReader(
        (EXPORT / "figure7-spectral.csv").read_text(encoding="utf-8").splitlines()
    )) - metrics["mean_spectral_cosine"]) < 1e-12
    print("Verified geometry across 64 heads.", flush=True)
    local_test = evaluate(encoder, classifier, test)
    print(f"Local checkpoint test: {local_test}; Colab: {metrics['test']}", flush=True)

    model_data = DATA_ROOT / "models/ViT-L-14/laion2b_s32b_b82k"
    project = torch.nn.Sequential(encoder.ln_post, encoder.proj).eval()
    image_mean = torch.load(model_data / "image_mean.pt", weights_only=True, map_location="cuda")
    del encoder, adapters, classifier
    torch.cuda.empty_cache()
    names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    raw = torch.load(model_data / "dictionaries/conceptnet.pt", weights_only=True, map_location="cpu", mmap=True)
    assert len(names) == len(raw)
    dictionary = F.normalize(raw, dim=-1).cuda()
    del raw
    domain_cosines = dictionary @ domain
    dictionary.sub_(dictionary.mean(dim=0))
    dictionary = F.normalize(dictionary, dim=-1)

    explanations = []
    for layer in LAYERS:
        for arm, vectors in (("delta_vo", deltas[layer]["right_vectors"]), ("pre_vo", pre_vectors[layer])):
            rows = explain(layer, vectors, project, image_mean, dictionary, domain_cosines, names)
            for row in rows:
                row["arm"] = arm
            explanations.extend(rows)
            print(f"COMP done: layer {layer}, {arm}, {len(rows)} vectors", flush=True)

    assert len(explanations) == 1024
    blind, key = blind_sample(explanations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(verified_path, {
        "manifest": {**manifest, "job": "flowers-lora"},
        "export_sha256": {file.name: sha256(file) for file in sorted(EXPORT.iterdir()) if file.is_file()},
        "colab_metrics": metrics, "local_test": local_test, "geometry": geometry,
        "domain_prompts": DOMAIN_PROMPTS, "explanations": explanations, "blind_key": key,
    })
    write_json(blind_path, blind)


if __name__ == "__main__":
    main()
