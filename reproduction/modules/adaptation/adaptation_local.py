"""Verify model adaptation ZIP exports and measure their task directions offline."""

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import zipfile
from pathlib import Path
from statistics import mean
from paths import source_commit

from lora_flowers_local import (
    DOMAIN_PROMPTS, HYBRID, LAYERS, OUTPUT, REPO, blind_sample, explain, read_json, sha256, write_json,
)

import numpy as np
import sith
import torch
from paths import DATA_ROOT
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from cub_data import CUB_DATASET, CUB_SIZES, cub_input_hashes, cub_train_val_split
from sith.datasets import CUB200Dataset, Flowers102Dataset, OxfordIIITPetDataset
from sith.modeling import MultiheadAttention, replace_attn, replace_linear_with_lora
from sith.prompts.openai import BIRDSNAP_TEMPLATES, FLOWERS102_TEMPLATES, OXFORD_IIIT_PET_TEMPLATES
from torch.utils.data import DataLoader


PET_PROMPTS = (
    "a pet dog or cat", "a breed of dog or cat", "companion animals", "pets and pet care", "the animal world",
)
BIRD_PROMPTS = (
    "a bird species", "feathers and wings", "a bird's habitat", "bird behavior", "the animal world",
)
DATASETS = {
    "flowers-102": (Flowers102Dataset, FLOWERS102_TEMPLATES, DOMAIN_PROMPTS, (4093, 1633, 2463, 102)),
    "oxford-iiit-pet": (OxfordIIITPetDataset, OXFORD_IIIT_PET_TEMPLATES, PET_PROMPTS, (2944, 736, 3669, 37)),
    CUB_DATASET: (CUB200Dataset, BIRDSNAP_TEMPLATES, BIRD_PROMPTS, CUB_SIZES),
}
JOBS = {
    "flowers-full-vo": ("flowers-102", "full-vo"),
    "pets-lora": ("oxford-iiit-pet", "lora"),
    "pets-full-vo": ("oxford-iiit-pet", "full-vo"),
    "cub-lora": (CUB_DATASET, "lora"),
    "cub-full-vo": (CUB_DATASET, "full-vo"),
}
RESULT_FILES = (
    "manifest.json", "metrics.json", "figure7-spectral.csv", "figure8-delta-vo.pt", "adaptation-weights.pt",
)


def verified_geometry_code(manifest):
    if bundle := os.environ.get("SITH_ADAPTATION_BUNDLE"):
        from bundle import geometry, verified_runner

        script = verified_runner(manifest["job"], Path(bundle), manifest)
        return geometry(script, {"vo_factors", "compact_svd", "spectral_cosine", "adaptation_geometry"},
                        torch=torch, np=np, math=math, LAYERS=LAYERS)
    for name in ("SITH-Adaptation-Colab.ipynb", "SITH-Adaptation-Colab-Manual.ipynb",
                 "SITH-Adaptation-Colab-Flowers-Pets.ipynb"):
        legacy = REPO / "reports/ars-local-20261129/hybrid" / name
        if not legacy.is_file():
            continue
        notebook = {cell["id"]: "".join(cell["source"]) for cell in read_json(legacy)["cells"]}
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(notebook["bundle"]).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        if manifest["training_sha256"] == constants["TRAINING_SHA256"]:
            break
    else:
        raise ValueError("Training hash does not match a local copy of the notebook.")

    bundle = base64.b64decode(constants["SOURCE_BUNDLE"], validate=True)
    assert hashlib.sha256(bundle).hexdigest() == manifest["source_bundle_sha256"] == constants["BUNDLE_SHA256"]
    assert constants["SOURCE_COMMIT"] == manifest["source_commit"]
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for entry in archive.namelist():
            base = DATA_ROOT if entry.split("/")[0] in DATASETS else REPO
            assert archive.read(entry) == (base / entry).read_bytes(), entry

    names = {"vo_factors", "compact_svd", "spectral_cosine", "adaptation_geometry"}
    selected = [node for node in ast.parse(notebook["analysis"]).body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    state = {"torch": torch, "np": np, "math": math}
    exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), state)
    return state


def verify_export(folder):
    manifest = read_json(folder / "manifest.json")
    metrics = read_json(folder / "metrics.json")
    dataset, method = JOBS[manifest["job"]]
    n_train, n_val, n_test, _ = DATASETS[dataset][3]
    assert (manifest["dataset"], manifest["method"]) == (dataset, method)
    assert (manifest["profile"], manifest["epochs"], manifest["effective_batch"],
            manifest["seed"], manifest["lr"]) == ("full", 10, 64, 11, 1e-4)
    assert manifest["layers"] == list(LAYERS) and manifest["fold_ln"] is False
    assert (manifest["rank"], manifest["alpha"]) == ((8, 16) if method == "lora" else (None, None))
    assert manifest["amp"] == "torch.float16" and manifest["eval_batch"] > 0
    assert manifest["source_commit"] == source_commit()
    data = DATA_ROOT
    if dataset == CUB_DATASET:
        train_indices, val_indices = cub_train_val_split(CUB200Dataset(data, "train").labels, manifest["seed"])
        split_hash, metadata_hash = cub_input_hashes(data, train_indices, val_indices)
    else:
        train_indices = list(range(n_train))
        split_hash = sha256(data / dataset / "split_coop.csv")
        metadata_hash = sha256(data / dataset / "metadata.csv")
    assert manifest["train_indices"] == train_indices
    assert manifest["split_sha256"] == split_hash
    assert manifest["metadata_sha256"] == metadata_hash
    assert [row["epoch"] for row in metrics["history"]] == list(range(11))
    for row in metrics["history"]:
        assert row["validation"]["n"] == n_val
        if row["epoch"]:
            train = row["train"]
            assert train["n"] == n_train and train["optimizer_updates"] > 0
            assert train["optimizer_updates"] + train["overflow_skips"] == math.ceil(n_train / 64)
    assert metrics["test"]["n"] == n_test

    digests = {name: sha256(folder / name) for name in RESULT_FILES}
    archive_path = folder.with_suffix(".zip")
    if archive_path.is_file():
        with zipfile.ZipFile(archive_path) as archive:
            assert set(archive.namelist()) == set(RESULT_FILES)
            for name, digest in digests.items():
                with archive.open(name) as file:
                    assert hashlib.file_digest(file, "sha256").hexdigest() == digest
    return manifest, metrics, digests


def evaluate_predictions(encoder, classifier, test, batch_size):
    predictions = []
    for images, _ in DataLoader(test, batch_size=batch_size, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = classifier(encoder(images.cuda(non_blocking=True)))
        predictions.append(logits.argmax(dim=1).cpu())
    return torch.cat(predictions)


def compare_geometry(folder, encoder, base, method, analysis, metrics):
    rows, actual = analysis["adaptation_geometry"](encoder, base, method)
    with (folder / "figure7-spectral.csv").open(encoding="utf-8", newline="") as file:
        expected = list(csv.DictReader(file))
    assert len(rows) == len(expected) == 64
    for local, colab in zip(rows, expected, strict=True):
        assert all(local[k] == int(colab[k]) for k in ("layer", "head", "delta_effective_rank"))
    assert abs(mean(float(row["spectral_cosine"]) for row in expected) - metrics["mean_spectral_cosine"]) < 1e-12
    errors = {
        key: max(abs(a[key] - float(b[key])) for a, b in zip(rows, expected, strict=True))
        for key in ("spectral_cosine", "relative_delta_vo_frobenius")
    }
    assert errors["spectral_cosine"] < 0.002 and errors["relative_delta_vo_frobenius"] < 1e-5, errors
    export = torch.load(folder / "figure8-delta-vo.pt", weights_only=True, map_location="cpu")
    assert export["fold_ln"] is False and set(export["layers"]) == set(LAYERS)
    deltas = export["layers"]
    pre_vectors, cosines, sv_errors = {}, [], []
    for layer in LAYERS:
        local, colab = actual[layer], deltas[layer]
        assert local["right_vectors"].shape == colab["right_vectors"].shape == (16, 8, 1024)
        assert torch.equal(local["valid"], colab["valid"]) and colab["valid"].all()
        torch.testing.assert_close(local["singular_values"], colab["singular_values"], atol=1e-5, rtol=1e-4)
        cosines.append(F.cosine_similarity(local["right_vectors"], colab["right_vectors"], dim=-1).abs().min().item())
        sv_errors.append((local["singular_values"] - colab["singular_values"]).abs().max().item())
        factors = analysis["vo_factors"](encoder.transformer.resblocks[layer].attn, *base[layer])
        _, pre_right = analysis["compact_svd"](*factors)
        pre_vectors[layer] = pre_right[:, :8].cpu()
    assert min(cosines) > 0.999, cosines
    return {
        "rows": rows, "mean": mean(row["spectral_cosine"] for row in rows),
        "max_spectral_cosine_error": errors["spectral_cosine"],
        "max_relative_delta_vo_frobenius_error": errors["relative_delta_vo_frobenius"],
        "max_delta_singular_value_error": max(sv_errors), "min_abs_delta_vector_cosine": min(cosines),
    }, deltas, pre_vectors


def compare_predictions(baseline, adapted, labels):
    before, after = baseline == labels, adapted == labels
    return {
        "n": len(labels), "baseline_correct": int(before.sum()), "adapted_correct": int(after.sum()),
        "gained": int((~before & after).sum()), "lost": int((before & ~after).sum()),
        "labels": labels.tolist(), "baseline_predictions": baseline.tolist(), "adapted_predictions": adapted.tolist(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    folder = args.folder
    manifest, metrics, digests = verify_export(folder)
    job, dataset, method = (manifest[k] for k in ("job", "dataset", "method"))
    stem = f"{job}-full-seed{manifest['seed']}"
    verified = args.output_dir / f"{stem}-verified.json"
    blind_path = args.output_dir / f"{stem}-blind.json"
    for path in (verified, blind_path):
        if path.exists():
            raise FileExistsError(path)

    analysis = verified_geometry_code(manifest)
    weights = Path(hf_hub_download(
        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "open_clip_pytorch_model.bin",
        revision="1627032197142fbe2a7cfec626f4ced3ae60d07a", local_files_only=True,
    ))
    assert sha256(weights) == manifest["weight_sha256"]
    torch.set_float32_matmul_precision("highest")
    clip, _, transform = sith.create_model_and_transforms("ViT-L-14", str(weights), device="cuda")
    clip.eval()
    dataset_class, templates, prompts, (_, _, n_test, n_classes) = DATASETS[dataset]
    dataset_options = {} if dataset == CUB_DATASET else {"download": False}
    test = dataset_class(DATA_ROOT, "test", transform=transform, **dataset_options)
    assert len(test) == n_test and len(test.classes) == n_classes
    assert repr(transform) == manifest["eval_transform"]
    classifier = sith.create_classification_head(clip, test.classes, templates=templates, quiet=True, device="cuda").eval()
    tokens = sith.get_tokenizer(clip.model_name)(list(prompts)).cuda()
    domain = F.normalize(F.normalize(clip.encode_text(tokens), dim=-1).mean(0), dim=0)
    encoder = clip.image_encoder
    del clip
    baseline = evaluate_predictions(encoder, classifier, test, manifest["eval_batch"])
    print(f"{job}: baseline tested on {len(baseline)} images.", flush=True)

    replace_attn(encoder, MultiheadAttention, layer_indices=list(LAYERS))
    base = {}
    for layer in LAYERS:
        attn = encoder.transformer.resblocks[layer].attn
        base[layer] = (attn.v_lin.weight.clone(), attn.o_lin.weight.clone())
    if method == "lora":
        replace_linear_with_lora(encoder, manifest["rank"], manifest["alpha"], ["v", "o"], layer_indices=list(LAYERS))
    weights_export = torch.load(folder / "adaptation-weights.pt", weights_only=True, map_location="cpu")
    assert (weights_export["job"], weights_export["epoch"], weights_export["source_commit"]) == (
        job, 10, manifest["source_commit"],
    )
    params = dict(encoder.named_parameters())
    expected_keys = {
        f"transformer.resblocks.{i}.attn.{p}_lin.{k}"
        for i in LAYERS for p in ("v", "o") for k in (("lora_a", "lora_b") if method == "lora" else ("weight",))
    }
    assert set(weights_export["parameters"]) == set(manifest["trainable"]) == expected_keys
    for name, weight in weights_export["parameters"].items():
        assert list(weight.shape) == manifest["trainable"][name] == list(params[name].shape)
        params[name].copy_(weight)
    del params, weights_export
    encoder.eval()

    geometry, deltas, pre_vectors = compare_geometry(folder, encoder, base, method, analysis, metrics)
    print(f"{job}: verified 64 heads and 512 delta-VO vectors.", flush=True)
    adapted = evaluate_predictions(encoder, classifier, test, manifest["eval_batch"])
    predictions = compare_predictions(baseline, adapted, torch.as_tensor(test.labels))
    print(f"{job}: local {predictions['adapted_correct']}/{n_test}, Colab {metrics['test']['correct']}/{n_test}.",
          flush=True)

    model_data = DATA_ROOT / "models/ViT-L-14/laion2b_s32b_b82k"
    project = torch.nn.Sequential(encoder.ln_post, encoder.proj).eval()
    image_mean = torch.load(model_data / "image_mean.pt", weights_only=True, map_location="cuda")
    del encoder, classifier, base, attn
    torch.cuda.empty_cache()
    names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    raw = torch.load(model_data / "dictionaries/conceptnet.pt", weights_only=True, map_location="cpu", mmap=True)
    assert len(names) == len(raw)
    dictionary = F.normalize(raw, dim=-1).cuda()
    del raw
    domain_cosines = dictionary @ domain
    dictionary.sub_(dictionary.mean(0))
    dictionary = F.normalize(dictionary, dim=-1)

    explanations = []
    for layer in LAYERS:
        for arm, vectors in (("delta_vo", deltas[layer]["right_vectors"]), ("pre_vo", pre_vectors[layer])):
            rows = explain(layer, vectors, project, image_mean, dictionary, domain_cosines, names)
            explanations.extend({"arm": arm, **row} for row in rows)
            print(f"{job}: layer {layer} {arm}, {len(rows)} COMP explanations.", flush=True)
    assert len(explanations) == 1024

    blind_seed = 23
    if method == "full-vo":
        if dataset == "oxford-iiit-pet":
            blind_seed = 47
        lora_job = job.removesuffix("-full-vo") + "-lora"
        lora = read_json(args.output_dir / f"{lora_job}-full-seed{manifest['seed']}-verified.json")["explanations"]
        group = [{"arm": "lora_delta_vo", **{k: v for k, v in row.items() if k != "arm"}}
                 for row in lora if row["arm"] == "delta_vo"]
        group.extend(row for row in explanations if row["arm"] == "delta_vo")
    else:
        group = explanations
    blind, key = blind_sample(group, seed=blind_seed)
    assert len(blind) == 32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(verified, {
        "manifest": manifest, "export_sha256": digests, "colab_metrics": metrics, "local_test": predictions,
        "geometry": geometry, "domain_prompts": prompts, "explanations": explanations,
        "blind_seed": blind_seed, "blind_key": key,
    })
    write_json(blind_path, blind)


if __name__ == "__main__":
    main()
