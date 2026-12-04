"""Run the pre-specified Table 5 matched Random control on the local GPU."""

import argparse
import hashlib
import json
import runpy
import subprocess
import time
from copy import deepcopy
from itertools import chain
from pathlib import Path
from unittest.mock import patch

from offline_run import REPO, RUN, configure_offline
from paths import TOOLS

configure_offline()

import sith
import torch
from torch.utils.data import DataLoader


SEEDS = (11, 23, 37, 47, 59)
DATASETS = ("flowers", "aircraft", "textures")
EVALUATOR = "experiments/classification/test.py"


def indexed_evaluator():
    path = TOOLS / "evaluators/classification/test.py"
    return runpy.run_path(str(path)), hashlib.sha256(path.read_bytes()).hexdigest()


def capture_interventions(edit_model, clip, classes, options):
    svd = sith.linalg.svd
    diag_embed = torch.diag_embed
    factors = []
    scaled = []

    def record_svd(*args, **kwargs):
        result = svd(*args, **kwargs)
        factors.append(tuple(item.clone() for item in result))
        return result

    def record_diagonal(values, *args, **kwargs):
        scaled.append(values.clone())
        return diag_embed(values, *args, **kwargs)

    with patch.object(sith.linalg, "svd", record_svd), patch.object(torch, "diag_embed", record_diagonal):
        edit_model(clip, classes, options)
    assert len(factors) == len(scaled) == len(options.layers)
    for (_, singular, _), edited in zip(factors, scaled, strict=True):
        assert singular.shape == edited.shape and torch.all(singular > 0)
        assert torch.isfinite(edited).all()
    return factors, scaled


def prepare_random_matrices(factors, scaled, layers):
    generators = {seed: torch.Generator().manual_seed(seed) for seed in SEEDS}
    matrices = {"folded_identity": []}
    matrices.update({f"random_{seed}": [] for seed in SEEDS})
    interventions = {}

    for index, (u, singular, vh), edited_s in zip(layers, factors, scaled, strict=True):
        heads, rank = singular.shape
        scales = edited_s / singular
        assert torch.all(scales >= 0.8 - 1e-6)
        sorted_scales = scales.sort(dim=-1).values
        layer_record = {
            "sith_scales": scales.cpu().tolist(),
            "sith_delta_frobenius": float(torch.linalg.vector_norm(edited_s - singular)),
            "random": {},
        }
        singular_by_arm = {"folded_identity": singular}
        for seed, generator in generators.items():
            permutation = torch.stack([torch.randperm(rank, generator=generator) for _ in range(heads)])
            shuffled = scales.gather(1, permutation.to(scales.device))
            assert torch.equal(shuffled.sort(dim=-1).values, sorted_scales)
            randomized_s = singular * shuffled
            singular_by_arm[f"random_{seed}"] = randomized_s
            layer_record["random"][str(seed)] = {
                "permutations": permutation.tolist(),
                "delta_frobenius": float(torch.linalg.vector_norm(randomized_s - singular)),
            }
        for arm, singular_values in singular_by_arm.items():
            matrices[arm].append(
                (u @ torch.diag_embed(singular_values) @ vh).transpose(1, 2).flatten(0, 1)
            )
        interventions[str(index)] = layer_record

    return matrices, interventions


def tail_logits(encoder, classifier, blocks, features):
    for block in blocks:
        features = block(features)
    return classifier(encoder.proj(encoder._pool(features)[0]))


def paired_counts(predictions, reference, labels):
    correct = predictions == labels
    reference_correct = reference == labels
    return {
        "correct": int(correct.sum()),
        "accuracy_pct": 100 * float(correct.double().mean()),
        "gained": int((correct & ~reference_correct).sum()),
        "lost": int((~correct & reference_correct).sum()),
        "prediction_disagreements": int((predictions != reference).sum()),
    }


@torch.inference_mode()
def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    script, evaluator_sha256 = indexed_evaluator()
    options = script["get_parser"]().parse_args([
        "--dataset", args.dataset, "--fold-ln", "--filter-dictionary", "--device", "cuda",
        "--batch-size", str(args.batch_size), "--num-workers", "0",
    ])
    torch.set_float32_matmul_precision("high")
    clip, _, transform = sith.create_model_and_transforms(
        options.model_name, pretrained=options.pretrained, device=options.device,
    )
    clip.eval()
    dataset, templates = script["get_dataset"](options, transform)
    classifier = sith.create_classification_head(
        clip, classes=dataset.classes, templates=templates, device=options.device,
    ).eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=True)
    iterator = iter(loader)
    first = next(iterator)
    encoder = clip.image_encoder
    cut = options.layers[0]
    blocks = encoder.transformer.resblocks
    assert encoder.transformer.batch_first
    assert options.layers == list(range(cut, len(blocks)))
    prefix = blocks[:cut]
    sample = first[0].cuda()
    original_logits = classifier(encoder(sample))
    original_tail = deepcopy(blocks[cut:]).cpu()

    print(f"{args.dataset}: {len(dataset)} test images. Calculating SITH interventions.", flush=True)
    factors, scaled = capture_interventions(script["edit_model"], clip, dataset.classes, options)
    edited_tail = blocks[cut:].eval()
    direct_edited_logits = classifier(encoder(sample))
    del clip
    assert all(
        (block.attn.num_heads, block.attn.head_dim) == singular.shape
        for block, (_, singular, _) in zip(edited_tail, factors, strict=True)
    )
    matrices, interventions = prepare_random_matrices(factors, scaled, options.layers)
    matrices = {"sith": [block.attn.vo_lin.weight.detach() for block in edited_tail], **matrices}
    del factors, scaled
    original_tail.cuda()

    predictions = {arm: [] for arm in ("baseline", *matrices)}
    label_batches = []
    parity = {"prefix_baseline_max_abs": 0.0, "prefix_sith_max_abs": 0.0}
    for step, (images, labels) in enumerate(chain((first,), iterator), 1):
        features = encoder._embeds(images.cuda(non_blocking=True))
        for block in prefix:
            features = block(features)
        baseline = tail_logits(encoder, classifier, original_tail, features)
        arm_predictions = [baseline.argmax(-1)]
        if step == 1:
            torch.testing.assert_close(original_logits, baseline, rtol=0, atol=0)
        for arm, weights in matrices.items():
            for block, weight in zip(edited_tail, weights, strict=True):
                block.attn.vo_lin.weight.set_(weight)
            logits = tail_logits(encoder, classifier, edited_tail, features)
            if step == 1 and arm == "sith":
                torch.testing.assert_close(direct_edited_logits, logits, rtol=0, atol=0)
            if arm == "folded_identity":
                torch.testing.assert_close(logits, baseline, rtol=0.002, atol=0.02)
                key = "folded_identity_max_abs"
                parity[key] = max(parity.get(key, 0.0), float((logits - baseline).abs().max()))
            arm_predictions.append(logits.argmax(-1))
        for arm, batch in zip(predictions, torch.stack(arm_predictions).cpu(), strict=True):
            predictions[arm].append(batch)
        label_batches.append(labels)
        if step == 1 or step % 10 == 0 or step == len(loader):
            print(f"{args.dataset}: batch {step}/{len(loader)}, {time.perf_counter() - start:.1f}s", flush=True)

    labels = torch.cat(label_batches)
    assert len(labels) == len(dataset) and torch.equal(labels, torch.as_tensor(dataset.labels))
    predictions = {arm: torch.cat(batches) for arm, batches in predictions.items()}
    metrics = {arm: paired_counts(preds, predictions["baseline"], labels) for arm, preds in predictions.items()}
    parity["folded_identity_top1_disagreements"] = metrics["folded_identity"]["prediction_disagreements"]
    sith_vs_random = {
        str(seed): paired_counts(predictions["sith"], predictions[f"random_{seed}"], labels)
        for seed in SEEDS
    }
    payload = {
        "dataset": args.dataset,
        "split": "test",
        "n": len(labels),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "indexed_evaluator_sha256": evaluator_sha256,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "options": vars(options),
        "seeds": SEEDS,
        "metrics": metrics,
        "sith_vs_random": sith_vs_random,
        "parity": parity,
        "interventions": interventions,
        "labels": labels.tolist(),
        "predictions": {arm: preds.tolist() for arm, preds in predictions.items()},
        "elapsed_seconds": time.perf_counter() - start,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, separators=(",", ":"))
        output.write("\n")
    print(json.dumps({"metrics": metrics, "parity": parity}, indent=2), flush=True)


if __name__ == "__main__":
    main()
