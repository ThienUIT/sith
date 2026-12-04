"""Run the local Waterbirds evaluator with scores exported by the Colab notebook."""

from paths import DATA_ROOT
import argparse
import copy
import hashlib
import json
import math
import runpy
import sys
import time
from pathlib import Path

from paths import TOOLS
from waterbirds_packet import HEADS, LAYERS, RANK, REPO, ROOT, import_scores, load_json, save_json, sha256


RATES = (.025, .05, .10, .20)
MAX_OVERALL_LOSS_PP = .5
SEEDS = (11, 23, 37, 47, 59)


def make_masks(strength, score):
    import torch

    order = torch.argsort(strength.flatten(), descending=True, stable=True)
    candidates = {}
    for rate in RATES:
        mask = torch.zeros(order.numel(), dtype=torch.bool)
        mask[order[:round(rate * order.numel())]] = True
        candidates[rate] = mask.reshape_as(strength)
    return candidates, score >= 3


def matched_random(mask, seed):
    import torch

    generator = torch.Generator().manual_seed(seed)
    random_mask = torch.zeros_like(mask)
    for row, count in zip(random_mask.flatten(0, 1), mask.sum(-1).flatten(), strict=True):
        row[torch.randperm(RANK, generator=generator)[:int(count)]] = True
    return random_mask


def choose_rate(validation):
    base = validation["baseline"]["overall_pct"]
    qualifying = [rate for rate in RATES
                  if validation[f"rate-{rate:g}"]["overall_pct"] >= base - MAX_OVERALL_LOSS_PP]
    if not qualifying:
        return .10, False
    return max(qualifying, key=lambda rate: (validation[f"rate-{rate:g}"]["worst_group_pct"], -rate)), True


class SpectralEditor:
    def __init__(self, model):
        import torch
        from sith import linalg
        from sith.modeling import MultiheadAttentionWithOV, replace_attn

        self.blocks = [model.transformer.resblocks[layer] for layer in LAYERS]
        self.original = [(block.attn, block.ln_1) for block in self.blocks]
        for block in self.blocks:
            block.ln_1 = copy.deepcopy(block.ln_1)
        previous_precision = torch.get_float32_matmul_precision()
        try:
            # Match the fresh-code export's folded matrices and sign convention.
            torch.set_float32_matmul_precision("highest")
            replace_attn(model, MultiheadAttentionWithOV, fold_ln=True, center_weights=True,
                         layer_indices=list(LAYERS))
            self.folded = [(block.attn, block.ln_1) for block in self.blocks]
            self.spectra = [linalg.svd(attn.get_vo_matrix(), topk=RANK) for attn, _ in self.folded]
        finally:
            torch.set_float32_matmul_precision(previous_precision)
        self.restore_original()

    def restore_original(self):
        for block, (attention, norm) in zip(self.blocks, self.original, strict=True):
            block.attn, block.ln_1 = attention, norm

    def apply(self, mask):
        for block, (attention, norm), (u, s, vh), removed in zip(
            self.blocks, self.folded, self.spectra, mask, strict=True,
        ):
            block.attn, block.ln_1 = attention, norm
            retained = s.masked_fill(removed.to(device=s.device), 0)
            attention.set_vo_matrix((u * retained.unsqueeze(-2)) @ vh)


def evaluate_split(evaluate, model, head, dataset, batch_size):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, pin_memory=True, num_workers=0)
    predictions = []
    hook = head.register_forward_hook(lambda module, inputs, output: predictions.append(output.argmax(-1).cpu()))
    started = time.monotonic()
    try:
        metrics = evaluate(model, head, loader, dataset, "cuda")
    finally:
        hook.remove()
    predicted = torch.cat(predictions)
    labels, places = torch.tensor(dataset.labels), torch.tensor(dataset.places_labels)
    if len(predicted) != len(labels):
        raise ValueError("The evaluated sample count differs from the split labels.")
    groups = {str((bird, place)): int(((labels == bird) & (places == place)).sum())
              for bird in range(2) for place in range(2)}
    if min(groups.values()) == 0:
        raise ValueError("Validation and test must contain all four groups.")
    correct = predicted == labels
    if not math.isclose(100 * correct.double().mean().item(), metrics["full"], abs_tol=.001, rel_tol=0):
        raise ValueError("Saved predictions disagree with the indexed evaluator.")
    return {"n": len(labels), "group_counts": groups, "overall_pct": metrics["full"],
            "worst_group_pct": min(metrics[key] for key in groups), "group_accuracy_pct": metrics,
            "predictions": predicted.tolist(), "seconds": round(time.monotonic() - started, 2)}


def smoke(model, head, editor, dataset):
    import torch

    images = torch.stack([dataset[i][0] for i in range(4)]).cuda()
    empty = torch.zeros((len(LAYERS), HEADS, RANK), dtype=torch.bool)
    baseline = head(model(images))
    editor.apply(empty)
    identity = head(model(images))
    modified = empty.clone()
    modified[..., :8] = True
    editor.apply(modified)
    edited = head(model(images))
    max_identity_delta = (baseline - identity).abs().max().item()
    if not torch.isfinite(edited).all() or not torch.equal(baseline.argmax(-1), identity.argmax(-1)):
        raise RuntimeError("The smoke test failed identity parity or produced nonfinite logits.")
    if not (baseline - edited).abs().max().item() > max_identity_delta:
        raise RuntimeError("The test edit did not affect logits beyond identity error.")
    print(f"Smoke passed on four validation images. Maximum identity logit error: {max_identity_delta:.6f}")


def run(args, imported):
    import torch
    from sith import create_classification_head, create_model_and_transforms
    from sith.datasets import BinaryWaterbirdsDataset
    from sith.prompts.openai import IMAGENET_TEMPLATES

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    dataset_root = DATA_ROOT
    baseline, _, transform = create_model_and_transforms("ViT-L-14", "laion2b_s32b_b82k", device="cuda")
    baseline.eval()
    validation = BinaryWaterbirdsDataset(dataset_root, "val", transform=transform, download=False)
    head = create_classification_head(baseline, validation.classes, templates=IMAGENET_TEMPLATES, device="cuda")
    model = baseline.image_encoder
    del baseline
    editor = SpectralEditor(model)
    if args.smoke:
        smoke(model, head, editor, validation)
        return

    source = TOOLS / "evaluators/spurious/test_waterbirds.py"
    evaluate = runpy.run_path(str(source))["evaluate"]
    scores = torch.tensor(imported["values"], dtype=torch.float64).reshape(len(LAYERS), HEADS, RANK, 2)
    strength, score = scores[..., 1], scores[..., 0]
    candidates, threshold_mask = make_masks(strength, score)
    identity = {"commit": load_json(args.packet)["commit"], "entry_sha256": sha256(Path(__file__)),
                "evaluator_sha256": sha256(source), "packet_sha256": imported["packet_sha256"],
                "scores_sha256": imported["scores_sha256"], "judge": imported["judge"],
                "metadata_sha256": sha256(dataset_root / "waterbird_complete95_forest2water2/metadata.csv"),
                "batch_size": args.batch_size, "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    output = args.output or ROOT / "runs" / f"table3-{identity['scores_sha256'][:12]}.json"
    result = {"config": identity, "status": "running", "validation": {}, "test": {}}
    if output.exists():
        result = load_json(output)
        if result["config"] != identity:
            raise ValueError(f"The existing output belongs to another run. Use a new --output path: {output}")
    print(f"Local results and resume state: {output}", flush=True)

    def record(split, name, dataset, mask=None):
        if name in result[split]:
            return
        print(f"{split} / {name}", flush=True)
        if mask is None:
            editor.restore_original()
        else:
            editor.apply(mask)
        metrics = evaluate_split(evaluate, model, head, dataset, args.batch_size)
        if mask is not None:
            metrics["ablated_vectors"] = int(mask.sum())
            metrics["mask_sha256"] = hashlib.sha256(bytes(mask.flatten().tolist())).hexdigest()
        result[split][name] = metrics
        save_json(output, result)
        print(f"{metrics['overall_pct']:.2f}% overall | {metrics['worst_group_pct']:.2f}% worst-group", flush=True)

    record("validation", "baseline", validation)
    for rate, mask in candidates.items():
        record("validation", f"rate-{rate:g}", validation, mask)
    rate, passed_guard = choose_rate(result["validation"])
    result["selection"] = {"rate": rate, "passed_validation_overall_guard": passed_guard,
                           "max_validation_overall_loss_pp": MAX_OVERALL_LOSS_PP}
    save_json(output, result)

    test = BinaryWaterbirdsDataset(dataset_root, "test", transform=transform, download=False)
    if test.classes != validation.classes:
        raise ValueError("Waterbirds class ordering changed across splits.")
    selected_mask = candidates[rate]
    record("test", "baseline", test)
    record("test", "colab-judge-validation-selected", test, selected_mask)
    record("test", "colab-judge-fixed-score-ge-3", test, threshold_mask)
    for seed in SEEDS:
        record("test", f"matched-random-{seed}", test, matched_random(selected_mask, seed))
    whole_heads = torch.zeros((len(LAYERS), HEADS), dtype=torch.bool)
    head_order = strength.mean(-1).flatten().argsort(descending=True, stable=True)
    whole_heads.view(-1)[head_order[:round(int(selected_mask.sum()) / RANK)]] = True
    record("test", "whole-head-colab-score", test, whole_heads[..., None].expand_as(selected_mask))
    result["status"] = "completed"
    save_json(output, result)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--packet", type=Path, default=ROOT / "waterbirds-packet.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="Check GPU/data/edits with four validation images.")
    args = parser.parse_args()
    if not args.smoke and args.scores is None:
        parser.error("--scores is required for a full experiment.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    imported = None if args.smoke else import_scores(args.packet, args.scores)
    sys.path.insert(0, str(TOOLS))
    from offline_run import configure_offline

    configure_offline()
    run(args, imported)


if __name__ == "__main__":
    main()
