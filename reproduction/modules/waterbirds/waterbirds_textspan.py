"""Measure the fixed TextSpan geographic-head zero-ablation on Waterbirds test."""

from paths import DATA_ROOT
import runpy
import sys

from paths import TOOLS
from grounding_local import REPO, RUN, WEIGHT_SHA256, digest, load_clip, write_json
import sith
import torch
from sith.datasets import BinaryWaterbirdsDataset
from sith.prompts.openai import IMAGENET_TEMPLATES

from waterbirds_local import evaluate_split


# Geographic heads from the TextSpan ViT-L/14 baseline recorded in this checkout.
HEADS = {21: (1, 3, 6, 8, 11, 13, 14), 22: (2, 12, 13, 15), 23: (1, 3, 5, 6)}


@torch.inference_mode()
def main():
    model, transform = load_clip()
    torch.set_float32_matmul_precision("high")
    dataset = BinaryWaterbirdsDataset(DATA_ROOT, "test", transform=transform, download=False)
    classifier = sith.create_classification_head(model, dataset.classes, templates=IMAGENET_TEMPLATES, device="cuda")
    for layer, heads in HEADS.items():
        attention = model.image_encoder.transformer.resblocks[layer].attn
        projection = attention.out_proj.weight.view(attention.embed_dim, attention.num_heads, attention.head_dim)
        projection[:, list(heads), :] = 0
        assert torch.count_nonzero(projection[:, list(heads), :]) == 0

    evaluate = runpy.run_path(str(TOOLS / "evaluators/spurious/test_waterbirds.py"))["evaluate"]
    metrics = evaluate_split(evaluate, model.image_encoder, classifier, dataset, 32)
    assert metrics["n"] == 5794
    write_json(RUN / "table3-textspan-zero-ablation.json", {
        "checkpoint_sha256": WEIGHT_SHA256,
        "split_metadata_sha256": digest(DATA_ROOT / "waterbird_complete95_forest2water2/metadata.csv"),
        "head_selection_source": "TextSpan ViT-L/14 geographic head IDs, recorded by the reproduction runner",
        "ablated_heads": {str(layer): list(heads) for layer, heads in HEADS.items()},
        "paper": {"overall_pct": 81.8, "worst_group_pct": 68.0},
        "local": metrics,
    })
    print(f"Waterbirds: {metrics['n']} images, overall {metrics['overall_pct']:.4f}%, "
          f"worst group {metrics['worst_group_pct']:.4f}%.", flush=True)


if __name__ == "__main__":
    main()
