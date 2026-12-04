"""Evaluate Fig. 4 on the available test splits with fresh layer-23 codes."""

import argparse
from bisect import bisect_right
import copy
from io import BytesIO
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import sith
from offline_run import RUN, write_result
from paths import DATA_ROOT, CODES
from sith.datasets import DescribableTexturesDataset, Flowers102Dataset, OxfordIIITPetDataset, StanfordCarsDataset
from sith.modeling import MultiheadAttention, replace_attn
from sith.prompts.openai import (
    DESCRIBABLE_TEXTURES_TEMPLATES,
    FLOWERS102_TEMPLATES,
    IMAGENET_CLASSES,
    IMAGENET_TEMPLATES,
    OXFORD_IIIT_PET_TEMPLATES,
    STANFORD_CARS_TEMPLATES,
)


class ImageNetValidation(Dataset):
    classes = IMAGENET_CLASSES

    def __init__(self, root, split, transform, download):
        import pyarrow.parquet as pq

        if split != "test" or download:
            raise ValueError("Use the existing ImageNet validation Parquet files for evaluation.")
        paths = sorted((Path(root) / "imagenet-1k" / "data").glob("validation-*.parquet"))
        self.transform = transform
        self.groups = []
        self.ends = []
        total = 0
        for path in paths:
            file = pq.ParquetFile(path)
            for group in range(file.num_row_groups):
                total += file.metadata.row_group(group).num_rows
                self.groups.append((file, group))
                self.ends.append(total)
        if total != 50_000:
            raise ValueError(f"Expected 50,000 ImageNet validation rows, found {total:,}.")
        self.cached_group = -1
        self.rows = None

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        group_index = bisect_right(self.ends, index)
        if self.cached_group != group_index:
            file, group = self.groups[group_index]
            self.rows = file.read_row_group(group, columns=["image", "label"])
            self.cached_group = group_index
        start = self.ends[group_index - 1] if group_index else 0
        row = index - start
        image_bytes = self.rows.column("image")[row].as_py()["bytes"]
        label = self.rows.column("label")[row].as_py()
        with Image.open(BytesIO(image_bytes)) as image:
            return self.transform(image.convert("RGB")), label


DATASETS = {
    "flowers": (Flowers102Dataset, FLOWERS102_TEMPLATES),
    "pets": (OxfordIIITPetDataset, OXFORD_IIIT_PET_TEMPLATES),
    "cars": (StanfordCarsDataset, STANFORD_CARS_TEMPLATES),
    "dtd": (DescribableTexturesDataset, DESCRIBABLE_TEXTURES_TEMPLATES),
    "imagenet": (ImageNetValidation, IMAGENET_TEMPLATES),
}


def finish(block, encoder, head, cls, attention_output):
    cls = cls + block.ls_1(attention_output)
    cls = cls + block.ls_2(block.mlp(block.ln_2(cls)))
    return head(encoder.proj(encoder._pool(cls)[0])).argmax(dim=-1)


def project_last_attention(attn, norm, weighted_left, images):
    cls = images[:, :1]
    normalized = norm(images)
    batch, tokens, _ = images.shape
    heads = attn.num_heads
    query = attn.q_lin(normalized[:, :1]).reshape(batch, 1, heads, -1).transpose(1, 2)
    key = attn.k_lin(normalized).reshape(batch, tokens, heads, -1).transpose(1, 2)
    value = (normalized @ weighted_left).reshape(batch, tokens, heads, -1).transpose(1, 2)
    shared = F.scaled_dot_product_attention(query, key, value)
    return cls, shared.transpose(1, 2).reshape(batch, 1, -1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, help="Run a smoke test on the first N rows.")
    parser.add_argument("--partial-grid", action="store_true", help="Allow a reduced tensor grid in a smoke test.")
    args = parser.parse_args()
    if args.partial_grid and args.max_samples is None:
        parser.error("--partial-grid requires --max-samples")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")

    torch.set_float32_matmul_precision("highest")
    model, _, transform = sith.create_model_and_transforms(
        "ViT-L-14", "laion2b_s32b_b82k", device="cuda",
    )
    model.eval()
    dataset_class, templates = DATASETS[args.dataset]
    dataset = dataset_class(DATA_ROOT, split="test", transform=transform, download=False)
    classes = dataset.classes
    if args.max_samples is not None:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=True)
    encoder = model.image_encoder
    assert encoder.transformer.batch_first and encoder.pool_type == "tok"
    assert encoder.attn_pool is None and encoder.attn_pool_contrastive is None
    head = sith.create_classification_head(model, classes, templates=templates, device="cuda")
    block = encoder.transformer.resblocks[-1]
    original = copy.deepcopy(block)
    replace_attn(encoder, MultiheadAttention, fold_ln=True, center_weights=True, layer_indices=[23])
    attn = block.attn
    u, s, vh = sith.linalg.svd(attn.get_vo_matrix(), topk=64)
    weighted_left = (u * s.unsqueeze(-2)).transpose(0, 1).flatten(1)
    attn.fold_value_bias()

    patterns = sorted(CODES.glob("layer-23_right_foldln_conceptnet_*-reconstructed.pt"))
    if not patterns or (not args.partial_grid and len(patterns) != 20):
        raise ValueError(f"Unexpected Figure 4 reconstruction grid in {CODES}: {len(patterns)} tensors")
    right = {"folded_identity": vh.reshape(1024, 1024).T.contiguous()}
    for path in patterns:
        name = path.stem.removeprefix("layer-23_right_foldln_conceptnet_").removesuffix("-reconstructed")
        right[name] = torch.load(path, map_location="cuda", weights_only=True).reshape(1024, 1024).T.contiguous()

    torch.set_float32_matmul_precision("high")
    totals = dict.fromkeys(["baseline", "zero", "zero_vo_keep_bias", *right], 0)
    fold_disagreements = 0
    received = 0
    for images, labels in tqdm(loader, desc=args.dataset):
        images, labels = images.to("cuda"), labels.to("cuda")
        features = encoder._embeds(images)
        for prefix in encoder.transformer.resblocks[:-1]:
            features = prefix(features)

        base = head(encoder.proj(encoder._pool(original(features))[0])).argmax(dim=-1)
        cls, shared = project_last_attention(attn, block.ln_1, weighted_left, features)
        predictions = {
            "baseline": base,
            "zero": finish(block, encoder, head, cls, torch.zeros_like(cls)),
            "zero_vo_keep_bias": finish(block, encoder, head, cls, attn.o_lin.bias),
        }
        for name, writer in right.items():
            predictions[name] = finish(block, encoder, head, cls, F.linear(shared, writer, attn.o_lin.bias))

        fold_disagreements += int((predictions["folded_identity"] != base).sum())
        for name, pred in predictions.items():
            totals[name] += int((pred == labels).sum())
        received += len(labels)

    assert received == len(dataset)
    suffix = f"-smoke-{received}" if args.max_samples is not None else ""
    write_result(f"figure4-{args.dataset}{suffix}.json", {
        "dataset": args.dataset, "n": received, "counts": totals,
        "folded_identity_prediction_disagreements": fold_disagreements,
    })


if __name__ == "__main__":
    main()
