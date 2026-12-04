"""Retrieve images for singular vectors from a fixed local pool and export blind panels."""

import csv
import hashlib
import json
import random
import subprocess
import time
from collections import defaultdict

from offline_run import REPO, RUN, configure_offline
from paths import DATA_ROOT, CODES, source_commit

configure_offline()

import sith
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageOps
from sith.datasets import DescribableTexturesDataset, Flowers102Dataset, OxfordIIITPetDataset
from sith.modeling import MultiheadAttentionWithOV
from torch.utils.data import DataLoader, Subset

OUT = RUN / "hybrid" / "local-completion"
LAYERS = (20, 21, 22, 23)
DATASETS = {
    "flowers-102": Flowers102Dataset, "oxford-iiit-pet": OxfordIIITPetDataset, "dtd": DescribableTexturesDataset,
}
TABLES = {7: (22, 2), 8: (22, 3), 9: (23, 0), 10: (23, 4), 11: (23, 8), 12: (23, 11)}
MODELS = DATA_ROOT / "models/ViT-L-14/laion2b_s32b_b82k"
WEIGHT_SHA256 = "5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    if path.is_file():
        if json.loads(path.read_bytes()) != value:
            raise FileExistsError(f"Different contents at {path}.")
        return
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def load_clip():
    weight = hf_hub_download("laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "open_clip_pytorch_model.bin",
                             revision="1627032197142fbe2a7cfec626f4ced3ae60d07a", local_files_only=True)
    assert digest(REPO / weight) == WEIGHT_SHA256
    torch.set_float32_matmul_precision("highest")
    model, _, transform = sith.create_model_and_transforms("ViT-L-14", "laion2b_s32b_b82k", device="cuda")
    return model.eval(), transform


def source_identity():
    return {"commit": source_commit(),
            "weight_sha256": WEIGHT_SHA256, "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
            "dictionary_sha256": digest(MODELS / "dictionaries/conceptnet.pt"),
            "conceptnet_names_sha256": digest(DATA_ROOT / "dictionaries/conceptnet.txt")}


def code_files(sides):
    return {(layer, side): CODES / f"layer-{layer}_{side}_foldln_conceptnet_comp-0.3_sparsity-5.pt"
            for layer, side in sorted(set(sides))}


def image_record(name, split, dataset, index):
    label = dataset.labels[index]
    return {"dataset": name, "split": split, "index": index, "class": dataset.classes[label],
            "path": dataset._files[index].relative_to(DATA_ROOT).as_posix()}


def stratified_indices(labels, total, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    for members in groups.values():
        rng.shuffle(members)
    chosen = []
    while len(chosen) < total:
        classes = [label for label, group in groups.items() if group]
        if not classes:
            raise ValueError("The split lacks sufficient images.")
        rng.shuffle(classes)
        for label in classes[:total - len(chosen)]:
            chosen.append(groups[label].pop())
    return chosen


def query_plan():
    queries = []
    for table, (layer, head) in TABLES.items():
        for side in ("left", "right"):
            for rank in range(5):
                queries.append({"id": f"T{table}-{side}-{rank}", "table": table,
                                "layer": layer, "side": side, "head": head, "rank": rank})
    rng = random.Random(23)
    for layer in LAYERS:
        used = {(q["head"], q["rank"]) for q in queries if (q["layer"], q["side"]) == (layer, "right")}
        pairs = rng.sample([(h, r) for h in range(16) for r in range(5) if (h, r) not in used], 8)
        for i, (head, rank) in enumerate(pairs):
            queries.append({"id": f"L{layer}-{i}", "table": None, "layer": layer,
                            "side": "right", "head": head, "rank": rank})
    rng = random.Random(47)
    controls = {}
    for key in sorted({(x["layer"], x["side"]) for x in queries}):
        band = [(h, r) for h in range(16) for r in range(5)]
        rng.shuffle(band)
        step = rng.randrange(1, len(band))
        controls[key] = dict(zip(band, band[step:] + band[:step], strict=True))
    for query in queries:
        h, r = controls[query["layer"], query["side"]][query["head"], query["rank"]]
        query["control_head"], query["control_rank"] = h, r
    rng = random.Random(11)
    blind = [f"T{table}-{side}-{rng.randrange(5)}" for table in TABLES for side in ("left", "right")]
    assert len(queries) == 92 and len(set(blind)) == 12
    return queries, blind


def collect_cls(encoder, loaders):
    features = defaultdict(list)
    image_vectors = []
    assert encoder.transformer.batch_first and encoder.pool_type == "tok"
    for loader in loaders:
        for images, _ in loader:
            images = images.cuda(non_blocking=True)
            x = encoder._embeds(images)
            for index, block in enumerate(encoder.transformer.resblocks):
                if index in LAYERS:
                    features[index, "left"].append(x[:, 0].cpu())
                x = block(x)
                if index in LAYERS:
                    features[index, "right"].append(x[:, 0].cpu())
            output = encoder.proj(encoder._pool(x)[0])
            if not image_vectors:
                torch.testing.assert_close(output, encoder(images), rtol=0, atol=0)
            image_vectors.append(F.normalize(output, dim=-1).cpu())
        print(f"Encoded {sum(len(batch) for batch in image_vectors)} gallery images", flush=True)
    return {k: F.normalize(torch.cat(v), dim=-1) for k, v in features.items()}, torch.cat(image_vectors)


def write_panels(folder, name, rows, gallery):
    width, height = 930, 232
    for page, start in enumerate(range(0, len(rows), 4), 1):
        part = rows[start:start+4]
        png = Image.new("RGB", (width, height * len(part)), "white")
        draw = ImageDraw.Draw(png)
        for n, row in enumerate(part):
            y = n * height
            draw.text((8, y+6), row["panel"], fill="black", font_size=20)
            for k, image_id in enumerate(row["indices"]):
                with Image.open(REPO / gallery[image_id]["path"]) as src:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(src).convert("RGB"), (291, 191))
                x = 10 + 305*k
                png.paste(thumb, (x+(291-thumb.width)//2, y+30+(191-thumb.height)//2))
                draw.text((x+2, y+207), str(k+1), fill="black", stroke_width=1, stroke_fill="white", font_size=16)
        png.save(folder / f"{name}-{page:02d}.png")


def save_blind(results, gallery, chosen):
    folder = OUT / "grounding-blind"
    folder.mkdir(exist_ok=True)
    sample = [results[query] for query in chosen]
    audit, retrieval, key = [], [], {}
    for i, row in enumerate(sample, 1):
        audit.append({"panel": f"A{i:02d}", "concepts": row["concepts"], "indices": row["audit_top3"]})
        for arm in ("target", "control"):
            retrieval.append((i, arm, row))
    random.Random(53).shuffle(retrieval)
    panels = []
    for i, (query, arm, row) in enumerate(retrieval, 1):
        label = f"R{i:02d}"
        panels.append({"panel": label, "concepts": row["concepts"], "indices": [x["index"] for x in row[arm][:3]]})
        key[label] = {"audit": f"A{query:02d}", "query": row["id"], "arm": arm}
    for name, rows in (("availability", audit), ("retrieval", panels)):
        write_json(folder / f"{name}-concepts.json",
                   [{"panel": x["panel"], "concepts": x["concepts"]} for x in rows])
        write_panels(folder, name, rows, gallery)
    write_json(folder / "key.json", key)


@torch.inference_mode()
def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    model, transform = load_clip()
    gallery, loaders = [], []
    for offset, (name, dataset_type) in enumerate(DATASETS.items()):
        ds = dataset_type(DATA_ROOT, "test", transform=transform, download=False)
        indices = stratified_indices(ds.labels, 400, 11+offset)
        gallery.extend(image_record(name, "test", ds, i) for i in indices)
        loaders.append(DataLoader(Subset(ds, indices), batch_size=24, pin_memory=True))
    assert len({x["path"] for x in gallery}) == 1200
    queries, blind = query_plan()
    paths = code_files((x["layer"], x["side"]) for x in queries)
    write_json(OUT / "grounding-manifest.json", {
        **source_identity(), "transform": repr(transform), "gallery": gallery, "queries": queries,
        "blind_query_ids": blind, "gallery_seed_start": 11, "right_query_seed": 23,
        "control_seed": 47, "blind_query_seed": 11, "blind_arm_shuffle_seed": 53,
        "blind_criterion": "One clearly visible concept compatible with the supplied theme. "
                           "Availability requires a positive in a separate CLIP-ranked audit panel.",
        "split_hashes": {d: digest(DATA_ROOT / d / "split_coop.csv") for d in DATASETS},
        "code_hashes": {path.name: digest(path) for path in paths.values()},
    })
    encoder = model.image_encoder
    del model
    activations, embeddings = collect_cls(encoder, loaders)
    spectra = {}
    for index in LAYERS:
        block = encoder.transformer.resblocks[index]
        folded = MultiheadAttentionWithOV.from_torch_mha(block.attn, ln=block.ln_1, center_weights=True)
        u, _, vh = sith.linalg.svd(folded.get_vo_matrix(), topk=64)
        spectra[index, "left"] = u.transpose(1, 2).cpu()
        spectra[index, "right"] = vh.cpu()
        del folded
    del encoder

    codes = {k: torch.load(path, weights_only=True, map_location="cpu") for k, path in paths.items()}
    names = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    dictionary = torch.load(MODELS / "dictionaries/conceptnet.pt", weights_only=True, map_location="cpu", mmap=True)
    result = {}
    for q in queries:
        key = q["layer"], q["side"]
        head, rank = q["head"], q["rank"]
        weights, indices = (codes[key][name][head, rank] for name in ("scores", "indices"))
        positive = weights > 0
        assert positive.any()
        indices = indices[positive]
        weights = weights[positive] / weights[positive].sum()
        prompt = weights @ F.normalize(dictionary[indices], dim=-1)
        semantic = embeddings @ prompt
        audit = semantic.topk(3).indices.tolist()
        row = {**q, "concepts": [names[i] for i in indices.tolist()], "audit_top3": audit}
        for arm, h, r in (("target", head, rank), ("control", q["control_head"], q["control_rank"])):
            assert arm == "target" or (h, r) != (head, rank)
            scores = activations[key] @ F.normalize(spectra[key][h, r], dim=0)
            value, ids = scores.topk(4)
            row[arm] = [{"index": i, "residual_cosine": float(s), "image_concept_cosine": float(semantic[i])}
                        for i, s in zip(ids.tolist(), value.tolist(), strict=True)]
        result[q["id"]] = row
    save_blind(result, gallery, blind)
    write_json(OUT / "grounding-results.json", {
        "queries": list(result.values()), "seconds": time.monotonic() - started,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })
    print(f"Grounding: {len(result)} queries, 1200 images, blind panels ready.", flush=True)


if __name__ == "__main__":
    main()
