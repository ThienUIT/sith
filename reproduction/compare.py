"""Compare a new SITH measurement or an archived one with paper references."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPRO = Path(__file__).resolve().parent
KEYS = ("case", "metric", "unit", "variant")
FIELDS = (*KEYS, "n", "local", "author", "difference", "match", "relation", "paper")
FIGURE4_COUNTS = {"flowers": 2463, "pets": 3669, "cars": 8041, "imagenet": 50000}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def metric(case, name, unit, variant, local, count, relation="comparison"):
    return dict(zip((*KEYS, "local", "n", "relation"), (case, name, unit, variant, local, count, relation), strict=True))


def identity(row):
    return tuple(row[key] for key in KEYS)


def json_sources(path):
    return [json.loads(file.read_text(encoding="utf-8")) for file in (
        sorted(path.glob("fidelity-*.json")) if path.is_dir() else [path]
    )]


def native_rows(item, path):
    if item == "table-02":
        for row in rows(path):
            case = "/".join(row[key] for key in ("layer", "head", "vector", "order"))
            yield metric(case, "concept", "text", row["source"], row["local_concept"], 1)
            yield metric(case, "weight", "coefficient", row["source"], row["local_weight"], 1)
    elif re.fullmatch(r"table-(0[7-9]|1[0-2])", item):
        for row in rows(path):
            if int(row["table"]) != int(item[-2:]):
                continue
            case = "/".join(row[key] for key in ("layer", "head", "rank", "side", "order"))
            yield metric(case, "concept_match", "binary", "fresh", int(row["concept_match"] == "True"), 1)
            yield metric(case, "weight", "coefficient", "fresh", row["local_weight"], 1)
    elif item == "table-03":
        data, = json_sources(path)
        if "local" in data and "paper" in data:
            for metric_name in ("overall", "worst_group"):
                yield metric("test", metric_name, "%", "textspan", data["local"][f"{metric_name}_pct"], data["local"]["n"])
            return
        size = sum(data["counts"].values())
        for group, value in data["accuracy_pct"].items():
            yield metric(group, "accuracy", "%", "baseline", value, data["counts"].get(group, size))
        yield metric("test", "worst_group", "%", "baseline", data["worst_group_pct"], size)
    elif item == "table-05":
        data, = json_sources(path)
        dataset, n = data["dataset"], data["n"]
        for name, field in (("baseline", "baseline_correct"), ("edited", "edit_correct")):
            yield metric(dataset, name, "%", path.stem, 100 * data[field] / n, n,
                         "comparison" if n == {"flowers": 2463, "aircraft": 3333, "textures": 1692}[dataset] else "subset")
    elif item == "figure-04":
        data, = json_sources(path)
        dataset, n = data["dataset"], data["n"]
        for method, count in data["counts"].items():
            name = method.replace("_sparsity-", "/")
            yield metric(f"{dataset}/conceptnet/23/right/{name}", "top1", "%", "local", 100 * count / n, n,
                         "comparison" if n == FIGURE4_COUNTS.get(dataset) else "subset")
    elif item in ("figure-03", "figure-09", "figure-10", "figure-11"):
        groups = defaultdict(dict)
        for values in json_sources(path):
            if isinstance(values, dict):
                for row in values["figures_3_10_11"]:
                    if str(row["figure"]) == str(int(item[-2:])):
                        case = "/".join(str(row[key]) for key in ("layer", "side", "method", "k"))
                        yield metric(case, "interpretability", "score 1-5", "qwen", row["qwen_mean"], row["n"],
                                     "alternate judge")
                continue
            for row in values:
                layer = int(row["layer"])
                dictionary, side, method, k = (row[key] for key in ("dictionary", "side", "method", "k"))
                if item == "figure-09":
                    groups[f"{dictionary}/{side}/{method}/{k}"][layer] = row["mean"]
                else:
                    yield metric(f"{dictionary}/{layer}/{side}/{method}/{k}", "cosine_fidelity", "cosine",
                                 "local", row["mean"], 1024)
        for case, values in groups.items():
            if set(values) == {20, 21, 22, 23}:
                yield metric(case, "cosine_fidelity", "cosine", "local", mean(values.values()), 4096)
    elif item == "figure-05":
        data, = json_sources(path)
        refs = rows(REPRO / "tables/table-02/paper-reference.csv")
        terms = {row["case"]: row["author"] for row in refs if row["metric"] == "concept" and row["variant"] == "repo"}
        for row in data["examples"]:
            case = "/".join(str(row[key]) for key in ("layer", "head", "rank"))
            variant = "adjacent" if row["adjacent_rank_diagnostic"] else "cc12m"
            reference_case = f"{row['layer']}/{row['head']}/3" if variant == "adjacent" else case
            reference = [terms.get(f"{reference_case}/{i}") for i in range(1, 6)]
            count = sum(a == b for a, b in zip(row["concepts"], reference)) if all(reference) else None
            yield metric(case, "ordered_concept_matches", "count", variant, count, len(row["concepts"]),
                         "qualitative subset")
    elif item == "figure-07":
        data, = json_sources(path)
        job = data["manifest"]["job"]
        dataset, method = job.split("-", 1)
        geometry = data["geometry"]
        yield metric(f"{dataset}/{method}", "spectral_cosine", "cosine", "local", geometry["mean"],
                     len(geometry["rows"]))
        if dataset == "cub":
            for layer in range(20, 24):
                values = [row["spectral_cosine"] for row in geometry["rows"] if row["layer"] == layer]
                yield metric(f"{dataset}/{method}/{layer}", "spectral_cosine", "cosine", "local",
                             mean(values), len(values))
    elif item in ("figure-06", "figure-08"):
        data, = json_sources(path)
        if item == "figure-06":
            for row in data["figure6"]:
                yield metric(f"{row['layer']}/{row['method']}", "grounding", "%", "qwen-vl",
                             row["local_pct"], row["n"], "exploratory subset")
        else:
            for row in data["figure8"]:
                yield metric(row["job"], "alignment_yes", "%", "qwen-1.5b",
                             row["local_yes_pct"], row["n"], "alternate judge")
    elif item.startswith("table-") and 13 <= int(item[-2:]) <= 20:
        data, = json_sources(path)
        for row in data["examples"]:
            if row["table"] == int(item[-2:]):
                case = "/".join(str(row[key]) for key in ("layer", "head", "rank", "side"))
                yield metric(case, "paper_concept_overlap", "count", path.parent.name,
                             len(row["overlap"]), len(row["paper_concepts"]), "subset")
    else:
        raise ValueError("use measurements.csv for this item")


def compare(observations, reference):
    author = {identity(row): row for row in reference}
    for local in observations:
        paper = author.get(identity(local))
        result = {field: local.get(field, "") for field in FIELDS}
        if paper is None:
            result["relation"] = "paper reference unavailable"
        else:
            result.update(author=paper["author"], paper=paper["paper"])
            if local["local"] in ("", None):
                result["relation"] = "local value unavailable"
            elif local["unit"] == "text":
                result["match"] = local["local"].strip().casefold() == paper["author"].strip().casefold()
            else:
                result["difference"] = float(local["local"]) - float(paper["author"])
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item")
    parser.add_argument("results", type=Path, help="Archive measurements.csv or native runner output")
    parser.add_argument("--native", action="store_true", help="Parse native runner output")
    parser.add_argument("--output", type=Path, help="Write comparison CSV to a file")
    args = parser.parse_args()
    catalog = json.loads((REPRO / "catalog.json").read_text(encoding="utf-8"))
    if args.item not in catalog:
        parser.error(f"unknown item {args.item!r}")
    reference = rows(REPRO / catalog[args.item] / "paper-reference.csv")
    observations = list(native_rows(args.item, args.results) if args.native else rows(args.results))
    if not observations or not {"local", "n", *KEYS}.issubset(observations[0]):
        parser.error("no measurements found for this item or input format")
    output = sys.stdout if args.output is None else args.output.open("w", newline="", encoding="utf-8")
    try:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(compare(observations, reference))
    finally:
        if args.output is not None:
            output.close()


if __name__ == "__main__":
    main()
