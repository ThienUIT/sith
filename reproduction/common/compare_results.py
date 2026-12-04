"""Compare this run's local observations with the imported paper."""

from paths import DATA_ROOT
import csv
import itertools
import json
import math
from pathlib import Path
from paths import REPO, RUN, TOOLS

from scipy.stats import binomtest



PAPER_TABLE_5 = {"flowers": (76.5, 76.4, 77.5), "aircraft": (36.6, 36.3, 36.9),
                 "textures": (50.1, 49.9, 50.9)}
PAPER_TABLE_2 = {
    (23, 8, 0): [("pink red", .3144), ("red telephone", .1571), ("red and white factors", .1503),
                 ("scarlet reds", .1473), ("red background", .1369)],
    (22, 7, 0): [("late december", .1900), ("winterwear", .1833), ("barren trees in winter", .1729),
                 ("winter buds", .1554), ("winter in valley", .1383)],
    (21, 11, 3): [("ocean beach", .1334), ("surf culture", .1170), ("sandiego", .1116),
                  ("catalina island", .1069), ("southern california", .0213)],
    (20, 4, 0): [("two girls", .2121), ("doublepack", .2065), ("two combatants", .1902),
                 ("comedy duos", .1666), ("two credit cards", .1612)],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(name, entries):
    with (RUN / name).open("w", encoding="utf-8", newline="") as output:
        columns = list(dict.fromkeys(itertools.chain.from_iterable(entries)))
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(entries)


def tables():
    outcomes = []
    for dataset, (base, random, edited) in PAPER_TABLE_5.items():
        for path in sorted(RUN.glob(f"table5-*-{dataset}.json")):
            row = read(path)
            n = row["n"]
            local_base = 100 * row["baseline_correct"] / n
            local_edited = 100 * row["edit_correct"] / n
            gain, loss = row["gained"], row["lost"]
            assert row["edit_correct"] - row["baseline_correct"] == gain - loss
            effect = (gain - loss) / n
            se = math.sqrt(((gain + loss) / n - effect**2) / (n - 1))
            outcomes.append({"table": 5, "dataset": dataset, "run": path.stem, "n": n,
                             "paper_baseline_pct": base, "paper_random_pct": random,
                             "paper_edited_pct": edited, "paper_gain_pp": round(edited - base, 6),
                             "local_baseline_pct": local_base, "local_edit_pct": local_edited,
                             "local_gain_pp": 100 * effect, "edit_minus_paper_pp": local_edited - edited,
                             "gained": gain, "lost": loss,
                             "paired_95_ci_low_pp": 100 * (effect - 1.96 * se),
                             "paired_95_ci_high_pp": 100 * (effect + 1.96 * se),
                             "mcnemar_p_exact": binomtest(gain, gain + loss).pvalue if gain + loss else 1.0})
    write_csv("table5-comparison.csv", outcomes)


def figure_rows():
    measurements = {}
    for path in RUN.glob("fidelity-*.json"):
        for row in read(path):
            measurements[row["dictionary"], str(row["layer"]), row["side"], row["method"], str(row["k"])] = row["mean"]
    accuracy = {}
    for path in RUN.glob("figure4-*.json"):
        row = read(path)
        if path.stem != f"figure4-{row['dataset']}":
            continue
        for method, count in row["counts"].items():
            accuracy[row["dataset"], method] = 100 * count / row["n"]
    entries = []
    with (TOOLS / "paper-plot-values.csv").open(encoding="utf-8", newline="") as file:
        reference = list(csv.DictReader(file))
    for source in reference:
        figure, dataset, dictionary, layer, side, method, k = (
            source[name] for name in ("figure", "dataset", "dictionary", "layer", "side", "method", "k")
        )
        if figure == "4":
            local = accuracy.get((dataset, f"{method}_sparsity-{k}" if k else method))
            expected = float(source["accuracy_pct"])
        elif figure == "9":
            values = [measurements.get((dictionary, str(i), side, method, k)) for i in range(20, 24)]
            local = sum(values) / 4 if all(value is not None for value in values) else None
            expected = float(source["fidelity"])
        else:
            local = measurements.get((dictionary, layer, side, method, k))
            expected = float(source["fidelity"])
        entries.append({**source, "local_value": local, "delta": local - expected if local is not None else None})
    write_csv("figure-comparison.csv", entries)
    summary = []
    keys = sorted({(entry["figure"], entry["dataset"]) for entry in entries})
    for figure, dataset in keys:
        expected = [row for row in entries if (row["figure"], row["dataset"]) == (figure, dataset)]
        errors = [abs(row["delta"]) for row in expected if row["delta"] is not None]
        limit = .10 if figure == "4" else .002
        summary.append({"figure": figure, "dataset": dataset, "points_in_pdf": len(expected),
                        "points_run": len(errors), "max_absolute_error": max(errors, default=None),
                        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
                        "comparison_window": limit, "within_comparison_window": sum(e <= limit for e in errors)})
    write_csv("figure-coverage.csv", summary)


def compare_codes():
    import torch

    concepts = (DATA_ROOT / "dictionaries/conceptnet.txt").read_text(encoding="utf-8").splitlines()
    repo_codes = DATA_ROOT / "models/ViT-L-14/laion2b_s32b_b82k/decompositions"
    descriptors = []
    cache_comparison = []
    for layer in range(20, 24):
        name = f"layer-{layer}_right_foldln_conceptnet_comp-0.3_sparsity-5.pt"
        original = torch.load(repo_codes / name, weights_only=True, map_location="cpu")
        fresh_path = RUN / "fresh-codes" / name
        cases = {"repo": original}
        if fresh_path.exists():
            fresh = torch.load(fresh_path, weights_only=True, map_location="cpu")
            cases["fresh"] = fresh
            equal = (fresh["indices"] == original["indices"]) | ((fresh["scores"] == 0) & (original["scores"] == 0))
            same_rows = equal.all(-1)
            close_scores = torch.isclose(fresh["scores"], original["scores"], atol=1e-4, rtol=0)
            cache_comparison.append({"layer": layer, "n_vectors": same_rows.numel(),
                                     "same_order_nonzero_indices": int(same_rows.sum()),
                                     "same_order_and_weights_at_1e4": int((same_rows & close_scores.all(-1)).sum()),
                                     "max_abs_weight_delta_in_same_order_rows":
                                         float((fresh["scores"] - original["scores"]).abs()[same_rows].max())
                                         if same_rows.any() else None})
        for (ref_layer, head, vector), reference in PAPER_TABLE_2.items():
            if layer != ref_layer:
                continue
            for source, coded in cases.items():
                indices = coded["indices"][head, vector].tolist()
                weights = coded["scores"][head, vector].tolist()
                for order, ((term, weight), index, found_weight) in enumerate(zip(reference, indices, weights, strict=True), 1):
                    found_term = concepts[index].strip()
                    descriptors.append({"layer": layer, "head": head, "vector": vector, "source": source,
                                        "order": order, "paper_concept": term, "local_concept": found_term,
                                        "paper_weight": weight, "local_weight": found_weight,
                                        "concept_match": term == found_term,
                                        "rounded_weight_match": weight == round(found_weight, 4)})
    write_csv("table2-comparison.csv", descriptors)
    if cache_comparison:
        write_csv("fresh-vs-repo-codes.csv", cache_comparison)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("codes", "figures", "tables"))
    mode = parser.parse_args().mode
    RUN.mkdir(parents=True, exist_ok=True)
    {"codes": compare_codes, "figures": figure_rows, "tables": tables}[mode]()
