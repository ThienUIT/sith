"""Paired image bootstrap for the four frozen Table 5 evaluations."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


from paths import RUN

OUT = RUN / "sith-head-norm"
DATASETS = {"aircraft": 3333, "flowers": 2463, "textures": 1692, "cars": 8041}


def write_csv(name, rows):
    path = OUT / name
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def paired_intervals(matrix, rng, replicates):
    # Multinomial sampling of identical rows is equivalent to sampling image IDs
    # with replacement. Each bootstrap draw is shared across all comparisons.
    patterns, counts = np.unique(matrix, axis=0, return_counts=True)
    n = len(matrix)
    draws = rng.multinomial(n, counts / n, size=replicates)
    return np.quantile((draws @ patterns) * (100 / n), [0.025, 0.975], axis=0)


def plot_contrasts(rows):
    lookup = {(r["dataset"], r["reference"]): r for r in rows if r["setting"] == "normalized"}
    datasets = list(DATASETS)
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    ax.axvline(0, color="#6a7176", linewidth=1, linestyle="--")
    ax.axhspan(2.5, 3.48, color="#f2f4f6", zorder=-1)
    for reference, offset, color, marker, label in [
        ("sith", -.20, "#2763a3", "o", "SITH gốc"),
        ("openclip", 0, "#13362c", "s", "OpenCLIP gốc"),
        ("shuffle_mean", .20, "#bd591a", "^", "Trung bình 10 hoán vị"),
    ]:
        contrasts = [lookup[d, reference] for d in datasets]
        centers = np.array([c["delta_pp"] for c in contrasts])
        lower = centers - np.array([c["ci95_low_pp"] for c in contrasts])
        upper = np.array([c["ci95_high_pp"] for c in contrasts]) - centers
        ax.errorbar(centers, np.arange(len(datasets)) + offset, xerr=[lower, upper],
                    color=color, fmt=marker, markersize=5, capsize=3, label=label)
    ax.set_yticks(range(4), ["Aircraft", "Flowers 102", "DTD", "Stanford Cars"])
    ax.set_ylim(3.5, -.5)
    ax.set_xlabel("Top-1 của SITH chuẩn hóa trừ cấu hình đối chứng (điểm phần trăm)")
    ax.set_title("Hiệu quả chuẩn hóa theo từng head", loc="left", fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    fig.savefig(OUT / "paired-comparisons.png", dpi=180)
    plt.close(fig)


def analyze():
    protocol = json.loads((OUT / "protocol.json").read_text())
    shuffles = [f"shuffle_{i}" for i in protocol["seeds"]]
    summaries, contrasts = [], []
    for dataset, n in DATASETS.items():
        with (OUT / f"{dataset}-predictions.csv").open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n == len({row["image_id"] for row in rows})
        settings = ["openclip", "identity", "sith", "gain_only", "normalized", *shuffles]
        outcomes = {}
        for name in settings:
            correct = np.array([int(r[name]) == int(r["label"]) for r in rows], dtype=float)
            outcomes[name] = correct
            summaries.append(dict(dataset=dataset, n=n, setting=name, correct=int(correct.sum()),
                                  top1_pct=100*correct.mean(), seed_sd_pp=""))
        samples = np.stack([outcomes[k] for k in shuffles])
        outcomes["shuffle_mean"] = samples.mean(axis=0)
        summaries.append(dict(dataset=dataset, n=n, setting="shuffle_mean",
                              correct=samples.sum(axis=1).mean(), top1_pct=100*samples.mean(),
                              seed_sd_pp=100*samples.mean(axis=1).std(ddof=1)))
        pairs = [
            ("normalized", "sith"), ("normalized", "openclip"), ("normalized", "shuffle_mean"),
            ("gain_only", "openclip"), ("sith", "gain_only"), ("sith", "openclip"),
            ("shuffle_mean", "openclip"), ("identity", "openclip"),
        ]
        diffs = np.column_stack([outcomes[a]-outcomes[b] for a,b in pairs])
        lo, hi = paired_intervals(diffs, np.random.default_rng(protocol["bootstrap_seed"]),
                                  protocol["bootstrap_replicates"])
        for j, (name, reference) in enumerate(pairs):
            contrasts.append(dict(dataset=dataset, setting=name, reference=reference,
                                  delta_pp=100*diffs[:,j].mean(),
                                  ci95_low_pp=lo[j], ci95_high_pp=hi[j]))
    write_csv("accuracy.csv", summaries)
    write_csv("paired-comparisons.csv", contrasts)
    plot_contrasts(contrasts)


if __name__ == "__main__":
    analyze()
