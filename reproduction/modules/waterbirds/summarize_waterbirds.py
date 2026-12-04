"""Validate Waterbirds predictions and summarize the hybrid Table 3 run."""

from paths import DATA_ROOT
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from waterbirds_local import RATES, SEEDS, choose_rate
from waterbirds_packet import REPO, ROOT, load_json, sha256


GROUPS = ((0, 0), (0, 1), (1, 0), (1, 1))


def read_metadata(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {name: np.array([(int(row["y"]), int(row["place"])) for row in rows if int(row["split"]) == split])
            for name, split in (("validation", 1), ("test", 2))}


def check_metrics(result, splits):
    for split, truth in splits.items():
        expected_groups = {str((y, place)): int(((truth[:, 0] == y) & (truth[:, 1] == place)).sum())
                           for y, place in GROUPS}
        for name, arm in result[split].items():
            predictions = np.asarray(arm["predictions"])
            if predictions.shape != (len(truth),) or not np.isin(predictions, (0, 1)).all():
                raise ValueError(f"Unexpected predictions for {split}/{name}.")
            if arm["n"] != len(truth) or arm["group_counts"] != expected_groups:
                raise ValueError(f"Unexpected group counts for {split}/{name}.")
            correct = predictions == truth[:, 0]
            group_accuracies = [100 * correct[(truth[:, 0] == y) & (truth[:, 1] == place)].mean()
                                for y, place in GROUPS]
            recorded = [arm["group_accuracy_pct"][str(group)] for group in GROUPS]
            if not np.allclose(group_accuracies, recorded, atol=0.001, rtol=0):
                raise ValueError(f"Group reconstruction disagrees with evaluator for {split}/{name}.")
            if not np.allclose([100 * correct.mean(), min(group_accuracies)],
                               [arm["overall_pct"], arm["worst_group_pct"]], atol=0.001, rtol=0):
                raise ValueError(f"Aggregate reconstruction disagrees for {split}/{name}.")


def paired_ci(baseline, candidate, truth, samples=20000):
    rng = np.random.default_rng(20261129)
    reference = (np.asarray(baseline["predictions"]) == truth[:, 0]).astype(int)
    edited = (np.asarray(candidate["predictions"]) == truth[:, 0]).astype(int)
    base_counts, edit_counts, sizes = [], [], []
    for label, place in GROUPS:
        mask = (truth[:, 0] == label) & (truth[:, 1] == place)
        n = int(mask.sum())
        patterns = np.bincount(2 * reference[mask] + edited[mask], minlength=4)
        draws = rng.multinomial(n, patterns / n, size=samples)
        base_counts.append(draws[:, 2] + draws[:, 3])
        edit_counts.append(draws[:, 1] + draws[:, 3])
        sizes.append(n)
    base, edit, sizes = np.array(base_counts), np.array(edit_counts), np.array(sizes)
    overall_delta = 100 * (edit.sum(axis=0) - base.sum(axis=0)) / sizes.sum()
    worst_delta = 100 * ((edit / sizes[:, None]).min(axis=0) - (base / sizes[:, None]).min(axis=0))
    return [np.quantile(metric, [.025, .975]).tolist() for metric in (overall_delta, worst_delta)]


def write_report(path, result_path, scores_path, result, splits):
    test, validation = result["test"], result["validation"]
    rate, passed_guard = choose_rate(validation)
    if (rate, passed_guard) != (result["selection"]["rate"], result["selection"]["passed_validation_overall_guard"]):
        raise ValueError("The recorded rate cannot be reproduced from validation alone.")
    baseline, selected = test["baseline"], test["colab-judge-validation-selected"]
    fixed = test["colab-judge-fixed-score-ge-3"]
    random = [test[f"matched-random-{seed}"] for seed in SEEDS]
    metrics = ("overall_pct", "worst_group_pct")
    random_mean = [np.mean([row[key] for row in random]) for key in metrics]
    if any(row["ablated_vectors"] != selected["ablated_vectors"] for row in random):
        raise ValueError("A random arm changed the total number of ablated vectors.")
    scores = load_json(scores_path)
    hist = Counter(row["score"] for row in scores["rows"])
    if fixed["ablated_vectors"] != sum(hist[score] for score in (3, 4, 5)):
        raise ValueError("Fixed cutoff does not match the imported scores.")
    fmt = lambda x: f"{x:.2f}".replace(".", ",")
    signed = lambda x: f"{x:+.2f}".replace(".", ",")
    thousands = lambda x: f"{x:,}".replace(",", ".")

    lines = ["# Waterbirds Table 3 với Qwen trên Colab", "",
             f"- Commit `{result['config']['commit'][:7]}` và judge `{scores['judge']['model']}`.",
             f"- Checkpoint judge `{scores['judge']['revision']}`. GPU Colab `{scores['runtimes'][0]['gpu']}`. "
             f"GPU đánh giá local `{result['config']['gpu']}`.",
             f"- Đủ **{thousands(sum(hist.values()))}** điểm. Phân bố từ mức 1 đến 5 là "
             f"**{' / '.join(thousands(hist[k]) for k in range(1, 6))}**.", "",
             f"Trên {thousands(baseline['n'])} ảnh test, tỷ lệ chọn trên validation đạt "
             f"**{fmt(selected['overall_pct'])}% overall / {fmt(selected['worst_group_pct'])}% worst-group**, "
             f"so với baseline **{fmt(baseline['overall_pct'])}% / {fmt(baseline['worst_group_pct'])}%**.", "",
             "## Chọn cấu hình trên validation", "",
             "| Nhánh | Số vector bỏ | Overall (%) | Worst-group (%) |", "|---|---:|---:|---:|"]
    for name, row in validation.items():
        lines.append(f"| {name} | {row.get('ablated_vectors', 0)} | {fmt(row['overall_pct'])} | {fmt(row['worst_group_pct'])} |")
    choice = ("Đạt điều kiện overall giảm tối đa 0,5 điểm %." if passed_guard else
              "Các ứng viên không đạt điều kiện overall. Dùng mức 10% định trước cho phép đo thăm dò.")
    lines += ["", f"Tỷ lệ khóa trước khi đọc test là **{100 * rate:g}%**. {choice}", "", "## Kết quả test", "",
              "| Nhánh | Số vector bỏ | Overall (%) | Worst-group (%) | Δ overall (điểm %) | Δ worst-group (điểm %) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, row in test.items():
        delta = [row[key] - baseline[key] for key in metrics]
        lines.append(f"| {name} | {row.get('ablated_vectors', 0)} | {fmt(row['overall_pct'])} | "
                     f"{fmt(row['worst_group_pct'])} | {signed(delta[0])} | {signed(delta[1])} |")
    lines += [f"| Mean của 5 seed random | {selected['ablated_vectors']} | {fmt(random_mean[0])} | {fmt(random_mean[1])} | "
              f"{signed(random_mean[0]-baseline[metrics[0]])} | {signed(random_mean[1]-baseline[metrics[1]])} |",
              "", "## Accuracy theo nhóm test", "",
              "| Chim và nền | Số ảnh | Baseline (%) | Qwen chọn trên val (%) | Qwen `≥3` (%) |",
              "|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        key = str(group)
        bird = ("Landbird", "Waterbird")[group[0]]
        place = ("nền cạn", "nền nước")[group[1]]
        accuracies = " | ".join(fmt(row["group_accuracy_pct"][key]) for row in (baseline, selected, fixed))
        lines.append(f"| {bird}, {place} | {baseline['group_counts'][key]} | {accuracies} |")
    lines += ["", "## Độ bất định và đối chiếu với paper", ""]
    for label, row in (("Qwen chọn trên validation", selected), ("Qwen với ngưỡng điểm ≥3", fixed)):
        ci = paired_ci(baseline, row, splits["test"])
        intervals = [f"từ {signed(lo)} đến {signed(hi)}" for lo, hi in ci]
        lines.append(f"- **{label}** có CI 95% của chênh lệch overall {intervals[0]} và "
                     f"worst-group {intervals[1]} điểm %. Dùng 20.000 bootstrap ghép cặp theo bốn nhóm.")
    better = sum(selected["worst_group_pct"] > row["worst_group_pct"] for row in random)
    random_worst = [row["worst_group_pct"] for row in random]
    lines += [f"- Nhánh chọn trên validation có worst-group cao hơn **{better}/5** seed random, với chênh lệch "
              f"**{signed(selected['worst_group_pct'] - random_mean[1])} điểm %** so với mean random. "
              f"Worst-group của năm seed trải từ {fmt(min(random_worst))}% đến {fmt(max(random_worst))}%.",
              "- Table 3 của paper báo **73,5% overall / 47,9% worst-group** cho baseline và "
              "**82,7% / 70,6%** cho SITH. Lần đo này dùng Qwen và các mask đối chứng local. "
              "Nhánh bỏ cả head dựa trên điểm Qwen. [Bản PDF](../../paper/Gentile_From_Weights_to_CVPR_2026.pdf)",
              "", f"[Kết quả chi tiết và dự đoán]({result_path.relative_to(ROOT).as_posix()}) · "
              f"[Điểm Colab]({scores_path.relative_to(ROOT).as_posix()})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    result_path, scores_path = args.result.resolve(), args.scores.resolve()
    result = load_json(result_path)
    if result["status"] != "completed" or result["config"]["scores_sha256"] != sha256(scores_path):
        raise ValueError("Run incomplete or mismatched judge scores.")
    meta = DATA_ROOT / "waterbird_complete95_forest2water2/metadata.csv"
    if sha256(meta) != result["config"]["metadata_sha256"]:
        raise ValueError("Dataset metadata changed after the run.")
    splits = read_metadata(meta)
    check_metrics(result, splits)
    if set(result["validation"]) != {"baseline", *(f"rate-{rate:g}" for rate in RATES)}:
        raise ValueError("The validation grid is incomplete.")
    if len(result["test"]) != 9:
        raise ValueError("A test branch is missing.")
    report = ROOT / "TABLE3-QWEN.md"
    write_report(report, result_path, scores_path, result, splits)
    print(report)


if __name__ == "__main__":
    main()
