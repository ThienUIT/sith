"""Aggregate native runner outputs into one comparison CSV per paper item."""

import csv
import glob
import json
import sys
from pathlib import Path

from common.environment import REPRO
from compare import FIELDS, compare, metric, native_rows, rows


def waterbirds(data):
    if data["status"] != "completed":
        raise ValueError("Waterbirds judge run is incomplete")
    for arm, result in data["test"].items():
        if result["n"] != 5794:
            raise ValueError(f"Unexpected Waterbirds cohort for {arm}")
        for name in ("overall", "worst_group"):
            yield metric("test", name, "%", arm, result[f"{name}_pct"], result["n"], "alternate judge")


def control_rows(data):
    for arm, record in data["metrics"].items():
        value = record["accuracy_pct"]
        yield metric(data["dataset"], "top1", "%", arm, value, data["n"], "local matched control")


def measured(item, source):
    if source.name == "waterbirds-local.json":
        yield from waterbirds(json.loads(source.read_text(encoding="utf-8")))
    elif item == "table-05" and source.name.startswith("random-"):
        yield from control_rows(json.loads(source.read_text(encoding="utf-8")))
    else:
        yield from native_rows(item, source)


def main():
    item, output, kind, *patterns = sys.argv[1:]
    if kind != "native":
        raise ValueError(f"Unsupported comparison input: {kind}")
    catalog = json.loads((REPRO / "catalog.json").read_text(encoding="utf-8"))
    reference = rows(REPRO / catalog[item] / "paper-reference.csv")
    paths = [Path(match) for pattern in patterns for match in sorted(glob.glob(pattern))]
    native = [record for path in paths for record in measured(item, path)]
    if not native:
        raise ValueError(f"No measurements for {item}")
    if item == "figure-04":
        expected = {"flowers": 2463, "pets": 3669, "cars": 8041, "imagenet": 50000}
        actual = {row["case"].split("/")[0]: row["n"] for row in native}
        if actual != expected:
            raise ValueError(f"Incorrect Figure 4 coverage: {actual}")
    if item == "figure-07" and sum(row["n"] == 64 for row in native) != 6:
        raise ValueError("Figure 7 requires six verified checkpoints")
    if item == "figure-08" and sum(row["n"] for row in native) != 3072:
        raise ValueError("Figure 8 requires 3072 judge results")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(compare(native, reference))
    pending.replace(path)
    print(f"{item}: {len(native)} comparison rows")


if __name__ == "__main__":
    main()
