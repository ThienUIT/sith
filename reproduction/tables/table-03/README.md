# Table 3 — Waterbirds background suppression

Report overall, worst-group and the four groups. Qwen uses validation-selected 10% and five matched random seeds. Exact GPT-5-mini scores are unavailable.

Prepare Waterbirds official validation/test metadata and images. Qwen needs paired packet and score files.. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py table-03 --list
uv run --no-sync python reproduction/run.py table-03 --step baseline
```

The default output is `results/manual/tables/table-03/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py table-03 "results/extracted/tables/table-03/measurements.csv"
```

[waterbirds notebooks and workflow](../../modules/waterbirds/README.md)
