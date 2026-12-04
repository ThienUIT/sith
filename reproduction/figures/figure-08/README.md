# Figure 8 — Domain alignment after adaptation

Completed alternate Qwen2.5-1.5B scoring has 3,072 items. The Qwen2.5-3B retry is an 18-item pilot. Judge percentages are descriptive across protocols.

Prepare Six verified adaptation exports, generated blind packet and judge score ZIP. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-08 --list
uv run --no-sync python reproduction/run.py figure-08 --step evaluate-checkpoint
```

The default output is `results/manual/figures/figure-08/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-08 "results/extracted/figures/figure-08/measurements.csv"
```

[adaptation notebooks and workflow](../../modules/adaptation/README.md) ? [judging notebooks and workflow](../../modules/judging/README.md)
