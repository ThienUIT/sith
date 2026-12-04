# Figure 7 — Spectral direction alignment after adaptation

Seed 11. CUB uses 4,794 train, 1,200 validation and 5,794 official test. Six conditions use 64 heads each. Author heatmap values are approximate.

Prepare Flowers 102, Oxford Pets, CUB-200, plus six LoRA/Full V/O checkpoint exports. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-07 --list
uv run --no-sync python reproduction/run.py figure-07 --step evaluate-checkpoint
```

The default output is `results/manual/figures/figure-07/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-07 "results/extracted/figures/figure-07/measurements.csv"
```

[adaptation notebooks and workflow](../../modules/adaptation/README.md)
