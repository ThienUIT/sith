# Figure 5 — Grounding case studies

Compare top concept names in four paper examples. Gallery is 4,017 images. The adjacent-rank diagnostic is a separate case.

Prepare CC12M shard and ConceptNet codes. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-05 --list
uv run --no-sync python reproduction/run.py figure-05 --step gallery
```

The default output is `results/manual/figures/figure-05/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-05 "results/extracted/figures/figure-05/measurements.csv"
```
