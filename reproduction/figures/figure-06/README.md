# Figure 6 — Grounding judge scores

Exploratory 96 collages. The Qwen vision pilot failed its controls. The paper and local judge protocols differ.

Prepare CC12M shard, generated collage packet and blinded judge outputs. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-06 --list
uv run --no-sync python reproduction/run.py figure-06 --step gallery
```

The default output is `results/manual/figures/figure-06/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-06 "results/extracted/figures/figure-06/measurements.csv"
```

[judging notebooks and workflow](../../modules/judging/README.md)
