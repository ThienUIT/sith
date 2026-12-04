# Figure 4 — Accuracy after layer-23 reconstruction

Compare top-1 with zero-attention and original-model baselines. Retain folded identity and zero-VO-with-bias controls.

Prepare Flowers, Pets, Cars and gated ImageNet validation, ConceptNet codes from Figure 3. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-04 --list
uv run --no-sync python reproduction/run.py figure-04 --step flowers
```

The default output is `results/manual/figures/figure-04/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-04 "results/extracted/figures/figure-04/measurements.csv"
```
