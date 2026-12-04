# Table 5 — Zero-shot classification editing

Compare top-1 on identical test examples within each dataset. Report the Aircraft decrease and keep the local permutation control distinguishable from the author's Random.

Prepare Flowers 102 test, FGVC-Aircraft variant test and DTD test, ConceptNet and four right-vector K=5 decompositions. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py table-05 --list
uv run --no-sync python reproduction/run.py table-05 --step flowers
```

The default output is `results/manual/tables/table-05/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py table-05 "results/extracted/tables/table-05/measurements.csv"
```
