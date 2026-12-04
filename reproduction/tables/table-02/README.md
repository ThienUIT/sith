# Table 2 — Top concepts and weights

Compare concept and weight by rank. Preserve the L21 H11 SV3 indexing discrepancy.

Prepare ConceptNet text and four right-vector K=5 decompositions. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py table-02 --list
uv run --no-sync python reproduction/run.py table-02 --step compare-codes
```

The default output is `results/manual/tables/table-02/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py table-02 "results/extracted/tables/table-02/measurements.csv"
```
