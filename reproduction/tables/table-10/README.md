# Table 10 — Supplement concept and coefficient examples

The match is for PDF text/coefficient coverage. Image retrieval has a different sample scope.

Prepare Author PDF, ConceptNet text and fresh codes for the specified heads. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py table-10 --list
uv run --no-sync python reproduction/run.py table-10 --step compare-examples
```

The default output is `results/manual/tables/table-10/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py table-10 "results/extracted/tables/table-10/measurements.csv"
```
