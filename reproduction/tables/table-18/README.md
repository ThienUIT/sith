# Table 18 — Supplement examples on mobileclip2-l-14

Architecture checkpoint follows the archived revision. The fixed ConceptNet sample has 32,768 entries. Report overlap and distinguish the 256 calibration and 1,024 retrieval images.

Prepare Author PDF, ConceptNet text, CC12M shard and the pinned OpenCLIP checkpoint. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py table-18 --list
uv run --no-sync python reproduction/run.py table-18 --step examples
```

The default output is `results/manual/tables/table-18/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py table-18 "results/extracted/tables/table-18/measurements.csv"
```
