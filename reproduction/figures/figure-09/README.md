# Figure 9 — Vocabulary fidelity

Compare cosine and judge scores separately. Qwen on 12 vectors per configuration is an alternate judge. The local solver requires building the included DLL.

Prepare conceptnet, efros, laion, wordnet text/embeddings, image mean and OpenCLIP checkpoint. See the [input guide](../../../DATA.md).

From the repo root, list the recorded steps and select a step from that list.

```powershell
uv run --no-sync python reproduction/run.py figure-09 --list
uv run --no-sync python reproduction/run.py figure-09 --step conceptnet
```

The default output is `results/manual/figures/figure-09/`. Use `--run-dir` for a different directory. The [protocol](protocol.json) records the original configuration and source artifacts. The [reference](paper-reference.csv) lists the author's values and metrics available for comparison.

After extracting the results ZIP, pass its `measurements.csv` for this item to the comparison command. The same command accepts newly generated measurements in that format or supported runner output as described in the [reproduction guide](../../README.md).

```powershell
uv run --no-sync python reproduction/compare.py figure-09 "results/extracted/figures/figure-09/measurements.csv"
```
