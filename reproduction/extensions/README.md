# Additional classification editing experiments

These three experiments extend the Table 5 evaluation. The archived reports describe the datasets, results and validation exposure. Use the recorded model and the [input checksums](recorded-inputs.json).

Run from the repo root. Keep the same run directory for the linked stages. The classification-editing stage locks the selected Aircraft validation parameters before evaluating the test splits. The single-layer stage selects the layer on each validation set before running its test split.

```powershell
$env:SITH_RUN_DIR = Join-Path (Get-Location).Path 'results/extensions'
New-Item -ItemType Directory -Force $env:SITH_RUN_DIR | Out-Null
uv run --no-sync python reproduction/modules/classification/head_norm_experiment.py aircraft flowers textures cars
uv run --no-sync python reproduction/modules/classification/head_norm_analysis.py
uv run --no-sync python reproduction/modules/classification/classification_editing.py
uv run --no-sync python reproduction/modules/classification/layer_classification_editing.py
```

For just the input check, pass `--check-inputs` to the head normalization command. The archived protocol and freeze records accompany the result files. Benchmark conclusions come from the archived complete runs. Packaging verification checks the frozen inputs and the release entry points.
