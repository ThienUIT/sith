# Shared interpretability and grounding judges

Open the [combined judge notebook](notebooks/SITH-Judge-Round-Colab.ipynb) with a GPU kernel. Its input is work/hybrid/SITH-Judge-Inputs.zip from the same run. Place the output in inbox/SITH-Judge-Scores.zip and resume. The local validator checks the packet hash, judge revision, labels and cohort coverage.

The [recorded retry notebook](notebooks/SITH-Judge-Recheck-Retry-Colab.ipynb) contains the original pilot's hashes. Figure 6's failed controls carry an exploratory label. Figure 8's historical Qwen2.5-3B result covers the pilot. Keep those records distinguishable from the 3,072-item Qwen2.5-1.5B run.

A freshly produced cohort needs independently assigned control labels. In `work/hybrid/cc12m-grounding/figure6-audit-seed107.json`, record `packet_sha256` and `rows` with `id` and `audit_score`. In `work/hybrid/figure8-controls.json`, record `packet_sha256`, `domains` (one ID-to-label map per domain) and the two `critical_pet_ids` that should score 1.

From the repo root, build a notebook and input ZIP with the hashes from that run.

```powershell
$runWork = 'results/experiment-01/work'
$env:SITH_RUN_DIR = (Resolve-Path $runWork).Path
$env:PYTHONPATH = @('reproduction', 'reproduction/common') + @(Get-ChildItem reproduction/modules -Directory | ForEach-Object FullName) -join [IO.Path]::PathSeparator
uv run --no-sync python reproduction/modules/judging/judge_recheck.py prepare --retry
```

Open the generated notebook and upload `SITH-Judge-Recheck-Inputs.zip` from the same `work/hybrid/` folder. Return its pilot ZIP to that folder and run the review.

```powershell
uv run --no-sync python reproduction/run.py figure-06 --step review-retry --run-dir $runWork
```

Full retry mode requires the gate from that pilot. Each pilot that passes gets its own gate entry. Keep the combined notebook's Figure 6 result exploratory.
