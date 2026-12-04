# Reproduce the reported measurements

Start with [the Windows run guide](../HUONG-DAN-CHAY.md) and [data setup](../DATA.md). Each paper item below has its protocol, exact step selectors, output path and paper reference. Local measurements and controls are documented per item. The original code and attribution are recorded in [source-provenance.json](source-provenance.json).

```powershell
uv run --no-sync python reproduction/run.py table-05 --list
uv run --no-sync python reproduction/run.py table-05 --step flowers
uv run --no-sync python reproduction/compare.py table-05 'results/manual/tables/table-05/table5-repo-codes-flowers.json' --native
```

Use an extracted archive's `measurements.csv` for comparison without rerunning inference. The schema is `case,metric,unit,variant,local,n,relation`. The comparator also reads native outputs for the listed paper items. For a Figure 9 run pass the directory containing all four layers of `fidelity-*.json`. For Figures 6 and 8 use the judge summary from the same protocol. Figure 5 accepts `figure5-examples.json`. Figure 7 accepts the verified JSON from the adaptation evaluation. Positive differences denote local minus author. Chart values are estimates from the paper PDF. Treat results from a different protocol or judge as descriptive comparisons.

## Run from this checkout

Run the following at the root of the project after preparing the inputs in [DATA.md](../DATA.md).

```powershell
uv sync --locked --python 3.12 --no-dev --group reproduction
uv run --no-sync python reproduction/run.py environment --mode smoke --run-id cpu-check
uv run --no-sync python reproduction/run.py figure-04 --mode smoke --run-id cuda-check
uv run --no-sync python reproduction/run.py --all --mode full --check
uv run --no-sync python reproduction/run.py --all --mode full --run-id experiment-01
```

Choose a single item by passing its ID instead of --all, for example figure-04. The run manifest records the outputs and logs for each stage. --data-dir, --paper-pdf and --cache-dir override the defaults. A local copy of the exact published PDF can be used in data/paper.pdf. The current workspace also retains the recorded PDF under reports/paper/.

Full mode automatically connects measurements and does not load the archived comparisons as substitutes. Read the manifest for waiting stages. Transfer the generated input to the linked notebook and return the matching artifact to the stated inbox path, then repeat the command with --resume. CUDA workloads run sequentially. If a stage has a new input or its output no longer matches, the runner preserves the previous output under superseded/ and reruns that stage.

## Notebook modules

| Module | Notebook workflow |
| --- | --- |
| [Fidelity](modules/fidelity/README.md) | Coherence pilot and related sparse-code inputs. |
| [Waterbirds](modules/waterbirds/README.md) | Background scoring, validation threshold and held-out test. |
| [Adaptation](modules/adaptation/README.md) | Flowers LoRA, Flowers/Pets adaptation and CUB. |
| [Judging](modules/judging/README.md) | Combined scoring and blinded retry for Figures 6 and 8. |

Table 4 ViSU remains outside the published scope. Keep the author evaluator commands in the [Windows guide](../HUONG-DAN-CHAY.md) for direct execution.

## Paper items

The measurement count is the number of comparison rows in the archive. It can include multiple metrics per condition.

| Paper item | Reproduction | Measurement rows |
| --- | --- | ---: |
| [Figure 3](figures/figure-03/README.md) | Fidelity and interpretability | 40 |
| [Figure 4](figures/figure-04/README.md) | Accuracy after layer-23 reconstruction | 88 |
| [Figure 5](figures/figure-05/README.md) | Grounding case studies | 5 |
| [Figure 6](figures/figure-06/README.md) | Grounding judge scores | 12 |
| [Figure 7](figures/figure-07/README.md) | Spectral direction alignment after adaptation | 16 |
| [Figure 8](figures/figure-08/README.md) | Domain alignment after adaptation | 6 |
| [Figure 9](figures/figure-09/README.md) | Vocabulary fidelity | 48 |
| [Figure 10](figures/figure-10/README.md) | Right singular vector fidelity and interpretability | 96 |
| [Figure 11](figures/figure-11/README.md) | Left singular vector fidelity and interpretability | 40 |
| [Table 2](tables/table-02/README.md) | Top concepts and weights | 80 |
| [Table 3](tables/table-03/README.md) | Waterbirds background suppression | 14 |
| [Table 5](tables/table-05/README.md) | Zero-shot classification editing | 8 |
| [Table 7](tables/table-07/README.md) | Supplement concept and coefficient examples | 100 |
| [Table 8](tables/table-08/README.md) | Supplement concept and coefficient examples | 100 |
| [Table 9](tables/table-09/README.md) | Supplement concept and coefficient examples | 98 |
| [Table 10](tables/table-10/README.md) | Supplement concept and coefficient examples | 98 |
| [Table 11](tables/table-11/README.md) | Supplement concept and coefficient examples | 98 |
| [Table 12](tables/table-12/README.md) | Supplement concept and coefficient examples | 96 |
| [Table 13](tables/table-13/README.md) | Supplement examples on vit-b-32 | 10 |
| [Table 14](tables/table-14/README.md) | Supplement examples on vit-h-14 | 10 |
| [Table 15](tables/table-15/README.md) | Supplement examples on vit-h-14 | 10 |
| [Table 16](tables/table-16/README.md) | Supplement examples on vit-h-14 | 10 |
| [Table 17](tables/table-17/README.md) | Supplement examples on vit-h-14 | 10 |
| [Table 18](tables/table-18/README.md) | Supplement examples on mobileclip2-l-14 | 10 |
| [Table 19](tables/table-19/README.md) | Supplement examples on mobileclip2-l-14 | 10 |
| [Table 20](tables/table-20/README.md) | Supplement examples on mobileclip2-l-14 | 10 |
