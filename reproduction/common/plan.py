"""Register the stages used by the published SITH reproduction protocols."""

import os
from pathlib import Path

from common.environment import REPRO
from common.workflow import read

MOD = "reproduction/modules/"
COMMON = "reproduction/common/"
WORK = "{work}/"
HYBRID = WORK + "hybrid/"
INBOX = "{inbox}/"
FRESH = WORK + "fresh-codes/"
MODEL = "{data}/models/ViT-L-14/laion2b_s32b_b82k/"
CAPTURED = ("conceptnet", "clip-assets", "author-codes")
JOBS = ("flowers-lora", "flowers-full-vo", "pets-lora", "pets-full-vo", "cub-lora", "cub-full-vo")


def plan(mode):
    if mode == "smoke":
        fidelity = (
            COMMON + "offline_run.py", "entry-point", MOD + "fidelity/fidelity_grid.py",
            "--layer", "23", "--method", "topk", "--sparsity", "5",
            "--dictionary-limit", "256", "--batch-size", "8", "--solver", "repo",
        )
        reconstruction = (
            COMMON + "offline_run.py", "entry-point", MOD + "reconstruction/reconstruct_layer.py",
            "flowers", "--max-samples", "8", "--batch-size", "4", "--partial-grid",
        )
        return {
            "items": {"environment": ["comp"], "figure-04": ["smoke-reconstruction"]},
            "stages": {
                "comp": {"command": [COMMON + "smoke.py", WORK + "comp.json"], "outputs": [WORK + "comp.json"]},
                "smoke-fidelity": {
                    "command": list(fidelity), "gpu": True, "inputs": list(CAPTURED[:2]), "after": ["comp"],
                    "outputs": [WORK + "fidelity-conceptnet-23-right-topk.json",
                                FRESH + "layer-23_right_foldln_conceptnet_topk_sparsity-5-reconstructed.pt",
                                FRESH + "layer-23_right_foldln_conceptnet_topk_sparsity-5.pt"],
                },
                "smoke-reconstruction": {
                    "command": list(reconstruction), "gpu": True, "inputs": ["flowers"],
                    "after": ["smoke-fidelity"], "outputs": [WORK + "figure4-flowers-smoke-8.json"],
                },
            },
        }
    catalog = read(REPRO / "catalog.json")
    stages = {}
    items = {item: [] for item in catalog}

    def stage(name, command, outputs, *, after=(), inputs=(), requires=(), gpu=False, env=None, handoff=None):
        stages[name] = {
            "command": list(command), "outputs": list(outputs), "after": list(after), "inputs": list(inputs),
            "requires": list(requires), "gpu": gpu, "env": env or {},
        }
        if handoff:
            stages[name]["handoff"] = handoff
        return name

    def display(item, sources, after, kind="native"):
        filename = WORK + f"comparisons/{item}.csv"
        return stage(f"compare-{item}", (COMMON + "report.py", item, filename, kind, *sources), (filename,), after=after)

    suffix = ".dll" if os.name == "nt" else ".so"
    solver = WORK + "solver/coordinate_descent" + suffix
    stage("native-solver", (MOD + "fidelity/build_nnls.py", solver), (solver,))

    grids = {}
    for dictionary in ("conceptnet", "wordnet", "laion", "efros"):
        for layer in (20, 21, 22, 23):
            for side in (("right", "left") if layer in (22, 23) and dictionary == "conceptnet" else ("right",)):
                methods = ["topk", "omp", "comp-0.3"]
                if dictionary == "conceptnet" and (layer != 22 or side == "right"):
                    methods.append("comp-0.4")
                if layer == 23 and dictionary == "conceptnet":
                    methods.append("comp-0.2")
                grid = f"fidelity-{dictionary}-{layer}-{side}"
                grids[dictionary, layer, side] = grid
                legacy = "repo" if dictionary == "conceptnet" and layer == 23 and side == "right" else "local"
                summaries = [WORK + f"{grid}-{method}.json" for method in methods]
                codes = [FRESH + f"layer-{layer}_{side}_foldln_{dictionary}_{method}_sparsity-{k}{tail}.pt"
                         for method in methods for k in (5, 10, 20, 50) for tail in ("", "-reconstructed")]
                stage(grid, (COMMON + "offline_run.py", "entry-point", MOD + "fidelity/fidelity_grid.py",
                             "--dictionary", dictionary, "--layer", str(layer), "--side", side,
                             "--method", *methods, "--solver", legacy, "--batch-size", "32"),
                      (*summaries, *codes), after=() if legacy == "repo" else ("native-solver",),
                      env={"SITH_NNLS_LIBRARY": solver}, gpu=True,
                      inputs=CAPTURED[:2] if dictionary == "conceptnet" else (*CAPTURED[:2], "dictionaries"))
    right23 = grids["conceptnet", 23, "right"]
    right_layers = [grids["conceptnet", layer, "right"] for layer in (20, 21, 22)]
    left23 = grids["conceptnet", 23, "left"]
    all_fidelity = list(grids.values())
    judge_fidelity = [right23, *right_layers, left23]
    stage("fidelity-index", (COMMON + "compare_results.py", "figures"),
          (WORK + "figure-comparison.csv", WORK + "figure-coverage.csv"), after=judge_fidelity)

    measured = []
    for dataset in ("flowers", "pets", "cars", "imagenet"):
        name = f"reconstruction-{dataset}"
        result = WORK + f"figure4-{dataset}.json"
        stage(name, (COMMON + "offline_run.py", "entry-point", MOD + "reconstruction/reconstruct_layer.py", dataset),
              (result,), after=[right23], inputs=[dataset, *CAPTURED[:2]], gpu=True)
        measured.append((name, result))
    items["figure-04"].append(display("figure-04", [path for _, path in measured], [name for name, _ in measured]))

    stage("table02-descriptors", (COMMON + "compare_results.py", "codes"), (WORK + "table2-comparison.csv",),
          inputs=("conceptnet", "author-codes"), after=[right23, *right_layers])
    items["table-02"].append(display("table-02", [WORK + "table2-comparison.csv"], ["table02-descriptors"]))
    stage("supplement-vectors", (MOD + "appendix/supplement_concepts.py",), (WORK + "supplement-concepts-comparison.csv",),
          inputs=("conceptnet", "paper"),
          after=[grids["conceptnet", layer, side] for layer in (22, 23) for side in ("left", "right")])
    for table in range(7, 13):
        item = f"table-{table:02}"
        items[item].append(display(item, [WORK + "supplement-concepts-comparison.csv"], ["supplement-vectors"]))
    for model, numbers in (("vit-b-32", [13]), ("vit-h-14", range(14, 18)), ("mobileclip2-l-14", range(18, 21))):
        target = HYBRID + f"appendix-architectures/{model}/results.json"
        stage(model, (MOD + "appendix/appendix_architectures_local.py", model), (target,),
              inputs=("cc12m", "paper", "conceptnet"), gpu=True)
        for number in numbers:
            item = f"table-{number:02}"
            items[item].append(display(item, [target], [model]))

    stage("waterbirds-baseline", (COMMON + "offline_run.py", "waterbirds"), (WORK + "table3-baseline.json",),
          inputs=("waterbirds",), gpu=True)
    stage("waterbirds-textspan", (MOD + "waterbirds/waterbirds_textspan.py",), (WORK + "table3-textspan-zero-ablation.json",),
          inputs=("waterbirds", "conceptnet"), gpu=True)
    stage("waterbirds-packet", (MOD + "waterbirds/waterbirds_packet.py", "export"), (HYBRID + "waterbirds-packet.json",),
          inputs=("conceptnet",), after=[*right_layers, right23])
    water_scores = INBOX + "waterbirds-scores.json"
    stage("waterbirds-judge", (MOD + "waterbirds/waterbirds_local.py", "--scores", water_scores,
                               "--output", HYBRID + "waterbirds-local.json"), (HYBRID + "waterbirds-local.json",),
          inputs=("waterbirds",), gpu=True, after=["waterbirds-packet"], requires=[water_scores],
          handoff="Run modules/waterbirds/notebooks/SITH-Waterbirds-Colab.ipynb with hybrid/waterbirds-packet.json. "
                  "Put its score JSON in inbox/waterbirds-scores.json.")
    items["table-03"].append(display("table-03",
        [WORK + "table3-baseline.json", WORK + "table3-textspan-zero-ablation.json", HYBRID + "waterbirds-local.json"],
        ["waterbirds-baseline", "waterbirds-textspan", "waterbirds-judge"]))

    measured = []
    for dataset in ("flowers", "aircraft", "textures"):
        result = WORK + f"table5-repo-codes-{dataset}.json"
        stage(f"classification-{dataset}", (COMMON + "offline_run.py", "classification", dataset, "--batch-size", "8"),
              (result,), inputs=(dataset, *CAPTURED), gpu=True)
        control = WORK + f"random-{dataset}.json"
        stage(f"random-{dataset}", (MOD + "classification/table5_random.py", dataset, "--output", control),
              (control,), inputs=(dataset, *CAPTURED), gpu=True, after=[f"classification-{dataset}"])
        measured.extend(((f"classification-{dataset}", result), (f"random-{dataset}", control)))
    items["table-05"].append(display("table-05", [path for _, path in measured], [name for name, _ in measured]))

    head_norm = WORK + "sith-head-norm/"
    options = ("aircraft", "flowers", "textures", "cars")
    stage("normalize-heads", (MOD + "classification/head_norm_experiment.py", *options),
          (head_norm + "protocol.json", *(head_norm + dataset + "-predictions.csv" for dataset in options)),
          inputs=(*options, *CAPTURED), gpu=True)
    stage("normalize-report", (MOD + "classification/head_norm_analysis.py",),
          (head_norm + "accuracy.csv", head_norm + "paired-comparisons.csv", head_norm + "paired-comparisons.png"),
          after=["normalize-heads"])
    items["head-normalization"] = ["normalize-report"]
    edit = WORK + "sith-classification-editing/"
    stage("classification-editing", (MOD + "classification/classification_editing.py",),
          (edit + "accuracy.csv", edit + "paired-comparisons.csv", edit + "selected-before-test.json",
           edit + "protocol.json", edit + "aircraft-val-predictions.csv",
           *(edit + name + "-test-predictions.csv" for name in ("aircraft", "flowers", "dtd", "pets"))),
          after=["normalize-heads"], inputs=("aircraft", "flowers", "textures", "pets", *CAPTURED), gpu=True)
    items["classification-editing"] = ["classification-editing"]
    layer = WORK + "sith-layer-editing/"
    stage("single-layer-editing", (MOD + "classification/layer_classification_editing.py",),
          (layer + "test-accuracy.csv", layer + "paired-test.csv", layer + "selected-before-test.json"),
          after=["classification-editing"], inputs=("aircraft", "flowers", "textures", *CAPTURED), gpu=True)
    items["single-layer-editing"] = ["single-layer-editing"]

    cc12m = HYBRID + "cc12m-grounding/"
    stage("grounding-gallery", (MOD + "grounding/grounding_cc12m.py",),
          (cc12m + "manifest.json", cc12m + "judge-packet.json", cc12m + "judge-key.json",
           cc12m + "figure6-judge-input.zip", cc12m + "retrieval.json"),
          inputs=("cc12m", "dictionaries", *CAPTURED[:2]),
          after=[*right_layers, right23, grids["conceptnet", 22, "left"], left23], gpu=True)
    stage("figure05-cases", (MOD + "grounding/grounding_cc12m.py", "--figure5-only"),
          (cc12m + "figure5-examples.json", *(cc12m + f"figure5-L{layer}-H{head}-SV{rank}.png"
            for layer, head, rank in ((23, 8, 0), (22, 7, 0), (21, 11, 3), (20, 4, 0), (21, 11, 2)))),
          inputs=("cc12m", "conceptnet"), after=["grounding-gallery"], gpu=True)
    items["figure-05"].append(display("figure-05", [cc12m + "figure5-examples.json"], ["figure05-cases"]))

    bundle = WORK + "adaptation-source.zip"
    stage("adaptation-source", (MOD + "adaptation/bundle.py", "create", bundle),
          (bundle, bundle + ".json"), inputs=("flowers", "pets", "cub"))
    checkpoints = []
    for job in JOBS:
        verified = HYBRID + f"runs/{job}-full-seed11-verified.json"
        received = INBOX + f"{job}.zip"
        deps = ["adaptation-source"]
        if job.endswith("full-vo"):
            deps.append("adaptation-" + job.removesuffix("full-vo") + "lora")
        stage("adaptation-" + job, (MOD + "adaptation/bundle.py", "evaluate", job, received, bundle, "{work}"),
              (verified, verified.replace("-verified.json", "-blind.json")), after=deps,
              inputs=(*CAPTURED[:2], "flowers", "pets", "cub"), gpu=True, requires=[received],
              handoff=f"Upload work/adaptation-source.zip and its JSON to the adaptation notebook for {job}. "
                      f"Put the export in inbox/{job}.zip.")
        checkpoints.append(("adaptation-" + job, verified))
    items["figure-07"].append(display("figure-07", [path for _, path in checkpoints], [name for name, _ in checkpoints]))

    stage("figure08-packet", (MOD + "adaptation/figure8_packet.py",),
          (HYBRID + "figure8-judge-input.json", HYBRID + "figure8-judge-key.json"), after=[name for name, _ in checkpoints])
    stage("coherence-pilot", (MOD + "fidelity/coherence_packet.py", "export"),
          (HYBRID + "coherence-packet.json", HYBRID + "coherence-key.json"), after=[right23], inputs=["conceptnet"])
    pilot = INBOX + "coherence-pilot-scores.json"
    stage("coherence-grid", (MOD + "fidelity/coherence_local.py",),
          (HYBRID + "local-completion/coherence-grid.csv", HYBRID + "local-completion/coherence-pilot.csv",
           HYBRID + "local-completion/coherence-vectors.pt", HYBRID + "local-completion/coherence-summary.json"),
          after=["coherence-pilot", "fidelity-index"], inputs=CAPTURED[:2],
          env={"SITH_PILOT_SCORES": pilot}, requires=[pilot],
          handoff="Run the coherence notebook with work/hybrid/coherence-packet.json and return inbox/coherence-pilot-scores.json.")
    stage("joint-judge-packet", (MOD + "judging/judge_round.py", "prepare"),
          (HYBRID + "SITH-Judge-Inputs.zip", HYBRID + "coherence-remaining-packet.json", HYBRID + "coherence-remaining-key.json"),
          after=["coherence-grid", "grounding-gallery", "figure08-packet"], env={"SITH_PILOT_SCORES": pilot})
    verified_scores = HYBRID + "local-completion/judge-round-summary.json"
    joint_scores = INBOX + "SITH-Judge-Scores.zip"
    stage("joint-judge-scores", (MOD + "judging/judge_round.py", "summarize", joint_scores), (verified_scores,),
          after=["joint-judge-packet"], env={"SITH_PILOT_SCORES": pilot}, requires=[joint_scores],
          handoff="Run the joint judge notebook with work/hybrid/SITH-Judge-Inputs.zip. Return inbox/SITH-Judge-Scores.zip.")
    for item in ("figure-06", "figure-08"):
        items[item].append(display(item, [verified_scores], ["joint-judge-scores"]))
    items["figure-09"].append(display("figure-09", [WORK], all_fidelity))
    for item, grid_ids in (("figure-03", [right23]), ("figure-10", right_layers), ("figure-11", [left23])):
        files = [WORK + f"{grid}-*.json" for grid in grid_ids]
        items[item].append(display(item, [*files, verified_scores], [*grid_ids, "joint-judge-scores"]))
    return {"items": items, "stages": stages}
