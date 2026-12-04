"""Run SITH's indexed entry points with a local checkpoint and no socket access."""

from paths import DATA_ROOT
import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path
from paths import REPO, RUN, TOOLS





def configure_offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True

    def block_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
            raise RuntimeError(f"Offline experiment blocked {event}")

    sys.addaudithook(block_network)
    sys.path.insert(0, str(REPO / "src"))

    import open_clip
    import sith
    import torch

    assert Path(sith.__file__).is_relative_to(REPO / "src")
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"open_clip {open_clip.__version__}, GPU {torch.cuda.get_device_name()}")
    print(f"SITH source: {sith.__file__}")


def classification(args):
    import torch
    from unittest.mock import patch

    namespace = runpy.run_path(str(TOOLS / "evaluators/classification/test.py"))
    main = namespace["main"]
    evaluate = namespace["evaluate"]
    observations = []

    def observe(model, loader, device):
        preds = []

        def capture(module, inputs, output):
            preds.append(output.argmax(dim=1).cpu())

        hook = model.register_forward_hook(capture)
        try:
            accuracy = evaluate(model, loader, device)
        finally:
            hook.remove()
        correct = torch.cat(preds) == torch.as_tensor(loader.dataset.labels)
        assert abs(accuracy - correct.double().mean().item()) < 1e-12
        observations.append(correct)
        return accuracy

    main.__globals__["evaluate"] = observe
    options = namespace["get_parser"]().parse_args([
        "--dataset", args.dataset, "--fold-ln", "--filter-dictionary", "--device", "cuda",
        "--batch-size", str(args.batch_size), "--num-workers", "0",
    ])
    print(vars(options), flush=True)
    original_load = torch.load

    def load_codes(path, *load_args, **load_kwargs):
        if isinstance(path, Path) and path.parent.name == "decompositions":
            path = RUN / "fresh-codes" / path.name
        return original_load(path, *load_args, **load_kwargs)

    if args.label == "fresh-codes":
        with patch.object(torch, "load", load_codes):
            main(options)
    else:
        main(options)
    baseline, edited = observations
    result = {
        "dataset": args.dataset, "n": len(baseline),
        "baseline_correct": int(baseline.sum()), "edit_correct": int(edited.sum()),
        "gained": int((~baseline & edited).sum()), "lost": int((baseline & ~edited).sum()),
        "options": vars(options),
    }
    write_result(f"table5-{args.label}-{args.dataset}.json", result)


def waterbirds(args):
    import sith
    import torch
    from sith.datasets import BinaryWaterbirdsDataset
    from sith.prompts.openai import IMAGENET_TEMPLATES
    from torch.utils.data import DataLoader

    source = TOOLS / "evaluators/spurious/test_waterbirds.py"
    namespace = runpy.run_path(str(source))
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    model, _, transform = sith.create_model_and_transforms(
        "ViT-L-14", "laion2b_s32b_b82k", device="cuda",
    )
    dataset = BinaryWaterbirdsDataset(DATA_ROOT, "test", download=False)
    dataset.transform = transform
    loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=True)
    head = sith.create_classification_head(
        model.eval(), dataset.classes, templates=IMAGENET_TEMPLATES, device="cuda",
    )
    metrics = namespace["evaluate"](model.image_encoder, head, loader, dataset, "cuda")
    labels = torch.tensor(dataset.labels)
    places = torch.tensor(dataset.places_labels)
    counts = {str((bird, place)): int(((labels == bird) & (places == place)).sum())
              for bird in range(2) for place in range(2)}
    write_result("table3-baseline.json", {
        "counts": counts, "accuracy_pct": metrics,
        "worst_group_pct": min(metrics[k] for k in counts),
    })


def write_result(name, payload):
    print(json.dumps(payload), flush=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    classification_parser = modes.add_parser("classification")
    classification_parser.add_argument("dataset", choices=("flowers", "aircraft", "textures"))
    classification_parser.add_argument("--batch-size", type=int, default=32)
    classification_parser.add_argument("--label", choices=("repo-codes", "fresh-codes"),
                                       default="repo-codes")
    waterbirds_parser = modes.add_parser("waterbirds")
    waterbirds_parser.add_argument("--batch-size", type=int, default=32)
    modes.add_parser("entry-point").add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    configure_offline()
    print(f"Working directory: {Path.cwd()}", flush=True)
    started = time.monotonic()
    if args.mode == "classification":
        classification(args)
    elif args.mode == "waterbirds":
        waterbirds(args)
    else:
        source, *arguments = args.command
        sys.argv = [source, *arguments]
        runpy.run_path(str(REPO / source), run_name="__main__")
    print(f"Elapsed seconds: {time.monotonic() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
