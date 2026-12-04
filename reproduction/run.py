"""Run the recorded SITH reproduction workflows."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common.environment import REPRO, ROOT, runner_environment
from common.inputs import Inputs
from common.plan import plan
from common.workflow import Workflow, order_stages, run_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item", nargs="?", help="Paper item, for example table-05 or figure-04")
    parser.add_argument("--step", help="A step from the item's configuration")
    parser.add_argument("--run-dir", type=Path, help="Output directory for this item")
    parser.add_argument("--list", action="store_true", help="List steps and exact commands")
    parser.add_argument("--all", action="store_true", help="Select all registered Table/Figure items and extensions")
    parser.add_argument("--mode", choices=("full", "smoke"), help="Run dependency-aware measurements or a smoke workflow")
    parser.add_argument("--run-id", help="Name of this run under results/")
    parser.add_argument("--resume", action="store_true", help="Reuse verified stages from the same run")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--paper-pdf", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="Print the dependency plan and validate registered input paths")
    args, extra = parser.parse_known_args()
    inputs = Inputs(args.data_dir, args.paper_pdf, args.cache_dir)
    if args.mode is not None:
        if args.step or extra or args.list:
            parser.error("--mode cannot be combined with --step, --list or extra runner arguments")
        if bool(args.item) == args.all:
            parser.error("select one item or --all")
        config = plan(args.mode)
        items = list(config["items"]) if args.all else [args.item]
        if args.all and args.mode == "full":
            # Export the training bundle before the longer local GPU stages.
            items.remove("figure-07")
            items.insert(0, "figure-07")
        if args.item and args.item not in config["items"]:
            parser.error(f"item unavailable in {args.mode} mode: {args.item}")
        try:
            if args.check:
                return check_workflow(config, items, inputs)
            if not (args.run_id or args.run_dir):
                parser.error("provide --run-id or --run-dir")
            output = args.run_dir or run_directory(ROOT / "results", args.run_id)
            workflow = Workflow(output, inputs, config, args.mode, args.resume)
            return workflow.execute(items)
        except (ValueError, OSError) as error:
            parser.exit(2, f"{error}\n")
    if args.all or args.resume or args.run_id or args.check:
        parser.error("choose --mode full or --mode smoke for workflow execution")
    catalog = json.loads((REPRO / "catalog.json").read_text(encoding="utf-8"))
    if args.item not in catalog:
        parser.error(f"unknown item {args.item!r}")
    item = REPRO / catalog[args.item]
    config = json.loads((item / "protocol.json").read_text(encoding="utf-8"))
    steps = config["steps"]
    if args.list:
        for name, command in steps.items():
            print(f"{name}: python {subprocess.list2cmdline(command)}")
        return
    if not args.step or args.step not in steps:
        parser.error(f"choose --step from: {', '.join(steps)}")
    if extra and extra[0] != "--":
        parser.error("place additional runner arguments after --")
    run_dir = (args.run_dir or ROOT / "results/manual" / catalog[args.item]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [word.replace("{run}", str(run_dir)) for word in steps[args.step]]
    print(f"Output: {run_dir}", flush=True)
    return subprocess.run([sys.executable, "-B", *command, *extra[1:]], cwd=ROOT,
                          env=runner_environment(run_dir, **inputs.environment())).returncode


def check_workflow(config, items, inputs):
    steps = order_stages(config["stages"], [step for item in items for step in config["items"][item]])
    asset_ids = dict.fromkeys(asset for step in steps for asset in config["stages"][step].get("inputs", []))
    for step in steps:
        info = config["stages"][step]
        print(f"{step}: {', '.join(info.get('after', [])) or 'ready after input checks'}")
        if "handoff" in info:
            print(f"  {info['handoff']}")
    _, missing = inputs.verify(asset_ids)
    for message in missing:
        print(message, file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
