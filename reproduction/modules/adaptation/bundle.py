"""Create a current-checkout training bundle and validate returned checkpoint ZIPs."""

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from common.environment import ROOT, runner_environment
from common.inputs import sha256
from common.workflow import source_identity, write
from paths import DATA_ROOT

MODULE = Path(__file__).resolve().parent
TRAINERS = {
    "flowers-lora": "train_flowers_lora.py",
    "flowers-full-vo": "train_flowers_pets.py",
    "pets-lora": "train_flowers_pets.py",
    "pets-full-vo": "train_flowers_pets.py",
    "cub-lora": "train_cub.py",
    "cub-full-vo": "train_cub.py",
}


def create(output):
    identity = source_identity()
    sources = {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "src/sith").rglob("*.py")}
    for trainer in set(TRAINERS.values()):
        path = MODULE / trainer
        sources[path.relative_to(ROOT).as_posix()] = path
    for dataset in ("flowers-102", "oxford-iiit-pet"):
        for name in ("metadata.csv", "split_coop.csv"):
            relative = f"{dataset}/{name}"
            sources[relative] = DATA_ROOT / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        for name, path in sorted(sources.items()):
            archive.write(path, name)
    temporary.replace(output)
    write(Path(str(output) + ".json"), {
        "schema": 1, "source_commit": identity["commit"], "source_identity": identity["sha256"],
        "bundle_sha256": sha256(output),
        "training": {name: sha256(MODULE / name) for name in sorted(set(TRAINERS.values()))},
        "files": {name: sha256(path) for name, path in sorted(sources.items())},
    })
    print(output)


def verified_runner(job, bundle, manifest):
    info = json.loads(Path(str(bundle) + ".json").read_text(encoding="utf-8"))
    trainer = TRAINERS[job]
    for key, value in {
        "source_commit": info["source_commit"], "source_identity": info["source_identity"],
        "source_bundle_sha256": info["bundle_sha256"], "training_sha256": info["training"][trainer],
    }.items():
        if manifest.get(key) != value:
            raise ValueError(f"Returned {job} manifest does not match its {key}")
    active = source_identity()
    if (info["source_commit"], info["source_identity"]) != (active["commit"], active["sha256"]):
        raise ValueError("The checkpoint bundle was prepared from a different checkout snapshot")
    if sha256(bundle) != info["bundle_sha256"] or sha256(MODULE / trainer) != info["training"][trainer]:
        raise ValueError("Training code or source bundle was modified")
    with ZipFile(bundle) as archive:
        if set(archive.namelist()) != set(info["files"]):
            raise ValueError("Unexpected source bundle paths")
        for name, expected in info["files"].items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid bundle entry: {name}")
            local = (ROOT if path.parts[0] in {"src", "reproduction"} else DATA_ROOT) / name
            if hashlib.sha256(archive.read(name)).hexdigest() != expected or sha256(local) != expected:
                raise ValueError(f"Bundle entry differs from the checkout: {name}")
    return MODULE / trainer


def geometry(script, names, **namespace):
    functions = [node for node in ast.parse(script.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise ValueError(f"Missing recorded geometry functions in {script.name}")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(script), "exec"), namespace)
    return namespace


def evaluate(job, archive_path, bundle, work):
    required = {"manifest.json", "metrics.json", "figure7-spectral.csv", "figure8-delta-vo.pt"}
    required.add("lora-resume.pt" if job == "flowers-lora" else "adaptation-weights.pt")
    with ZipFile(archive_path) as archive:
        if len(archive.namelist()) != len(required) or set(archive.namelist()) != required:
            raise ValueError(f"Unexpected entries in checkpoint ZIP for {job}")
        manifest = json.loads(archive.read("manifest.json"))
        if job != "flowers-lora" and manifest.get("job") != job:
            raise ValueError(f"Expected checkpoint job {job}")
        verified_runner(job, bundle, manifest)
        folder = work / "exports" / job / sha256(archive_path)[:16]
        folder.mkdir(parents=True, exist_ok=True)
        for name in sorted(required):
            target = folder / name
            temporary = target.with_suffix(target.suffix + ".tmp")
            with archive.open(name) as source, temporary.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            temporary.replace(target)
    program = MODULE / ("lora_flowers_local.py" if job == "flowers-lora" else "adaptation_local.py")
    args = ["--folder", str(folder)] if job == "flowers-lora" else [str(folder)]
    settings = {"SITH_ADAPTATION_BUNDLE": bundle, **{
        key: os.environ[key] for key in ("SITH_DATA_DIR", "SITH_PAPER_PDF", "SITH_CODES_DIR", "HF_HUB_CACHE")
        if key in os.environ
    }}
    subprocess.run([sys.executable, "-B", str(program), *args], cwd=ROOT,
                   env=runner_environment(work, **settings), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    builder = sub.add_parser("create")
    builder.add_argument("output", type=Path)
    evaluator = sub.add_parser("evaluate")
    evaluator.add_argument("job", choices=sorted(TRAINERS))
    evaluator.add_argument("archive", type=Path)
    evaluator.add_argument("bundle", type=Path)
    evaluator.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        create(args.output)
    else:
        evaluate(args.job, args.archive, args.bundle, args.output)


if __name__ == "__main__":
    main()
