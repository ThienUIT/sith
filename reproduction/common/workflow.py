"""Execute the registered reproduction stages and retain verifiable run state."""

import glob
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from common.environment import REPRO, ROOT, runner_environment
from common.inputs import sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_identity(files):
    return {str(path): sha256(path) for path in sorted(set(files))}


def source_identity():
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    base = git.stdout.strip() if git.returncode == 0 else read(REPRO / "source-provenance.json")["source_commit"]
    files = [ROOT / "uv.lock", ROOT / "pyproject.toml", *(ROOT / "src/sith").rglob("*.py")]
    files.extend(path for path in REPRO.rglob("*")
                 if path.is_file() and path.suffix in (".py", ".json", ".ipynb", ".csv", ".txt", ".c"))
    hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(files)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"commit": base, "sha256": digest}


def order_stages(stages, requested):
    ordered = []
    visited = set()
    visiting = set()

    def visit(name):
        if name in visiting:
            raise ValueError(f"Cycle in workflow dependencies: {name}")
        if name in visited:
            return
        if name not in stages:
            raise ValueError(f"Unknown workflow dependency: {name}")
        visiting.add(name)
        for dep in stages[name].get("after", []):
            visit(dep)
        visiting.remove(name)
        visited.add(name)
        ordered.append(name)

    for name in requested:
        visit(name)
    return ordered


class Workflow:
    def __init__(self, root, inputs, config, mode, resume):
        self.root = root.resolve()
        self.work = self.root / "work"
        self.inbox = self.root / "inbox"
        self.inputs = inputs
        self.config = config
        self.mode = mode
        self.identity = source_identity()
        self.path = self.root / "manifest.json"
        self.ready_gpu = None
        if self.path.is_file():
            if not resume:
                raise ValueError(f"Run already exists at {self.root}. Use --resume or a new --run-id.")
            self.state = read(self.path)
            if self.state["mode"] != self.mode:
                raise ValueError("Resume must use the recorded run mode.")
        else:
            self.state = {"schema": 1, "mode": mode, "created": now(), "stages": {}}
        self.state["source"] = self.identity

    def render(self, text):
        return self.inputs.render(text).replace("{work}", str(self.work)).replace("{inbox}", str(self.inbox))

    def gpu(self):
        if self.ready_gpu is None:
            check = subprocess.run(
                [sys.executable, "-B", "-c", "import torch; print(torch.__version__); print(torch.cuda.is_available())"],
                cwd=ROOT, env=runner_environment(self.work, **self.inputs.environment()), capture_output=True, text=True,
            )
            self.ready_gpu = check.returncode == 0 and check.stdout.splitlines()[-1:] == ["True"]
            self.state["runtime"] = {"python": sys.version.split()[0], "torch_cuda": check.stdout.strip().splitlines()}
        return self.ready_gpu

    def collect(self, patterns):
        found = []
        absent = []
        for pattern in patterns:
            rendered = self.render(pattern)
            paths = [Path(p) for p in glob.glob(rendered) if Path(p).is_file()]
            if not paths:
                absent.append(rendered)
            found.extend(paths)
        return file_identity(found), absent

    def record(self, name, status, **fields):
        self.state["stages"][name] = {"status": status, "updated": now(), **fields}
        write(self.path, self.state)
        print(f"{name}: {status}", flush=True)
        if "reason" in fields:
            print(f"  {fields['reason']}", flush=True)

    def run_stage(self, name, stage):
        records = self.state["stages"]
        blocked = [dep for dep in stage.get("after", []) if records[dep]["status"] != "complete"]
        if blocked:
            self.record(name, "waiting", reason="Requires " + ", ".join(blocked))
            return
        inputs, issues = self.inputs.verify(stage.get("inputs", []))
        if issues:
            self.record(name, "blocked", reason="\n  ".join(issues))
            return
        extra_inputs, absent = self.collect(stage.get("requires", []))
        if absent:
            self.record(name, "waiting", reason="\n  ".join((*absent, stage.get("handoff", ""))).strip())
            return
        if stage.get("gpu") and not self.gpu():
            self.record(name, "blocked", reason="CUDA is required. Sync the reproduction dependency group and check the NVIDIA driver.")
            return
        identity = {
            "code": self.identity, "stage": stage, "inputs": inputs, "files": extra_inputs,
            "dependencies": {dep: records[dep]["outputs"] for dep in stage.get("after", [])},
        }
        outputs, missing = self.collect(stage.get("outputs", []))
        previous = records.get(name, {})
        if previous.get("status") == "complete" and previous.get("identity") == identity:
            if not missing and outputs == previous.get("outputs"):
                print(f"{name}: verified existing output", flush=True)
                return
        if outputs:
            quarantine = self.root / "superseded" / f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}"
            for filename in outputs:
                path = Path(filename)
                rel = path.relative_to(self.work)
                if not path.resolve().is_relative_to(self.work.resolve()):
                    raise ValueError(f"Output resolves outside the run: {path}")
                target = quarantine / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, target)
        workdir = Path(self.render(stage.get("work", "{work}")))
        workdir.mkdir(parents=True, exist_ok=True)
        log = self.root / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", *map(self.render, stage["command"])]
        settings = {key: self.render(value) for key, value in stage.get("env", {}).items()}
        settings.update(self.inputs.environment(), SITH_SOURCE_COMMIT=self.identity["commit"],
                        SITH_SOURCE_IDENTITY=self.identity["sha256"])
        self.record(name, "running", log=str(log), command=cmd)
        with log.open("ab") as stream:
            stream.write(f"\n{now()} {subprocess.list2cmdline(cmd)}\n".encode("utf-8"))
            stream.flush()
            result = subprocess.run(cmd, cwd=ROOT, env=runner_environment(workdir, **settings),
                                    stdout=stream, stderr=subprocess.STDOUT)
        outputs, missing = self.collect(stage.get("outputs", []))
        if result.returncode or missing:
            reason = f"Exit {result.returncode}; see {log}" if result.returncode else "Missing outputs: " + ", ".join(missing)
            self.record(name, "failed", reason=reason, log=str(log), exit_code=result.returncode, command=cmd)
            return
        self.record(name, "complete", identity=identity, outputs=outputs, log=str(log), exit_code=0, command=cmd)

    def execute(self, items):
        stages = self.config["stages"]
        target_stages = {item: self.config["items"][item] for item in items}
        order = order_stages(stages, [stage for names in target_stages.values() for stage in names])
        self.inbox.mkdir(parents=True, exist_ok=True)
        for name in order:
            self.run_stage(name, stages[name])
        records = self.state["stages"]
        self.state["items"] = {
            item: {"status": "complete" if all(records[step]["status"] == "complete" for step in names) else "incomplete",
                   "stages": {step: records[step]["status"] for step in names}}
            for item, names in target_stages.items()
        }
        passed = all(entry["status"] == "complete" for entry in self.state["items"].values())
        self.state["status"] = "complete" if passed else "incomplete"
        write(self.path, self.state)
        print(f"Run {self.state['status']}. Manifest: {self.path}")
        return 0 if passed else 1


def run_directory(root, run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", run_id):
        raise ValueError("Use a run ID containing only letters, digits, underscores, dots or hyphens.")
    return root / run_id
