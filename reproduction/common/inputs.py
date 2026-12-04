"""Resolve and validate inputs for the recorded reproduction workflows."""

import hashlib
import json
import os
from pathlib import Path

from common.environment import ROOT

REPRO = ROOT / "reproduction"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate_paper(data, explicit=None):
    configured = explicit or os.environ.get("SITH_PAPER_PDF")
    if configured:
        return Path(configured).resolve()
    standard = data / "paper.pdf"
    preserved = ROOT / "reports/paper/Gentile_From_Weights_to_CVPR_2026.pdf"
    return standard if standard.is_file() or not preserved.is_file() else preserved


class Inputs:
    def __init__(self, data=None, paper=None, cache=None):
        self.data = Path(data or os.environ.get("SITH_DATA_DIR", ROOT / "data")).resolve()
        self.paper = locate_paper(self.data, paper)
        self.cache = Path(cache).resolve() if cache else None
        self.inventory = json.loads((REPRO / "inputs.json").read_text(encoding="utf-8"))
        self.hashes = {}

    def render(self, value):
        return value.replace("{data}", str(self.data)).replace("{paper}", str(self.paper))

    def environment(self):
        values = {"SITH_DATA_DIR": str(self.data), "SITH_PAPER_PDF": str(self.paper)}
        if self.cache:
            values["HF_HUB_CACHE"] = str(self.cache)
        return values

    def verify(self, names):
        missing = []
        identity = {}
        for name in names:
            entry = self.inventory[name]
            for item in entry["paths"]:
                if isinstance(item, str):
                    item = {"path": item}
                path = Path(self.render(item["path"]))
                if item.get("glob"):
                    matched = sorted(path.parent.glob(path.name))
                else:
                    matched = [path] if path.exists() else []
                if len(matched) < item.get("count", 1):
                    missing.append(f"{name}: missing {path}. {entry['remedy']}")
                    continue
                for actual in matched:
                    stat = actual.stat()
                    state = {"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
                    expected = item.get("sha256")
                    if expected:
                        key = (actual, stat.st_size, stat.st_mtime_ns)
                        if key not in self.hashes:
                            self.hashes[key] = sha256(actual)
                        state["sha256"] = self.hashes[key]
                        if state["sha256"].lower() != expected.lower():
                            missing.append(f"{name}: SHA-256 mismatch for {actual}. {entry['remedy']}")
                    identity[str(actual)] = state
        return identity, missing
