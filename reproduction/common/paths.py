"""Locate repository inputs and keep generated files in a run directory."""

import json
import os
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
RUN = Path(os.environ.get("SITH_RUN_DIR", REPO / "results" / "manual")).resolve()
CODES = Path(os.environ.get("SITH_CODES_DIR", RUN / "fresh-codes")).resolve()
DATA_ROOT = Path(os.environ.get("SITH_DATA_DIR", REPO / "data")).resolve()



def recorded_path(path):
    """Resolve a data-relative path recorded in the extension protocols."""
    path = Path(path)
    if path.parts and path.parts[0] == "data":
        return DATA_ROOT.joinpath(*path.parts[1:])
    return path


def source_commit():
    if identity := os.environ.get("SITH_SOURCE_COMMIT"):
        return identity
    if (REPO / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    manifest = TOOLS.parent / "source-provenance.json"
    return json.loads(manifest.read_text(encoding="utf-8"))["source_commit"]
