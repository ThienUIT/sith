"""Build a subprocess environment rooted at the current SITH checkout."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "reproduction"
MODULE_PATHS = tuple(sorted(path for path in (REPRO / "modules").iterdir() if path.is_dir()))


def runner_environment(run, **settings):
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(str(path) for path in (
        ROOT / "src", REPRO, REPRO / "common", *MODULE_PATHS,
    )), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", SITH_RUN_DIR=str(run))
    env.update({name: str(value) for name, value in settings.items()})
    return env
