"""Locate the completed coherence pilot selected for a judge run."""

import os
from pathlib import Path

from paths import RUN


def coherence_pilot_scores():
    return Path(os.environ.get("SITH_PILOT_SCORES", RUN / "hybrid/coherence-scores-09462ba599f6.json"))
