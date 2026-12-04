"""Run the CPU COMP fixture from the current checkout."""

import importlib.metadata
import json
import sys
from pathlib import Path

import sith
import torch
from sith.sdl import coherent_orthogonal_matching_pursuit as comp

root = Path(__file__).resolve().parents[2]
source = Path(sith.__file__).resolve()
if not source.is_relative_to(root / "src/sith"):
    raise SystemExit(f"Unexpected SITH import: {source}")

identity = torch.eye(3)
torch.testing.assert_close(comp(identity[1], identity, max_sparsity=1, coh=0.3), identity[1])
payload = {
    "source": str(source), "python": sys.version.split()[0], "torch": torch.__version__,
    "cuda": torch.cuda.is_available(), "open_clip": importlib.metadata.version("open-clip-torch"), "comp": "passed",
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("COMP OK")
