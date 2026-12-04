"""Derive SITH-Coherence-Colab.ipynb from colab_coherence_judge.py."""

import json
import re
from pathlib import Path

from waterbirds_packet import JUDGE_MODEL, JUDGE_REVISION, ROOT


def cell(kind, id_, text):
    entry = {"cell_type": kind, "id": id_, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    return entry


def main():
    source = Path(__file__).with_name("colab_coherence_judge.py").read_text(encoding="utf-8")
    split = re.split(r"^# %% ([a-z]+)\n", source, flags=re.MULTILINE)
    blocks = dict(zip(split[1::2], split[2::2], strict=True))
    identity = f"MODEL_ID = {JUDGE_MODEL!r}\nREVISION = {JUDGE_REVISION!r}\n\n"
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "cells": [
            cell(
                "markdown",
                "overview",
                """
# Chấm độ mạch lạc (Coherence Pilot — 120 cụm Layer 23) trên Colab

Trong **VS Code**, chọn kernel Colab có GPU và bấm phải `coherence-packet.json` trong Explorer → **Upload to Colab**. Gói nằm ở `/content/coherence-packet.json` và chứa 120 cụm concept đã trộn mù (12 SV × 5 phương pháp × K=5,20).

Chạy từng cell qua `pilot`, kiểm tra rubric rồi bật `RUN_FULL = True` ở cell cuối. Khi xong, mở thanh **Colab** trong VS Code → thư mục `sith-coherence` → bấm phải file điểm → **Download…**.
""",
            ),
            cell("code", "install", "%pip install -q transformers==4.51.3"),
            cell("code", "setup", identity + blocks["setup"]),
            cell("code", "input", blocks["input"]),
            cell("code", "model", blocks["model"]),
            cell("code", "pilot", blocks["pilot"]),
            cell("code", "full", blocks["full"]),
        ],
    }
    path = ROOT / "SITH-Coherence-Colab.ipynb"
    if path.is_file():
        notebook["metadata"].update(json.loads(path.read_text(encoding="utf-8"))["metadata"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
