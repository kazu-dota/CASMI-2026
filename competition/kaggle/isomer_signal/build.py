"""Build the isomer-signal notebook (Issue #31) from template.py and the NLC cell of exp365-icegl.

    python competition/kaggle/isomer_signal/build.py --out <dir>   # then: scripts/kaggle-push.sh <dir>

The NLC cell (adityaraj0612 exp365, Apache 2.0) is embedded unchanged as base64 and only its functions are loaded.
Inputs of the notebook: the pipeline-CV run's output (kernel kazu02/casmi26-pipeline-cv, Issue #29).
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLC_MARK = "# ===== NLC: neutral-loss consistency"


def build(out: Path) -> Path:
    src_nb = json.loads((HERE.parent / "exp365-icegl" / "casmi26-exp365-icegl.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in src_nb["cells"] if c["cell_type"] == "code"]
    (nlc,) = [c for c in cells if c.startswith(NLC_MARK)]
    code = (HERE / "template.py").read_text(encoding="utf-8")
    code = code.replace("__NLC_B64__", base64.b64encode(nlc.encode("utf-8")).decode())
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    shutil.copy(HERE / "kernel-metadata.json", out / "kernel-metadata.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    print(build(ap.parse_args().out))
