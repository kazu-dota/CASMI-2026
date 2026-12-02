"""Build the own virtual natural-product channel notebook (Issue #43) from siteloc.py and template.py.

    python competition/kaggle/c2_channel/build.py --out <dir>   # then: kaggle kernels push -p <dir>

Inputs of the notebook: the competition data (train.parquet) and the pipeline-CV run's output
(kernel kazu02/casmi26-pipeline-cv, Issue #29). The first cell writes siteloc.py next to the notebook.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def build(out: Path) -> Path:
    lib = (HERE / "siteloc.py").read_text(encoding="utf-8")
    first = f"open('/kaggle/working/siteloc.py', 'w').write({lib!r})\n"
    nb = {
        "cells": [cell(first), cell((HERE / "template.py").read_text(encoding="utf-8"))],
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
