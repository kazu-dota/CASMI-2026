"""Build the ICE/GL scoring notebook of Issue #63.

    python competition/kaggle/mmp_score/build.py --need need.json --out <dir>   # then: scripts/kaggle-push.sh <dir>

The first cell writes need.json (molecule -> SMILES to score, lzma + base85) next to the notebook; the
second cell is template.py. Inputs: the pipeline-CV run (kazu02/casmi26-pipeline-cv, for test.parquet),
ICEBERG and GLACIER datasets, the rdkit wheel (as in the #49 channel notebook).
"""

from __future__ import annotations

import argparse
import base64
import json
import lzma
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


def build(need: Path, out: Path) -> Path:
    blob = base64.b85encode(lzma.compress(need.read_bytes(), preset=9)).decode()
    first = (
        "import base64, lzma\n"
        f"open('/kaggle/working/need.json', 'wb').write(lzma.decompress(base64.b85decode({blob!r})))\n"
    )
    nb = {
        "cells": [cell(first), cell((HERE / "template.py").read_text(encoding="utf-8"))],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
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
    ap.add_argument("--need", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(build(a.need, a.out))
