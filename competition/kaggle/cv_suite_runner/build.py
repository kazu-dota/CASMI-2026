"""Build a notebook that runs the local CV suite on Kaggle (competition data + public pool tables).

    python competition/kaggle/cv_suite_runner/build.py --out <dir> \
        --run 21-entropy-neighbours=competition.entropy_ranker:EntropyAnalogRanker \
        --run 55-ce-resolved=competition.qmean_ranker:QmeanEntropyRanker \
        --compare 21-entropy-neighbours,55-ce-resolved
    # then: kaggle kernels push -p <dir>; outputs land in /kaggle/working/out

The first cell writes this repository's competition/ and harness/ Python files into
/kaggle/working/repo; the second runs competition.cv_data, then competition.cv_suite for every
--run, then competition.analysis.paired_compare for every --compare.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def repo_files() -> dict[str, str]:
    files = {}
    for top in ("competition", "harness"):
        for p in sorted((ROOT / top).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if "/kaggle/" not in rel:
                files[rel] = p.read_text(encoding="utf-8")
    files["pyproject.toml"] = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return files


def build(out: Path, runs: list[tuple[str, str]], compare: list[tuple[str, str]]) -> Path:
    unpack = (
        "import os\n"
        f"FILES = {repo_files()!r}\n"
        "for rel, src in FILES.items():\n"
        "    path = os.path.join('/kaggle/working/repo', rel)\n"
        "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
        "    open(path, 'w', encoding='utf-8').write(src)\n"
    )
    tpl = (HERE / "template.py").read_text(encoding="utf-8")
    tpl = tpl.replace("__RUNS__", repr(runs)).replace("__COMPARE__", repr(compare))
    nb = {
        "cells": [cell(unpack), cell(tpl)],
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
    ap.add_argument("--run", action="append", default=[], help="exp_id=module:Class")
    ap.add_argument("--compare", action="append", default=[], help="exp_a,exp_b")
    a = ap.parse_args()
    runs = [tuple(r.split("=", 1)) for r in a.run]
    comp = [tuple(c.split(",", 1)) for c in a.compare]
    print(build(a.out, runs, comp))
