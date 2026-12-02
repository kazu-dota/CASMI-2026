"""Build the submission notebook: baseline-v0 (public 0.512 pipeline) + the promotion classifier cell.

    python competition/kaggle/promotion_clf/build_submission.py --out <dir> [--demote]
    # then: kaggle kernels push -p <dir>   (submitting is for humans only)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline-v0"


def build(out: Path, demote: bool) -> Path:
    nb = json.loads((BASE / "casmi26-baseline-v0.ipynb").read_text(encoding="utf-8"))
    cell = (HERE / "promo_cell.py").read_text(encoding="utf-8")
    if demote:
        cell = cell.replace("PROMO_DEMOTE = False", "PROMO_DEMOTE = True", 1)
    nb["cells"].append(
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell}
    )
    meta = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    name = "casmi26-baseline-promo" + ("-demote" if demote else "")
    meta.update(id=f"kazu02/{name}", title=name, code_file=f"{name}.ipynb")
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demote", action="store_true")
    a = ap.parse_args()
    print(build(a.out, a.demote))
