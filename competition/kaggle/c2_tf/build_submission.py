"""Build the submission notebook: baseline-v0 (public 0.512 pipeline) + the own virtual natural-product channel cell (Issue #49: extended transform table).

    python competition/kaggle/c2_tf/build_submission.py --out <dir>
    # then: kaggle kernels push -p <dir>   (submitting is for humans only)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline-v0"
FWD_SOURCES = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]


def build(out: Path) -> Path:
    nb = json.loads((BASE / "casmi26-baseline-v0.ipynb").read_text(encoding="utf-8"))
    lib = (HERE / "siteloc.py").read_text(encoding="utf-8")
    cell = f"_C2_SITELOC = {lib!r}\n" + (HERE / "c2_cell.py").read_text(encoding="utf-8")
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell})
    meta = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    name = "casmi26-baseline-c2tf"
    meta.update(id=f"kazu02/{name}", title=name, code_file=f"{name}.ipynb")
    meta["dataset_sources"] = meta["dataset_sources"] + [s for s in FWD_SOURCES if s not in meta["dataset_sources"]]
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    print(build(ap.parse_args().out))
