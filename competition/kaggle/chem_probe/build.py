"""chem_rules.py をテンプレートに埋め込み、Kaggle の script kernel を作る。

python -m competition.kaggle.chem_probe.build --out <dir>  (casmi26-chem-probe.py と metadata を作る)
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def strip_header(src: str) -> str:
    """`from __future__` 行は埋め込み先で使えないので落とす。"""
    return "\n".join(ln for ln in src.splitlines() if not ln.startswith("from __future__"))


def build(out: Path) -> Path:
    rules = strip_header((HERE.parent.parent / "chem_rules.py").read_text(encoding="utf8"))
    code = (HERE / "template.py").read_text(encoding="utf8").replace("#CHEM_RULES#", rules)
    out.mkdir(parents=True, exist_ok=True)
    (out / "casmi26-chem-probe.py").write_text(code, encoding="utf8")
    meta = {
        "id": "kazu02/casmi26-chem-probe",
        "title": "casmi26-chem-probe",
        "code_file": "casmi26-chem-probe.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel"],
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return out / "casmi26-chem-probe.py"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    print(build(ap.parse_args().out))
