"""competition/pop_probe.py をテンプレートに埋め込み、Kaggle の script kernel を作る(#76)。

python -m competition.kaggle.pop_probe.build --out <dir>
kaggle kernels push -p <dir>
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
SLUG = "casmi26-pop-probe"


def strip_header(src: str) -> str:
    """埋め込み先で使えない `from __future__` 行と、Kaggle で動かさない main を落とす。"""
    lines = [ln for ln in src.splitlines() if not ln.startswith("from __future__")]
    cut = next(i for i, ln in enumerate(lines) if ln.startswith('if __name__ == "__main__":'))
    return "\n".join(lines[:cut])


def build(out: Path) -> Path:
    module = strip_header((HERE.parent.parent / "pop_probe.py").read_text(encoding="utf8"))
    code = (HERE / "template.py").read_text(encoding="utf8").replace("#POP_PROBE#", module)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SLUG}.py").write_text(code, encoding="utf8", newline="\n")
    meta = {
        "id": f"kazu02/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": ["dmitriigluzdov/casmi26-natural-product-knowledge-table"],
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return out / f"{SLUG}.py"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    print(build(ap.parse_args().out))
