"""Build the pipeline-CV notebook from a pipeline notebook (Issue #29).

    python competition/kaggle/pipeline_cv/make_notebook.py \
        --src competition/kaggle/baseline-v0 --out competition/kaggle/pipeline-cv [--n-molecules 30]

Rewrites every '/kaggle/input' (also inside base64-embedded sources, updating the SHA-256 pins that
cover them) to the mirror the prelude cell builds, prepends prelude.py and appends score_cell.py.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = "/kaggle/input"
NEW = "/tmp/kinput"
B64 = re.compile(r"[A-Za-z0-9+/]{400,}={0,2}")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rewrite(src: str, pins: dict[str, str]) -> str:
    """Replace OLD in plain text and in base64 blobs that decode to UTF-8 text; record changed hashes."""

    def blob(m: re.Match) -> str:
        raw = m.group(0)
        try:
            text = base64.b64decode(raw, validate=True).decode("utf-8")
        except Exception:
            return raw
        if OLD not in text:
            return raw
        new_text = rewrite(text, pins)
        new_raw = base64.b64encode(new_text.encode("utf-8")).decode()
        pins[sha(text)] = sha(new_text)
        pins[sha(raw)] = sha(new_raw)
        return new_raw

    return B64.sub(blob, src).replace(OLD, NEW)


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def build(src_dir: Path, out_dir: Path, n_molecules: int | None) -> dict:
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((src_dir / meta["code_file"]).read_text(encoding="utf-8"))
    pins: dict[str, str] = {}
    sources = []
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        sources.append(rewrite(text, pins) if cell["cell_type"] == "code" else text)
    for i, cell in enumerate(nb["cells"]):
        text = sources[i]
        if cell["cell_type"] == "code":
            for old, new in pins.items():
                text = text.replace(old, new)
        cell["source"] = text
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
    left = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and OLD in c["source"]]
    assert not left, f"cells still naming {OLD}: {left}"

    prelude = (HERE / "prelude.py").read_text(encoding="utf-8")
    prelude = prelude.replace("__CV_N_MOLECULES__", repr(n_molecules)).replace("__CV_INPUT__", NEW)
    score = (HERE / "score_cell.py").read_text(encoding="utf-8")
    nb["cells"] = [code_cell(prelude), *nb["cells"], code_cell(score)]

    slug = "casmi26-pipeline-cv"
    meta.update(id=f"{meta['id'].split('/')[0]}/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"pins_rewritten": len(pins) // 2, "cells": len(nb["cells"]), "n_molecules": n_molecules}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("competition/kaggle/baseline-v0"))
    ap.add_argument("--out", type=Path, default=Path("competition/kaggle/pipeline-cv"))
    ap.add_argument("--n-molecules", type=int, default=None)
    a = ap.parse_args()
    print(build(a.src, a.out, a.n_molecules))


if __name__ == "__main__":
    main()
