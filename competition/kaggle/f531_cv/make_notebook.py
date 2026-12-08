"""Build the f531-CV notebook: the public 0.531 notebook run on a labelled evaluation set (Issue #78).

    kaggle kernels pull easonyanyan/casmi26-v75-san531 -p <work>/base -m
    python -m competition.kaggle.f531_cv.make_notebook --src <work>/base --out <work>/out [--n-molecules 20]
    kaggle kernels push -p <work>/out

Every '/kaggle/input' in the notebook is rewritten to the mirror that the prelude cell builds, also
inside embedded sources: base64 text, base64 of zlib, and base85 of lzma (the f531 cells), at any depth
(the frozen 0.465 pipeline is a base64 notebook inside an lzma cell). Every SHA-256 pin that covered a
rewritten source is updated. The prelude replaces the competition test set; the score cell writes the
ranks of every answer file and copies the pipeline's internal candidate lists to the output.

The base notebook is public code and is not committed; only this recipe is.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = "/kaggle/input"
NEW = "/tmp/kinput"
SLUG = "casmi26-f531-cv"
B64 = re.compile(r"[A-Za-z0-9+/]{400,}={0,2}")
B85_LZMA = re.compile(
    r"'(\{Wp48S\^[^']{100,})'"
)  # base85 of an xz stream always starts with {Wp48S^
SHA = re.compile(r"\b[0-9a-f]{64}\b")


def sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


class Rewriter:
    """Replace OLD by NEW in a text and in every source embedded in it; remember old -> new hashes."""

    def __init__(self) -> None:
        self.pins: dict[str, str] = {}

    def _record(self, old: str | bytes, new: str | bytes) -> None:
        self.pins[sha(old)] = sha(new)

    def _apply_pins(self, text: str) -> str:
        return SHA.sub(lambda m: self.pins.get(m.group(0), m.group(0)), text)

    def _b64(self, m: re.Match) -> str:
        raw = m.group(0)
        try:
            data = base64.b64decode(raw, validate=True)
        except Exception:
            return raw
        try:
            text, packed = data.decode("utf-8"), False
        except UnicodeDecodeError:
            try:
                text, packed = zlib.decompress(data).decode("utf-8"), True
            except Exception:
                return raw
        new_text = self.text(text)
        if new_text == text:
            return raw
        new_data = zlib.compress(new_text.encode(), 9) if packed else new_text.encode()
        new_raw = base64.b64encode(new_data).decode()
        self._record(text, new_text)
        self._record(data, new_data)
        self._record(raw, new_raw)
        return new_raw

    def _b85(self, m: re.Match) -> str:
        raw = m.group(1)
        try:
            data = lzma.decompress(base64.b85decode(raw))
            text = data.decode("utf-8")
        except Exception:
            return m.group(0)
        new_text = self.text(text)
        if new_text == text:
            return m.group(0)
        new_raw = base64.b85encode(lzma.compress(new_text.encode())).decode()
        self._record(text, new_text)
        return f"'{new_raw}'"

    def text(self, text: str) -> str:
        text = B85_LZMA.sub(self._b85, text)
        text = B64.sub(self._b64, text)
        return self._apply_pins(text.replace(OLD, NEW))


def embedded_texts(text: str, depth: int = 0):
    """Yield the text and every source embedded in it (same decoders as Rewriter)."""
    yield text
    if depth > 6:
        return
    for m in B85_LZMA.finditer(text):
        try:
            inner = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")
        except Exception:
            continue
        yield from embedded_texts(inner, depth + 1)
    for m in B64.finditer(text):
        try:
            data = base64.b64decode(m.group(0), validate=True)
        except Exception:
            continue
        for decode in (lambda d: d.decode("utf-8"), lambda d: zlib.decompress(d).decode("utf-8")):
            try:
                inner = decode(data)
            except Exception:
                continue
            yield from embedded_texts(inner, depth + 1)
            break


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def build(src_dir: Path, out_dir: Path, n_molecules: int | None, slug: str = SLUG) -> dict:
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((src_dir / meta["code_file"]).read_text(encoding="utf-8"))
    rw = Rewriter()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        cell["source"] = rw.text(text)
        cell["outputs"], cell["execution_count"] = [], None
    # a pin may sit in a cell processed before the source it covers was rewritten: apply all pins again
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["source"] = rw._apply_pins(cell["source"])
    left = [
        i
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code" and any(OLD in t for t in embedded_texts(c["source"]))
    ]
    assert not left, f"cells still naming {OLD}: {left}"
    stale = [
        i
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code" and any(rw.pins.get(h) for h in SHA.findall(c["source"]))
    ]
    assert not stale, f"cells still holding a replaced hash: {stale}"
    pins_in_notebook = sorted(
        {
            h
            for c in nb["cells"]
            if c["cell_type"] == "code"
            for t in embedded_texts(c["source"])
            for h in SHA.findall(t)
        }
    )

    prelude = (HERE / "prelude.py").read_text(encoding="utf-8")
    prelude = (
        prelude.replace("__CV_N_MOLECULES__", repr(n_molecules))
        .replace("__CV_INPUT__", NEW)
        .replace("__CV_PINS__", repr(pins_in_notebook))
    )
    score = (HERE / "score_cell.py").read_text(encoding="utf-8")
    nb["cells"] = [code_cell(prelude), *nb["cells"], code_cell(score)]

    meta.update(
        id=f"kazu02/{slug}",
        title=slug,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_internet=False,
    )
    meta.pop("id_no", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / meta["code_file"]).write_text(
        json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return {"pins_rewritten": len(rw.pins), "cells": len(nb["cells"]), "n_molecules": n_molecules}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src", type=Path, required=True, help="dir with the pulled f531 notebook and metadata"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-molecules", type=int, default=None, help="smoke run on a subset")
    ap.add_argument("--slug", default=SLUG)
    a = ap.parse_args()
    print(build(a.src, a.out, a.n_molecules, a.slug))


if __name__ == "__main__":
    main()
