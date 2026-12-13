"""#80 と同一の参照照合で実際に首位を変更した場合だけ記録する。"""

import base64
import hashlib
import json
import lzma
import re
import sys
import tempfile
from pathlib import Path

from competition.kaggle.guarded_fusion import build as original

SLUG = "casmi26-promotion-audit-93"
DIGEST = "eb700fe62d7b8021ec17f3de023d2a285cb231d9ec22976c01377fb635c110e2"


def instrument(cell):
    payload = re.search(r"b85decode\('([^']+)'", cell)[1]
    raw = lzma.decompress(base64.b85decode(payload))
    marker = "promoted_count += 1"
    if hashlib.sha256(raw).hexdigest() != DIGEST or raw.decode().count(marker) != 2:
        raise ValueError("unexpected external library overlay")
    body = "_promotions93 = {}\n" + raw.decode().replace(
        marker, marker + "\n              _promotions93[mid] = (float(best_cos), new_smis[0])"
    )
    compile(body, "overlay", "exec")
    return body


def overlay(nb):
    (cell,) = [c for c in nb["cells"] if DIGEST in "".join(c["source"])]
    return cell, instrument("".join(cell["source"]))


def load_original(base):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        original.build(base, path)
        meta = json.loads((path / "kernel-metadata.json").read_bytes())
        return meta, json.loads((path / meta["code_file"]).read_bytes())


def build(base, out):
    meta, nb = load_original(base)
    cell, body = overlay(nb)
    packed = base64.b85encode(lzma.compress(body.encode())).decode()
    digest = hashlib.sha256(body.encode()).hexdigest()
    cell["source"] = (
        "# Instrumented V66AG cell 16. Only log promotions, leave the overlay intact.\n"
        "import base64 as _b93, lzma as _lz93, hashlib as _hash93\n"
        f"_body93 = _lz93.decompress(_b93.b85decode('{packed}'))\n"
        f"assert _hash93.sha256(_body93).hexdigest() == '{digest}'\n"
        "exec(compile(_body93, 'v66ag_source_cell_16', 'exec'), globals())\n"
        "_stage93 = (ROOT / 'submission.csv').read_bytes()\n"
    )
    rules = Path(__file__).with_name("rules.py").read_text(encoding="utf8")
    # read_candidates is already included in the immediately preceding #80 guard.
    rules = rules.replace("from competition.kaggle.guarded_fusion.guard import read_candidates", "")
    rules += """
try:
    apply_audit(Path('/kaggle/working'), _promotions93, _stage93)
except Exception as _error93:
    if not globals().get('IS_RERUN', False):
        raise
    print('promotion-audit-93 skipped', type(_error93).__name__)
"""
    compile(rules, "promotion_audit", "exec")
    (pos,) = [
        i for i, c in enumerate(nb["cells"]) if "".join(c["source"]).startswith("# Final checks:")
    ]
    nb["cells"].insert(
        pos,
        dict(
            cell_type="code",
            metadata={},
            source=rules,
            outputs=[],
            execution_count=None,
            id="promotion-audit-93",
        ),
    )
    meta.update(id="kazu02/" + SLUG, title="CASMI26 Promotion Audit 93", code_file=SLUG + ".ipynb")
    payload = json.dumps(nb, ensure_ascii=False, separators=(",", ":")).encode()
    if (
        len(payload) >= 2**20
        or meta["is_private"] is not True
        or meta["enable_internet"] is not False
    ):
        raise ValueError("invalid submission notebook")
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_bytes(payload)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
