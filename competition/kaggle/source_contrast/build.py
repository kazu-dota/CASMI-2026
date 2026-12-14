"""固定した #80 の融合後、提出形式の最終検査前に #97 を実行する。"""

import base64
import json
import lzma
import sys
import tempfile
from pathlib import Path

from competition.kaggle.guarded_fusion import build as original

SLUG = "casmi26-source-contrast-97"
ROOT = Path(__file__).resolve().parents[1]


def runtime():
    header = (
        (ROOT / "generation/parents.py").read_text(encoding="utf8").split("def find_parents")[0]
    )
    model = (ROOT / "isomer/model.py").read_text(encoding="utf8")
    rules = (ROOT / "source_contrast/rules.py").read_text(encoding="utf8")
    return "\n".join(
        line
        for line in (header + "\n" + model + "\n" + rules).splitlines()
        if not line.startswith("from competition.")
    )


def build(base, out):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        original.build(base, path)
        meta = json.loads((path / "kernel-metadata.json").read_bytes())
        nb = json.loads((path / meta["code_file"]).read_bytes())
    cells = nb["cells"]
    (external,) = [c for c in cells if "v66ag_source_cell_16'" in "".join(c["source"])]
    external["source"] = (
        "".join(external["source"]) + "\n_post97 = (ROOT/'submission.csv').read_bytes()\n"
    )
    (fusion,) = [c for c in cells if "check_fusion(_guard_before" in "".join(c["source"])]
    code = "".join(fusion["source"])
    packed = base64.b85encode(lzma.compress(code.encode()))
    assert lzma.decompress(base64.b85decode(packed)).decode() == code
    compile(code, "fusion", "exec")
    fusion["source"] = (
        "# Lossless storage of the guarded 12-model fusion cell.\n"
        "import base64 as _b97, lzma as _lz97\n"
        f"exec(compile(_lz97.decompress(_b97.b85decode({packed!r})), 'fusion', 'exec'),"
        " globals())\n"
    )
    code = runtime()
    compile(code, "source97", "exec")
    apply = f"""
import gc as _gc97, time as _time97
from pathlib import Path as _path97
_scope97 = dict(read_candidates=read_candidates)
try:
    _gc97.collect()
    exec(compile({code!r}, 'source97', 'exec'), _scope97)
    _scope97['run'](_path97('/kaggle/working'), _path97(COMP), _post97,
                    float(globals().get('NB_T0', _time97.time()))+8.8*3600,
                    smoke=not globals().get('IS_RERUN', False))
except Exception as _err97:
    if not globals().get('IS_RERUN', False):
        raise
    print('source97 skipped:', type(_err97).__name__)
"""
    compile(apply, "stage97", "exec")
    (pos,) = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# Final checks:")]
    cells.insert(
        pos,
        dict(
            id="source97",
            cell_type="code",
            execution_count=None,
            metadata={},
            outputs=[],
            source=apply,
        ),
    )
    meta.update(id="kazu02/" + SLUG, title="CASMI26 Source Contrast 97", code_file=SLUG + ".ipynb")
    payload = json.dumps(nb, ensure_ascii=False, separators=(",", ":")).encode()
    if (
        len(payload) >= 2**20
        or meta["is_private"] is not True
        or meta["enable_internet"] is not False
    ):
        raise ValueError("unexpected notebook settings")
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_bytes(payload)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
