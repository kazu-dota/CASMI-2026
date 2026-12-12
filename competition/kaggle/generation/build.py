"""#80の提出用・検証用 Notebook に同じ生成器を埋め込む。"""

import base64
import json
import re
import sys
import zlib
from pathlib import Path

from competition.kaggle.guarded_fusion import build as original
from competition.kaggle.guarded_fusion import replay

SLUG = "casmi26-spectrum-generation-87"
HERE = Path(__file__).parent

PREPARE = """
import time as _time87
from pathlib import Path as _Path87
_work87=_Path87('/kaggle/working')
_extra87={}
try:
    _start87=_time87.time()
    _stop87=min(_start87+240,globals().get('NB_T0',_start87)+7.85*3600)
    if _stop87 > _start87 + 60:
        _extra87=_ns87['generate87'](_train87,COMP/'test.parquet',_work87/'submission.csv',
                                     _work87,_stop87,not globals().get('IS_RERUN',False))
except Exception as _exc87:
    print('generation skipped',repr(_exc87),flush=True)
    if not globals().get('IS_RERUN',False) or _cv87:
        raise
"""
EXTEND = """
        _prior87 = _top25_by_mid
        _top25_by_mid = {m: cs + [s for s in _extra87.get(m, []) if s not in cs]
                         for m,cs in _prior87.items()}
"""
INSERT = """
try:
    if globals().get('IS_RERUN',False):
        _ns87['insert87'](_work87,_extra87,globals().get('_C2_E160_STATE'))
except Exception as _exc87:
    print('insertion skipped',repr(_exc87),flush=True)
    if _cv87:
        raise
"""
VERIFY = """
assert _extra87
assert (_work87/'insert87.json').exists()
"""


def patch_e160(code):
    start = "        _dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'"
    end = "        _audit['n_v11_scored'] = len(_v11_out)"
    if code.count(start) != 1 or code.count(end) != 1:
        raise ValueError("unexpected 4-model cell")
    patched = code.replace(start, EXTEND + start).replace(
        end, end + "\n        _top25_by_mid = _prior87"
    )
    compile(patched, "scorers", "exec")
    return patched


def pack(source):
    compile(source, "embedded", "exec")
    data = base64.b64encode(zlib.compress(source.encode(), 9)).decode()
    return f"__import__('zlib').decompress(__import__('base64').b64decode('{data}')).decode()"


def make(base, work):
    original.build(base, work / "original")
    replay.replay(work / "original", work / "control")
    module = "\n".join(
        (HERE / (part + ".py")).read_text(encoding="utf8")
        for part in ("parents", "propose", "pipeline")
    )
    module = re.sub(r"^from competition.*$", "", module, flags=re.M)
    for cv in (True, False):
        src = work / ("control" if cv else "original")
        out = work / ("cv" if cv else "submit")
        out.mkdir(exist_ok=True)
        meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf8"))
        nb = json.loads((src / meta["code_file"]).read_text(encoding="utf8"))
        cells = nb["cells"]
        prefix = f"_ns87={{}}\nexec({pack(module)},_ns87)\n_cv87={cv}\n"
        if cv:
            prefix += """_train87=next(p for p in Path('/kaggle/input').rglob('train.parquet')
                          if 'mass-spectra' in str(p) and (p.parent/'test.parquet').exists())
"""
            cells[1]["source"] = prefix + PREPARE + patch_e160(cells[1]["source"])
            cells[3]["source"] = INSERT + cells[3]["source"]
            cells[-1]["source"] += VERIFY
        else:
            prefix += "_train87=COMP/'train.parquet'\n"
            (e,) = [c for c in cells if "_E160_CELL35_Z = '" in "".join(c["source"])]
            text = "".join(e["source"])
            packed = re.search("_E160_CELL35_Z = '([^']+)'", text)[1]
            code = patch_e160(zlib.decompress(base64.b64decode(packed)).decode())
            e["source"] = (
                prefix
                + PREPARE
                + text.replace(packed, base64.b64encode(zlib.compress(code.encode(), 9)).decode())
            )
            (fusion,) = [c for c in cells if "_guard_before =" in "".join(c["source"])]
            fusion["source"] = INSERT + "\nexec(" + pack(fusion["source"]) + ",globals())\n"
        slug = SLUG + ("-cv" if cv else "")
        meta.update(id="kazu02/" + slug, title=slug, code_file=slug + ".ipynb")
        (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf8")
        (out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf8")


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
