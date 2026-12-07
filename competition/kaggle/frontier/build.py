"""公開 0.531 系の土台から、最後のセル(または e160 セルの数か所)だけを変えた5つの提出用 Notebook を作る。

ハイパラ 2 本: #68 swap_cap8 / #69 swap_cap30
化学の独自案 3 本(最後に自前のセルを足す): #71 chem_k1 / #72 chem_k2 / #73 chem_k3
(#65 base531 / #66 swap_ab / #67 a1b2 は、方針変更で取り下げた。コードは比較のために残してある)

使い方:
  kaggle kernels pull easonyanyan/casmi26-v75-san531 -p <work>/base -m
  python -m competition.kaggle.frontier.build --base <work>/base --out <work>/out [--variant NAME ...]
  kaggle kernels push -p <work>/out/<name>

土台の Notebook(公開コード)はコミットしない。ここには変更の手順だけを置く。
"""

# ruff: noqa: E501  (置換対象の文字列とコメントは、公開コードの原文どおりに長い)
from __future__ import annotations

import argparse
import base64
import copy
import json
import re
import zlib
from pathlib import Path

BASE_REF = "easonyanyan/casmi26-v75-san531"
OWNER = "kazu02"
# 変更対象のセルは、先頭行で探す(番号に頼らない)
E160_HEAD = "# Cell 36: e160_0524_strat_k1_6p_h1n1"
SWAP_HEAD = "# ===== ours (7 Dec, real attempt from council branch C2"
Z_RE = re.compile(r"(_E160_CELL35_Z = ')([^']+)(')")


def _src(cell) -> str:
    s = cell["source"]
    return s if isinstance(s, str) else "".join(s)


def _find(cells, head: str) -> int:
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and _src(c).startswith(head)]
    assert len(hits) == 1, (head, hits)
    return hits[0]


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (old[:80], text.count(old))
    return text.replace(old, new)


# --- 変更の手順 -------------------------------------------------------------


def swap_cap(
    cells, cap_a: int | None = None, lib_guard: float | None = None, cap_b: int | None = None
):
    i = _find(cells, SWAP_HEAD)
    s = _src(cells[i])
    if cap_a is not None or cap_b is not None:
        a = cap_a if cap_a is not None else 15
        b = cap_b if cap_b is not None else 15
        s = _replace_once(
            s, "C2_CAP = {'a': 15, 'b': 15, 'c': 25}", f"C2_CAP = {{'a': {a}, 'b': {b}, 'c': 25}}"
        )
    if lib_guard is not None:
        s = _replace_once(s, "C2_LIB_GUARD = 0.825 ", f"C2_LIB_GUARD = {lib_guard} ")
    cells[i]["source"] = s


def swap_ab(cells):
    """arm a の直後に、arm b(ICE-covered、上限 8)のセルを足す。a と b は対象リストが排他。"""
    i = _find(cells, SWAP_HEAD)
    s = _src(cells[i])
    sb = _replace_once(s, "C2_ARM = 'a'", "C2_ARM = 'b'")
    sb = _replace_once(
        sb, "C2_CAP = {'a': 15, 'b': 15, 'c': 25}", "C2_CAP = {'a': 15, 'b': 8, 'c': 25}"
    )
    new = copy.deepcopy(cells[i])
    new["source"] = sb
    new["outputs"] = []
    new["execution_count"] = None
    cells.insert(i + 1, new)


A1B2_EDITS = [
    # A1: 正イオン限定を外す
    (
        "    if not isinstance(sp, dict) or sp.get('mode') != 'positive':\n        return None\n",
        "    # A1: the checkpoints know 7 adducts across both modes; only a structurally unusable entry is rejected now.\n"
        "    if not isinstance(sp, dict):\n        return None\n",
    ),
    (
        "    ad = sp.get('adduct')\n    if ad == '[M+NH4]+':",
        "    ad = sp.get('adduct')\n"
        "    # A1: deprotonated / chlorinated forms take the ordinary precursor path.\n"
        "    if ad in ('[M+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M+Cl]-'):\n        return None\n"
        "    if ad == '[M+NH4]+':",
    ),
    (
        "_items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)",
        "_items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)  # A1",
    ),
    # B2: 前向きの重み 0.25 -> 0.35
    (
        "'pos_lams': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]",
        "'pos_lams': [0.35, 0.35, 0.22, 0.10, 0.10, 0.08]",
    ),
    (
        "_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]",
        "_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.35, 0.35, 0.22, 0.10, 0.10, 0.08]",
    ),
    # B2: rank 1 の固定を外す(slot 0 も同じ融合スコアで競う)
    (
        "                _rest = _top25[1:]\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n",
        "                _rest = _top25\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 1) for i in range(len(_rest))], _fms, _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_rest[i] for i in _order]  # B2: rank 1 competes on the fused score\n",
    ),
]


def a1b2(cells):
    """Youdian1s の A1+B2 を、e160 セルの展開後ソースに当てる。swap 用の状態エクスポート行は残す。"""
    i = _find(cells, E160_HEAD)
    s = _src(cells[i])
    m = Z_RE.search(s)
    assert m
    code = zlib.decompress(base64.b64decode(m.group(2))).decode("utf8")
    assert "_C2_E160_STATE" in code
    for old, new in A1B2_EDITS:
        code = _replace_once(code, old, new)
    z = base64.b64encode(zlib.compress(code.encode("utf8"), 9)).decode("ascii")
    cells[i]["source"] = s[: m.start(2)] + z + s[m.end(2) :]


CHEM_PARAMS_PATH = Path(__file__).with_name("chem_params.json")
CHEM_CELL_PATH = Path(__file__).with_name("chem_cell.py")
CHEM_RULES_PATH = Path(__file__).parents[2] / "chem_rules.py"


def chem_cell_source(method: str) -> str:
    """chem_cell.py に、chem_rules.py と probe で決めた閾値を埋め込む。"""
    params = json.loads(CHEM_PARAMS_PATH.read_text(encoding="utf8"))
    rules = chr(10).join(
        ln
        for ln in CHEM_RULES_PATH.read_text(encoding="utf8").splitlines()
        if not ln.startswith("from __future__")
    )
    p = params[method]
    k2 = json.dumps(params.get("k2_model")) if method == "k2" else "None"
    src = CHEM_CELL_PATH.read_text(encoding="utf8")
    for key, val in {
        "#CHEM_RULES#": rules,
        "#METHOD#": method,
        "#TAU#": repr(float(p["tau"])),
        "#TAU_R1#": repr(float(p["tau_r1"])),
        "#CAP_R1#": repr(int(p["cap_r1"])),
        "#K2_MODEL#": k2,
    }.items():
        assert key in src, key
        src = src.replace(key, val)
    return src


def chem(cells, method: str):
    """swap セルの後、最後の確認セルの前に、化学の並べ替えセルを足す。"""
    i = _find(cells, SWAP_HEAD)
    new = {
        "cell_type": "code",
        "metadata": {},
        "source": chem_cell_source(method),
        "outputs": [],
        "execution_count": None,
    }
    cells.insert(i + 1, new)


VARIANTS = {
    "swap_cap8": dict(
        issue=68,
        title="CASMI26 f531 swap cap 8",
        apply=lambda c: swap_cap(c, cap_a=8),
        note="swap の上限を 15 から 8 にする(ハイパラ)。",
    ),
    "swap_cap30": dict(
        issue=69,
        title="CASMI26 f531 swap cap 30 guard 0.90",
        apply=lambda c: swap_cap(c, cap_a=30, lib_guard=0.90),
        note="swap の上限を 30、ライブラリ一致の除外を 0.90 にする(ハイパラ)。",
    ),
    "chem_k2": dict(
        issue=72,
        title="CASMI26 f531 + K2 adduct-to-functional-group",
        apply=lambda c: chem(c, "k2"),
        note="最後に、付加イオンの出方から官能基を推定して並べ替えるセルを足す(#72)。",
    ),
    "chem_k4": dict(
        issue=75,
        title="CASMI26 f531 + K4 water ladder",
        apply=lambda c: chem(c, "k4"),
        note="最後に、水脱離の梯子の段数が候補の脱水可能な基の数を超える異性体を下げるセルを足す(#75)。",
    ),
    "chem_k3": dict(
        issue=73,
        title="CASMI26 f531 + K3 loss/ion rules",
        apply=lambda c: chem(c, "k3"),
        note="最後に、中性脱離・診断イオンの規則で並べ替えるセルを足す(#73)。",
    ),
}
LEGACY = {  # 取り下げた案(#65〜#67)。ビルドの手順だけ残す
    "base531": lambda c: None,
    "swap_ab": swap_ab,
    "a1b2": a1b2,
}


def build(base_dir: Path, out_dir: Path, names: list[str]) -> None:
    nb_path = next(base_dir.glob("*.ipynb"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf8"))
    nb0 = json.loads(nb_path.read_text(encoding="utf8"))
    for name in names:
        v = VARIANTS[name]
        nb = copy.deepcopy(nb0)
        v["apply"](nb["cells"])
        intro = (
            f"# {v['title']}\n\n"
            f"CASMI 2026 の自前の提出(Issue #{v['issue']})。土台は公開 Notebook "
            f"[{BASE_REF}](https://www.kaggle.com/code/{BASE_REF})(Public 0.531)。{v['note']}\n\n"
            "上流の作者への謝辞は、以降のセルの原文に残してある。コードの変更点は `competition/kaggle/frontier/build.py` に手順として置いた。\n"
        )
        nb["cells"][0] = {"cell_type": "markdown", "metadata": {}, "source": intro}
        slug = f"casmi26-f531-{name.replace('_', '-')}"
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{slug}.ipynb").write_text(
            json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8"
        )
        m = dict(meta)
        m.update(
            id=f"{OWNER}/{slug}",
            title=f"CASMI26 f531 {name}",
            code_file=f"{slug}.ipynb",
            is_private=True,
        )
        m.pop("id_no", None)
        (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2), encoding="utf8")
        print("built", name, "->", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variant", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    build(a.base, a.out, a.variant)
