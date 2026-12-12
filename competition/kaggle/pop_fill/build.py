"""公開 0.531 の土台 Notebook(f531)の最後に、弱い群の空き枠を登録数プローブの候補で埋めるセルを足す(#81)。

使い方:
  kaggle kernels pull easonyanyan/casmi26-v75-san531 -p <work>/base -m
  python -m competition.kaggle.pop_fill.build --base <work>/base --out <work>/out [--variant v1 v2 v3]
  kaggle kernels push -p <work>/out/<name>

土台の Notebook(公開コード)はコミットしない。ここには変更の手順だけを置く。
セルに埋め込むのは competition/pop_probe.py と competition/pop_fill.py(どちらも RDKit なし)。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from competition.kaggle.frontier.build import BASE_REF, OWNER, SWAP_HEAD, _find

HERE = Path(__file__).parent
COMPETITION = HERE.parents[1]
CELL_PATH = HERE / "fill_cell.py"


def inline(path: Path) -> str:
    """exec で名前空間に読み込める形にする: `from __future__` 行と、スクリプト用の main を落とす。"""
    lines = [
        ln
        for ln in path.read_text(encoding="utf8").splitlines()
        if not ln.startswith("from __future__")
    ]
    cut = next(
        (i for i, ln in enumerate(lines) if ln.startswith('if __name__ == "__main__":')), None
    )
    if cut is not None:
        lines = lines[:cut]
    return "\n".join(lines) + "\n"


def cell_source(weak_keep: int, weak_k: int, other_keep: int | None, other_k: int) -> str:
    src = CELL_PATH.read_text(encoding="utf8")
    fills = {
        "#POP_PROBE_SRC#": repr(inline(COMPETITION / "pop_probe.py")),
        "#POP_FILL_SRC#": repr(inline(COMPETITION / "pop_fill.py")),
        "#WEAK_KEEP#": repr(int(weak_keep)),
        "#WEAK_K#": repr(int(weak_k)),
        "#OTHER_KEEP#": repr(other_keep if other_keep is None else int(other_keep)),
        "#OTHER_K#": repr(int(other_k)),
    }
    for key, val in fills.items():
        assert src.count(key) == 1, key
        src = src.replace(key, val)
    return src


VARIANTS = {
    "v1": dict(
        title="CASMI26 f531 + popularity fill (weak lists, ranks 2-13)",
        params=dict(weak_keep=1, weak_k=12, other_keep=None, other_k=8),
        note="弱い群の2〜13位を、登録数プローブの候補に替える。1位は変えない。",
    ),
    "v2": dict(
        title="CASMI26 f531 + popularity fill (weak lists, ranks 3-14)",
        params=dict(weak_keep=2, weak_k=12, other_keep=None, other_k=8),
        note="弱い群の2位を残し、3〜14位を登録数プローブの候補に替える。1位は変えない。",
    ),
    "v3": dict(
        title="CASMI26 f531 + popularity fill (weak 2-13, other 6-13)",
        params=dict(weak_keep=1, weak_k=12, other_keep=5, other_k=8),
        note="V1 に加えて、弱くない群の6〜13位も登録数プローブの候補に替える。1位は変えない。",
    ),
}


def add_cell(cells: list, params: dict) -> None:
    """swap セルの後、最後の確認セルの前に足す。"""
    i = _find(cells, SWAP_HEAD)
    cells.insert(
        i + 1,
        {
            "cell_type": "code",
            "metadata": {},
            "source": cell_source(**params),
            "outputs": [],
            "execution_count": None,
        },
    )


def build(base_dir: Path, out_dir: Path, names: list[str]) -> None:
    nb0 = json.loads(next(base_dir.glob("*.ipynb")).read_text(encoding="utf8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf8"))
    for name in names:
        v = VARIANTS[name]
        nb = copy.deepcopy(nb0)
        add_cell(nb["cells"], v["params"])
        intro = (
            f"# {v['title']}\n\n"
            f"CASMI 2026 の自前の提出(Issue #81)。土台は公開 Notebook "
            f"[{BASE_REF}](https://www.kaggle.com/code/{BASE_REF})(Public 0.531)。{v['note']}\n\n"
            "弱い群(ライブラリ一致が弱い正イオンのリスト)は、2〜25位にほとんど正解が入らない。その枠を、"
            "質量の窓内の天然物を PubChem の登録物質数順に並べた候補(Public 0.165 を出したプローブ)で埋める。\n"
            "上流の作者への謝辞は、以降のセルの原文に残してある。変更点は `competition/kaggle/pop_fill/` に手順として置いた。\n"
        )
        nb["cells"][0] = {"cell_type": "markdown", "metadata": {}, "source": intro}
        slug = f"casmi26-f531-popfill-{name}"
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{slug}.ipynb").write_text(
            json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8"
        )
        m = dict(meta)
        m.update(
            id=f"{OWNER}/{slug}",
            title=f"CASMI26 f531 popfill {name}",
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
