"""#81 の確認: f531-CV(#78)の出力に、足すセルそのものをかけて、押し下げ・拾いの件数を数える。

隠しテストの状況とは違う(この集合は正解が必ず知識表にあり、弱い群の2〜25位にも正解が入る)ので、
採否の根拠にはしない。セルの配線(弱い群の取得、窓、重複の除去、1位の保持)が実データで動くことの確認と、
押し下げ(損)と拾い(得)の件数の確認に使う。

python experiments/81-pop-fill/replay.py --cv-out <dir>/cv_out \
    --np-table data/ext/natural_products.parquet
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from competition.eval_impl import METRIC
from competition.kaggle.pop_fill import build as pf_build
from harness.eval.run import write_metrics


def run_cell(cv_out: Path, np_table: Path, params: dict, weak: set[str]) -> dict[str, list[str]]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        kt = tmp / "input" / "datasets" / "x" / "casmi26-natural-product-knowledge-table"
        kt.mkdir(parents=True)
        (kt / "natural_products.parquet").write_bytes(np_table.read_bytes())
        comp, work = tmp / "comp", tmp / "work"
        comp.mkdir()
        work.mkdir()
        shutil.copy(cv_out / "cv_test.parquet", comp / "test.parquet")
        for f in ("submission.csv", "frozen_candidate_evidence.parquet"):
            shutil.copy(cv_out / f, work / f)
        src = pf_build.cell_source(**params)
        src = src.replace("/kaggle/input", (tmp / "input").as_posix())
        src = src.replace("work='/kaggle/working'", f"work={work.as_posix()!r}")
        ns = {"IS_RERUN": True, "NB_T0": time.time(), "COMP": comp, "_weak_group": lambda w: weak}
        exec(compile(src, "fill_cell", "exec"), ns)  # noqa: S102
        audit = json.loads((work / "pop_fill_audit.json").read_text())
        res = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    keys = ("n_weak", "probe_lists", "lists_changed", "candidates_inserted", "reason")
    print({k: audit.get(k) for k in keys})
    return to_lists(res)


def to_lists(df: pd.DataFrame) -> dict[str, list[str]]:
    rows = zip(df.molecule_id, df.smiles, strict=True)
    return {str(m): [t for t in x.split(";") if t] for m, x in rows}


def rr(lists: dict[str, list[str]], truth: dict[str, str], m: str) -> float:
    r = METRIC.rank_of_answer(lists[m], truth[m])
    return 1.0 / r if r else 0.0


def rr_by_rank(
    lists: dict[str, list[str]], truth: dict[str, str], mids: set[str]
) -> dict[str, float]:
    """Sum of reciprocal ranks (over `mids`) split into rank 1, rank 2, ranks 3-25."""
    out = {"r1": 0.0, "r2": 0.0, "r3_25": 0.0}
    for m in mids:
        r = METRIC.rank_of_answer(lists[m], truth[m])
        if r == 1:
            out["r1"] += 1.0
        elif r == 2:
            out["r2"] += 0.5
        elif r:
            out["r3_25"] += 1.0 / r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-out", type=Path, required=True)
    ap.add_argument("--np-table", type=Path, required=True)
    ap.add_argument("--exp-id", default="81-pop-fill")
    a = ap.parse_args()
    truth_df = pd.read_csv(a.cv_out / "truth.csv", dtype=str)
    truth = dict(zip(truth_df.molecule_id, truth_df.normalized_smiles, strict=True))
    weak = set(json.loads((a.cv_out / "weak_group.json").read_text()))
    base_df = pd.read_csv(a.cv_out / "submission.csv", dtype=str, keep_default_na=False)
    base = to_lists(base_df)
    n = len(truth)
    ids = set(truth)

    def mrr(lists):
        return float(METRIC(lists, truth)[METRIC.name])

    scores = {"f531/mrr@25": mrr(base)}
    rows = []
    print(f"f531: MRR {scores['f531/mrr@25']:.4f}  n={n}  weak={len(weak & ids)}")
    mass = rr_by_rank(base, truth, weak & ids)
    print(
        f"f531 weak lists: sum of RR by rank (r1 {mass['r1']:.1f}, r2 {mass['r2']:.1f}, "
        f"r3-25 {mass['r3_25']:.2f}) over {len(weak & ids)} lists"
    )
    scores.update({f"f531/weak_rr_{k}": v for k, v in mass.items()})
    for name, v in pf_build.VARIANTS.items():
        new = run_cell(a.cv_out, a.np_table, v["params"], weak)
        s = mrr(new)
        d = np.array([rr(new, truth, m) - rr(base, truth, m) for m in truth])
        gained = int((d > 1e-9).sum())
        lost = int((d < -1e-9).sum())
        r1 = sum(new[m][0] != base[m][0] for m in truth)
        print(
            f"{name}: MRR {s:.4f} ({s - scores['f531/mrr@25']:+.4f})  molecules up {gained} / "
            f"down {lost}  gain {d[d > 0].sum() / n:+.4f} loss {d[d < 0].sum() / n:+.4f}  "
            f"rank-1 changed {r1}"
        )
        scores.update(
            {
                f"{name}/mrr@25": s,
                f"{name}/up": gained,
                f"{name}/down": lost,
                f"{name}/gain": float(d[d > 0].sum() / n),
                f"{name}/loss": float(d[d < 0].sum() / n),
                f"{name}/rank1_changed": r1,
            }
        )
        rows.append(name)
    note = (
        "replay of the added cell on the f531-CV external set (186 molecules); not the hidden "
        "regime (answers are always in the table; weak lists hold answers at ranks 2-25). "
        "cv = f531 as is"
    )
    flat = {k: float(v) for k, v in scores.items()}
    write_metrics(a.exp_id, METRIC, scores["f531/mrr@25"], flat, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
