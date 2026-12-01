"""Issue #7: decompose the local baseline's misses on the local CV.

Per molecule and scenario, the answer (all InChIKey14 aliases of its metric key) is located
in the baseline's *full* ranking of the 10 ppm candidate window:

  top1        answer at rank 1
  top2-25     answer at ranks 2..25
  beyond25    answer in the window but ranked below 25
  window-miss answer not in the window (mass / adduct annotation)

Rank-1 misses are split into `isomer` (rank-1 candidate has the answer's formula, i.e. the
same mass) and `other-formula`. In the `pool-absent` view the answer is removed from the
window (all sources) and we report how close the best remaining analog is (Tanimoto to the
answer) and where the ranker puts it - the headroom for candidate generation (#8).

Provenance columns are used here only to *describe* errors (ranker contract item 3).

Usage: python -m competition.analysis.error_taxonomy --cv data/cv --exp-id 7-error-decomposition
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

from competition.chem import neutral_mass
from competition.cv_suite import SCENARIOS, SETS, ExclusionPolicy, load_queries
from competition.eval_impl import METRIC
from competition.local_baseline import AnalogRanker
from harness.eval.run import ROOT, load_truth, write_metrics

CATS = ["top1", "top2-25", "beyond25", "window-miss"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_share(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k} ({k / n:.1%}, {lo:.0%}–{hi:.0%})" if n else "-"


def mass_bin(m: float | None) -> str:
    if m is None or not np.isfinite(m):
        return "unknown"
    for edge in (300, 500, 700, 900):
        if m < edge:
            return f"<{edge}"
    return ">=900"


def analyse(cv: Path, limit: int | None = None):
    ranker = AnalogRanker(cv)
    ranker.RETURN_KEYS = True
    ranker.MAX_OUT = 10**9
    policy = ExclusionPolicy.from_cv_dir(cv)
    mk = pd.read_parquet(cv / "mkeys.parquet")
    aliases = mk.groupby("mkey").inchikey14.apply(set).to_dict()
    mass_of = dict(zip(ranker.pool_key, ranker.pool_mass, strict=True))

    rows = []
    for name in SETS:
        q = load_queries(cv, name, limit)
        truth = load_truth(cv / "sets" / f"{name}_truth.csv")
        first = q.drop_duplicates("molecule_id").set_index("molecule_id")
        ranked = ranker.rank(q, list(SCENARIOS), policy)
        for mol, grp in q.groupby("molecule_id"):
            mkey = grp.mkey.iloc[0]
            alias = aliases.get(mkey, {grp.inchikey14.iloc[0]}) | {grp.inchikey14.iloc[0]}
            ms = [neutral_mass(a, b) for a, b in zip(grp.precursor_mz, grp.adduct, strict=True)]
            ms = [x for x in ms if x]
            m = float(np.median(ms)) if ms else None
            window = set(ranker.candidates(m)[0]) if m else set()
            ans_mass = next((mass_of[k] for k in alias if k in mass_of), None)
            for sc in SCENARIOS:
                keys = ranked[sc][mol]
                pos = next((i for i, k in enumerate(keys) if k in alias), None)
                if pos is None:
                    cat = "window-miss" if not (window & alias) else "beyond25"
                else:
                    cat = "top1" if pos == 0 else ("top2-25" if pos < 25 else "beyond25")
                r1_iso = None
                if cat != "top1" and keys and ans_mass is not None:
                    r1_iso = abs(mass_of.get(keys[0], -1) - ans_mass) < 1e-6
                analog_t, analog_rank = math.nan, math.nan
                if sc == "lib-absent" and keys:
                    afp = ranker.fp(next((k for k in alias if ranker.fp(k) is not None), mkey))
                    rest = [k for k in keys if k not in alias]
                    fps = [ranker.fp(k) for k in rest]
                    ok = [i for i, f in enumerate(fps) if f is not None]
                    if afp is not None and ok:
                        tan = DataStructs.BulkTanimotoSimilarity(afp, [fps[i] for i in ok])
                        j = int(np.argmax(tan))
                        analog_t, analog_rank = float(tan[j]), ok[j] + 1
                rows.append(
                    {
                        "set": name,
                        "scenario": sc,
                        "molecule_id": mol,
                        "cat": cat,
                        "rank": (pos + 1) if pos is not None else None,
                        "rank1_isomer": r1_iso,
                        "window_size": len(window),
                        "adduct": first.loc[mol, "adduct"],
                        "mass_bin": mass_bin(m),
                        "analog_tanimoto": analog_t,
                        "analog_rank": analog_rank,
                        "mkey": mkey,
                    }
                )
        del truth
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, np_table: Path | None) -> tuple[str, dict[str, float]]:
    out, scores = [], {}
    out.append("## 1. 区分ごとの内訳(件数、割合、95% Wilson 区間)\n")
    out.append("| セット | シナリオ | n | " + " | ".join(CATS) + " | MRR@25 |")
    out.append("|---|---|---:|" + "---:|" * len(CATS) + "---:|")
    for (s, sc), g in df.groupby(["set", "scenario"], sort=False):
        n = len(g)
        cells = [fmt_share(int((g.cat == c).sum()), n) for c in CATS]
        rr = g["rank"].where(g["rank"] <= 25)
        mrr = float((1.0 / rr).fillna(0).mean())
        out.append(f"| {s} | {sc} | {n} | " + " | ".join(cells) + f" | {mrr:.4f} |")
        for c in CATS:
            scores[f"{s}/{sc}/share_{c}"] = float((g.cat == c).mean())
        scores[f"{s}/{sc}/mrr@25"] = mrr

    out.append("\n## 2. rank 1 を外した分子のうち、rank 1 が同じ分子式の異性体だった割合\n")
    out.append("| セット | シナリオ | rank 1 を外した分子 | 同じ分子式(異性体) | 別の分子式 |")
    out.append("|---|---|---:|---:|---:|")
    for (s, sc), g in df.groupby(["set", "scenario"], sort=False):
        miss = g[(g.cat != "top1") & g.rank1_isomer.notna()]
        k = int(miss.rank1_isomer.astype(bool).sum())
        out.append(
            f"| {s} | {sc} | {len(miss)} | {fmt_share(k, len(miss))} | "
            f"{fmt_share(len(miss) - k, len(miss))} |"
        )
        scores[f"{s}/{sc}/rank1_miss_isomer_share"] = k / len(miss) if len(miss) else math.nan

    out.append("\n## 3. pool-absent: 正解をプールから外したとき、最も近い類縁体はどこにあるか\n")
    out.append(
        "lib-absent の順位から正解(別名を含む)を除き、正解との Tanimoto(Morgan r=2)が"
        "最大の候補を見る。\n"
    )
    out.append(
        "| セット | n | 最近傍 T の中央値 | T ≥ 0.7 | T ≥ 0.7 かつ25位以内 | 最近傍の順位の中央値 |"
    )
    out.append("|---|---:|---:|---:|---:|---:|")
    for s, g in df[df.scenario == "lib-absent"].groupby("set", sort=False):
        g = g.dropna(subset=["analog_tanimoto"])
        n = len(g)
        hi = g.analog_tanimoto >= 0.7
        top = hi & (g.analog_rank <= 25)
        out.append(
            f"| {s} | {n} | {g.analog_tanimoto.median():.2f} | {fmt_share(int(hi.sum()), n)} | "
            f"{fmt_share(int(top.sum()), n)} | {g.analog_rank.median():.0f} |"
        )
        scores[f"{s}/pool-absent/analog_t07_share"] = float(hi.mean()) if n else math.nan

    out.append("\n## 4. lib-absent で25位以内に正解がない分子(beyond25 + window-miss)の内訳\n")
    la = df[df.scenario == "lib-absent"].copy()
    la["miss"] = la.cat.isin(["beyond25", "window-miss"])
    for col in ["adduct", "mass_bin"]:
        out.append(f"\n**{col} 別**(セットごと。n ≥ 10 の水準のみ)\n")
        out.append(f"| セット | {col} | n | 25位圏外の割合 |")
        out.append("|---|---|---:|---:|")
        for (s, v), g in la.groupby(["set", col], sort=True):
            if len(g) >= 10:
                out.append(f"| {s} | {v} | {len(g)} | {fmt_share(int(g.miss.sum()), len(g))} |")
    if np_table is not None and np_table.exists():
        npt = pd.read_parquet(np_table, columns=["ik14", "np_pathway"]).dropna()
        path = dict(zip(npt.ik14, npt.np_pathway, strict=True))
        g0 = la[la.set == "val_np"].copy()
        g0["pathway"] = g0.mkey.map(path).fillna("(不明)").str.split("|").str[0]
        out.append("\n**val_np の NP 生合成経路別**(NPClassifier。説明のためだけに使う)\n")
        out.append("| 経路 | n | 25位圏外の割合 |")
        out.append("|---|---:|---:|")
        for v, g in g0.groupby("pathway"):
            if len(g) >= 8:
                out.append(f"| {v} | {len(g)} | {fmt_share(int(g.miss.sum()), len(g))} |")
    return "\n".join(out), scores


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, default=Path("data/cv"))
    p.add_argument("--np-table", type=Path, default=None)
    p.add_argument("--exp-id", default="7-error-decomposition")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    df = analyse(args.cv, args.limit)
    art = ROOT / "experiments" / args.exp_id / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    df.to_csv(art / "per_molecule.csv", index=False)
    text, scores = report(df, args.np_table)
    (ROOT / "experiments" / args.exp_id / "taxonomy.md").write_text(
        text + "\n", encoding="utf-8", newline="\n"
    )
    print(text)
    cv = float(
        np.mean(
            [
                scores[f"val_big/{sc}/{METRIC.name}"]
                for sc in SCENARIOS
                if f"val_big/{sc}/{METRIC.name}" in scores
            ]
        )
    )
    if not args.limit:
        write_metrics(
            args.exp_id, METRIC, cv, scores, "diagnostic: local AnalogRanker, no model change"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
