"""Issue #13: tune query-side preprocessing for the pipeline's entropy similarity.

Tuning set (DS review condition): molecules present both in enveda-180 (timsTOF) and in
another public library, minus every CV molecule (cv_suite.heldout_keys). Query = one
enveda-180 spectrum per molecule; reference = the whole train library with the molecule's
enveda-180 spectra hidden (lib-present seen from a timsTOF query).

For each query the top N_NEIGH cosine neighbours (index of PR #16) are re-scored with the
pipeline's own entropy similarity (competition/entropy.py, tolerance 0.01 Da) after the
query is preprocessed with (noise threshold tau, top-k peaks). Reference spectra are left
as they are (the pipeline's index is not rebuilt). Score: hit@1 / MRR@N of the first
neighbour whose metric key equals the query's.

Usage: python -m competition.analysis.entropy_tuning --data data --cv data/cv
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from competition.cv_data import metric_keys
from competition.cv_suite import ExclusionPolicy, heldout_keys
from competition.entropy import compute_entropy_similarity
from competition.spectra import load_index, take_rows

SEED = 20261213
N_NEIGH = 50
BASELINE = (0.01, None)  # pipeline default: 1 % noise filter, all peaks
GRID = [(t, k) for t in (0.01, 0.02, 0.05, 0.10) for k in (None, 50, 20, 10)]
QUERY_LIB = "enveda-180"


def preprocess(mz: np.ndarray, it: np.ndarray, tau: float, k: int | None):
    if len(it) == 0:
        return mz, it
    keep = it >= tau * it.max()
    mz, it = mz[keep], it[keep]
    if k is not None and len(it) > k:
        top = np.argsort(-it)[:k]
        top.sort()
        mz, it = mz[top], it[top]
    return mz, it


def _score_query(args):
    q_mz, q_it, neigh, correct = args
    out = []
    for tau, k in GRID:
        mz, it = preprocess(q_mz, q_it, tau, k)
        sims = np.array([compute_entropy_similarity(mz, it, n_mz, n_it) for n_mz, n_it in neigh])
        order = np.argsort(-sims, kind="stable")
        hits = np.flatnonzero(correct[order])
        rank = int(hits[0]) + 1 if len(hits) else None
        out.append(rank)
    return out


def build_queries(meta: pd.DataFrame, cv: Path) -> pd.DataFrame:
    held = heldout_keys(cv)
    e = meta.ingest_lib == QUERY_LIB
    other = ~meta.ingest_lib.isin([QUERY_LIB, "enveda-np-examples"])
    common = (set(meta.mkey[e]) & set(meta.mkey[other])) - held
    cand = meta[e & meta.mkey.isin(common)]
    rng = np.random.default_rng(SEED)
    rows = [int(g.index[rng.integers(len(g))]) for _, g in cand.groupby("mkey", sort=True)]
    return meta.loc[rows, ["mkey", "ionization_mode"]].assign(row_id=rows)


def neighbours(meta, ref, queries, policy) -> dict[int, np.ndarray]:
    out = {}
    for mode, qdf in queries.groupby("ionization_mode"):
        rows = np.flatnonzero(meta.ionization_mode.values == mode)
        mat = ref[rows]
        local = np.full(len(meta), -1, dtype=np.int64)
        local[rows] = np.arange(len(rows))
        for start in range(0, len(qdf), 64):
            sub = qdf.iloc[start : start + 64]
            sims = (mat @ ref[sub.row_id.values].T).toarray()
            for j, (r, key) in enumerate(zip(sub.row_id, sub.mkey, strict=True)):
                s = sims[:, j]
                masked = local[policy.rows_to_mask(key, QUERY_LIB, "lib-present")]
                s[masked[masked >= 0]] = 0.0
                top = np.argpartition(-s, N_NEIGH)[:N_NEIGH]
                top = top[np.argsort(-s[top])]
                out[r] = rows[top[s[top] > 0]]
    return out


def bootstrap_ci(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cv", type=Path, default=Path("data/cv"))
    p.add_argument("--out", type=Path, default=Path("experiments/13-entropy-query-preproc"))
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    meta, ref = load_index(args.cv)
    meta["mkey"] = metric_keys(meta, args.cv)
    policy = ExclusionPolicy.from_cv_dir(args.cv)
    queries = build_queries(meta, args.cv)
    if args.limit:
        queries = queries.iloc[: args.limit]
    print(f"[tune] {len(queries)} queries", flush=True)
    neigh = neighbours(meta, ref, queries, policy)
    need = np.unique(np.concatenate([queries.row_id.values, *neigh.values()]))
    peaks = take_rows(
        args.data / "train.parquet", need, ["ms2_mzs", "ms2_normalized_intensities"]
    ).set_index("row_id")
    print(f"[tune] fetched peaks for {len(need)} spectra", flush=True)

    def arr(r):
        return (
            np.asarray(peaks.at[r, "ms2_mzs"], dtype=np.float64),
            np.asarray(peaks.at[r, "ms2_normalized_intensities"], dtype=np.float64),
        )

    tasks, cos_rank = [], []
    for r, key in zip(queries.row_id, queries.mkey, strict=True):
        nb = neigh[r]
        correct = meta.mkey.values[nb] == key
        hits = np.flatnonzero(correct)
        cos_rank.append(int(hits[0]) + 1 if len(hits) else None)
        tasks.append((*arr(r), [arr(x) for x in nb], correct))
    workers = max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        ranks = list(ex.map(_score_query, tasks, chunksize=16))

    def rr(rs):
        return np.array([1.0 / x if x else 0.0 for x in rs])

    def h1(rs):
        return np.array([1.0 if x == 1 else 0.0 for x in rs])

    base_i = GRID.index(BASELINE)
    base_h1 = h1([r[base_i] for r in ranks])
    base_rr = rr([r[base_i] for r in ranks])
    rows = [
        {
            "config": "cosine (PR #16 index)",
            "hit@1": h1(cos_rank).mean(),
            "mrr": rr(cos_rank).mean(),
            "d_hit@1": np.nan,
            "ci": "",
        }
    ]
    for i, (t, k) in enumerate(GRID):
        hh = h1([r[i] for r in ranks])
        lo, hi = bootstrap_ci(hh - base_h1)
        rows.append(
            {
                "config": f"entropy tau={t} k={k or 'all'}"
                + (" (baseline)" if i == base_i else ""),
                "hit@1": hh.mean(),
                "mrr": rr([r[i] for r in ranks]).mean(),
                "d_hit@1": (hh - base_h1).mean(),
                "ci": f"[{lo:+.3f}, {hi:+.3f}]",
            }
        )
    tab = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    md = tab.to_markdown(index=False, floatfmt=".4f")
    (args.out / "tuning.md").write_text(
        f"n = {len(queries)} queries, N_NEIGH = {N_NEIGH}\n\n{md}\n", encoding="utf-8", newline="\n"
    )
    (args.out / "artifacts").mkdir(exist_ok=True)
    (args.out / "artifacts" / "ranks.json").write_text(
        json.dumps({"grid": GRID, "ranks": ranks, "cosine": cos_rank, "base_mrr": base_rr.mean()})
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
