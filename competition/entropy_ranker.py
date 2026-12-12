"""Issue #21: AnalogRanker whose neighbours are chosen and weighted by entropy similarity.

Pre-registered main arm (DS review, round 1): take the top `K_COSINE` cosine neighbours from
the PR #16 index, re-score them with the public pipeline's entropy similarity
(competition/entropy.py, unchanged), keep the top `K` by entropy and use the entropy
similarity as the neighbour weight. Everything else (candidates, Tanimoto voting) is the
baseline's.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from competition.entropy import compute_entropy_similarity
from competition.local_baseline import AnalogRanker
from competition.spectra import take_rows


def _entropy_batch(args):
    q, refs = args
    return [compute_entropy_similarity(q[0], q[1], r[0], r[1]) for r in refs]


class EntropyAnalogRanker(AnalogRanker):
    K_COSINE = 100

    def __init__(self, cv_dir: Path | str, train_path: Path | str | None = None):
        super().__init__(cv_dir)
        self.train_path = Path(train_path) if train_path else Path(cv_dir).parent / "train.parquet"

    def neighbours(self, queries: pd.DataFrame, scenarios: list[str], policy):
        found = list(self.cosine_rows(queries, scenarios, policy, self.K_COSINE))
        q_rows = queries.row_id.values
        ref_rows = np.unique(np.concatenate([r for _, _, r, _ in found] + [q_rows]))
        peaks = take_rows(
            self.train_path, ref_rows, ["ms2_mzs", "ms2_normalized_intensities"]
        ).set_index("row_id")

        def arr(r):
            return (
                np.asarray(peaks.at[r, "ms2_mzs"], dtype=np.float64),
                np.asarray(peaks.at[r, "ms2_normalized_intensities"], dtype=np.float64),
            )

        # one entropy evaluation per (query row, reference row) pair, shared by scenarios
        pairs: dict[int, set[int]] = defaultdict(set)
        for _, qi, rows, _ in found:
            pairs[int(queries.row_id[qi])].update(int(r) for r in rows)
        order = sorted(pairs)
        tasks = [(arr(q), [arr(r) for r in sorted(pairs[q])]) for q in order]
        workers = max(1, (os.cpu_count() or 2) - 2)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_entropy_batch, tasks, chunksize=8))
        ent = {
            (q, r): s
            for q, res in zip(order, results, strict=True)
            for r, s in zip(sorted(pairs[q]), res, strict=True)
        }

        for sc, qi, rows, _ in found:
            q = int(queries.row_id[qi])
            e = np.array([ent[(q, int(r))] for r in rows])
            top = np.argsort(-e, kind="stable")[: self.K]
            top = top[e[top] > 0]
            yield sc, qi, self.row_key[rows[top]], e[top]
