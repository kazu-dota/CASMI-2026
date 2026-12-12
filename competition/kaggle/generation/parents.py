"""スペクトルのピークと中性損失を併用し、変換表に依存せずに親を探す。"""

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

PROTON = 1.007276
ADDUCT = {"[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823}
COLS = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def features(frame, query):
    """0.04 Da 刻み。隣のビンも半分の重みで照合する。"""
    masses, weights, offsets = [], [], [0]
    for p, m, w in frame[COLS[1:]].itertuples(index=False, name=None):
        m, w = np.asarray(m), np.asarray(w)
        use = (m > 30) & (m < p - 1) & (w > 0)
        m, w = m[use], w[use]
        if len(w) > 24:
            ix = np.argpartition(-w, 24)[:24]
            m, w = m[ix], w[ix]
        bins = np.rint(np.concatenate([m, 3000 + p - m]) * 25).astype(np.int32)
        v = np.sqrt(w.astype(float))
        v /= max(np.linalg.norm(v), 1e-12)
        vals = np.concatenate([v, 0.65 * v])
        if query:
            bins = np.concatenate([bins, bins - 1, bins + 1])
            vals = np.concatenate([vals, vals * 0.5, vals * 0.5])
        masses.append(bins)
        weights.append(vals)
        offsets.append(offsets[-1] + len(bins))
    return csr_matrix(
        (np.concatenate(weights).astype("f"), np.concatenate(masses), offsets),
        shape=(len(frame), 160000),
    )


def find_parents(train, test, deadline=float("inf")):
    # 構造ごと、付加体ごとにピークが多い代表1本。検証用の天然物は丸ごと除外。
    info = pd.read_parquet(
        train, columns=["adduct", "ingest_lib", "inchikey14", "num_peaks", "precursor_mz"]
    )
    test = test[test.adduct.isin(ADDUCT) & test.precursor_mz.between(40, 2000)]
    keep = info[
        ~info.ingest_lib.isin(["enveda-180", "enveda-np-examples"])
        & info.adduct.isin(test.adduct.unique())
        & info.precursor_mz.between(40, 2200)
        & (info.num_peaks >= 4)
    ]
    ix = keep.groupby(["inchikey14", "adduct"], observed=True).num_peaks.idxmax()
    mask = np.zeros(len(info), dtype=bool)
    mask[ix.to_numpy()] = True
    del info, keep
    queries = {
        a: (q, features(q, True).T.tocsr()) for a, q in test.groupby("adduct", observed=True)
    }
    found = defaultdict(dict)
    start = 0
    for batch in pq.ParquetFile(train).iter_batches(
        batch_size=16384, columns=COLS + ["normalized_smiles"]
    ):
        if time.time() > deadline:
            raise TimeoutError("parent search")
        active = mask[start : start + len(batch)]
        start += len(batch)
        if not active.any():
            continue
        data = batch.filter(active).to_pandas()
        for adduct, ref in data.groupby("adduct", observed=True):
            q, mat = queries[adduct]
            scores = (features(ref, False) @ mat).toarray()
            prec = ref.precursor_mz.to_numpy()
            smi = ref.normalized_smiles.to_numpy()
            for j, (mid, p) in enumerate(
                q[["molecule_id", "precursor_mz"]].itertuples(index=False, name=None)
            ):
                dif = np.abs(prec - p)
                values = scores[:, j]
                # 同じ前駆体の既知構造を親にしない。
                ok = np.flatnonzero((values >= 0.18) & (dif > 0.05) & (dif < 350))
                if len(ok) > 40:
                    ok = ok[np.argpartition(-values[ok], 40)[:40]]
                if len(ok):
                    pool = found[str(mid)]
                    for k in ok:
                        pool[smi[k]] = max(pool.get(smi[k], 0), float(values[k]))
                    if len(pool) > 120:
                        found[str(mid)] = dict(
                            sorted(pool.items(), key=lambda x: (-x[1], x[0]))[:40]
                        )
    return {m: sorted(pool.items(), key=lambda x: (-x[1], x[0]))[:40] for m, pool in found.items()}
