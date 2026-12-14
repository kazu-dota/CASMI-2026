"""enveda-180 の異なる分子式から、近接質量の二択と校正用標本を作る。"""

import numpy as np
import pandas as pd

from competition.analysis.mass_calibration.rules import describe


def pairs(train, excluded):
    data = pd.read_parquet(
        train,
        filters=[("ingest_lib", "=", "enveda-180")],
        columns=["inchikey14", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz"],
    )
    # #95 and #97 used formulas with multiple [M+H]+ structures from this source.
    pos = data[data.adduct == "[M+H]+"].drop_duplicates(["molecular_formula", "inchikey14"])
    unique = pos[~pos.molecular_formula.duplicated(keep=False)]
    pool = []
    for row in unique.itertuples():
        item = describe(row.normalized_smiles)
        if item and item[0] == row.molecular_formula and item[0] not in excluded:
            pool.append((item[1], row.inchikey14, row.normalized_smiles))
    pool.sort()
    rng = np.random.default_rng(99)
    used = set()
    selected = []
    for i in rng.permutation(len(pool) - 1):
        a, b = pool[i], pool[i + 1]
        if a[1] in used or b[1] in used or not 1 <= 1e6 * (b[0] / a[0] - 1) <= 10:
            continue
        used.update([a[1], b[1]])
        selected.append((a, b))
        if len(selected) == 2000:
            break
    if len(selected) != 2000 or len(used) != 4000:
        raise ValueError("not enough disjoint formulas")
    data = data[data.inchikey14.isin(used)].copy()
    for start in range(0, len(selected), 200):
        ids, truth, rows, clean, noisy = {}, {}, {}, {}, {}
        corrupt = set(rng.choice(100, 20, replace=False))
        for j, pair in enumerate(selected[start : start + 200]):
            m = f"pair_{start + j}"
            k = rng.integers(2)
            target, other = pair[k], pair[1 - k]
            ids[target[1]] = m
            if j < 100:
                clean[m] = target[0]
                noisy[m] = other[0] if j in corrupt else target[0]
            else:
                truth[m] = target[2]
                rows[m] = [pair[0][2], pair[1][2]]
        subset = data[data.inchikey14.isin(ids)].copy()
        subset["molecule_id"] = subset.inchikey14.map(ids)
        yield subset, rows, truth, clean, noisy
