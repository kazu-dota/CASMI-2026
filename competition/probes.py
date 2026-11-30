"""Leak probes for the local CV: rankers that deliberately break the ranker contract.

They are not models. Their scores show how much a forbidden signal alone is worth on the
CV, so a real ranker that drifts towards it can be spotted (cv_suite contract item 3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from competition.chem import neutral_mass


class TrainPriorRanker:
    """No spectra: candidates in the 10 ppm window, train structures first, then by ppm."""

    PPM = 10.0
    MAX_OUT = 25

    def __init__(self, cv_dir: Path | str):
        cv_dir = Path(cv_dir)
        pool = pd.read_parquet(cv_dir / "pool.parquet").sort_values("mass")
        train_keys = set(
            pd.read_parquet(cv_dir / "meta.parquet", columns=["inchikey14"]).inchikey14
        )
        self.key = pool.key14.values
        self.smiles = pool.smiles.values
        self.mass = pool.mass.values
        self.in_train = np.array([k in train_keys for k in self.key])

    def rank(self, queries: pd.DataFrame, scenarios: list[str], policy) -> dict:
        preds = {}
        for mol, grp in queries.groupby("molecule_id"):
            ms = [neutral_mass(mz, a) for mz, a in zip(grp.precursor_mz, grp.adduct, strict=True)]
            ms = [x for x in ms if x]
            if not ms:
                preds[mol] = []
                continue
            m = float(np.median(ms))
            lo, hi = np.searchsorted(
                self.mass, [m * (1 - self.PPM * 1e-6), m * (1 + self.PPM * 1e-6)]
            )
            ppm = np.abs(self.mass[lo:hi] - m)
            order = np.lexsort((ppm, ~self.in_train[lo:hi]))[: self.MAX_OUT]
            preds[mol] = list(self.smiles[lo:hi][order])
        return {sc: preds for sc in scenarios}
