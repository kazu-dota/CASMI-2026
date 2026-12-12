"""Local baseline ranker: mass filter -> spectral neighbours -> structural analog voting.

1. Candidates: every train structure whose monoisotopic mass is within `PPM` of the
   query's neutral mass (from precursor m/z and adduct).
2. Neighbours: the `K` most cosine-similar reference spectra (same ionisation mode),
   after hiding the rows the scenario forbids.
3. Score(candidate) = max over neighbours of cosine x Tanimoto(candidate, neighbour
   structure). A neighbour that *is* the candidate (lib-present) gives Tanimoto 1.
   Spectra of one molecule are combined by taking the maximum score.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from competition.chem import formula_mass, neutral_mass
from competition.spectra import load_index

MODES = ("positive", "negative")


class AnalogRanker:
    K = 30
    PPM = 10.0
    MAX_OUT = 25
    RETURN_KEYS = False  # analysis: return InChIKey14s instead of SMILES
    CHUNK = 64

    def __init__(self, cv_dir: Path | str):
        self.meta, self.ref = load_index(Path(cv_dir))
        m = self.meta
        self.row_key = m.inchikey14.values
        self.mode_rows = {md: np.flatnonzero(m.ionization_mode.values == md) for md in MODES}
        self.mats = {md: self.ref[rows] for md, rows in self.mode_rows.items()}
        self.local = {}
        for md, rows in self.mode_rows.items():
            loc = np.full(len(m), -1, dtype=np.int64)
            loc[rows] = np.arange(len(rows))
            self.local[md] = loc

        pool_path = Path(cv_dir) / "pool.parquet"
        if pool_path.exists():  # shared candidate pool written by competition.cv_data
            s = pd.read_parquet(pool_path).sort_values("mass")
        else:
            s = m.dropna(subset=["inchikey14", "normalized_smiles"]).drop_duplicates("inchikey14")
            s = s.assign(mass=s.molecular_formula.map(formula_mass)).dropna(subset=["mass"])
            s = s.rename(columns={"inchikey14": "key14", "normalized_smiles": "smiles"})
            s = s.sort_values("mass")
        self.pool_key = s.key14.values
        self.pool_mass = s.mass.values
        self.smiles_of = dict(zip(s.key14, s.smiles, strict=True))
        # neighbour structures come from train rows; make sure their SMILES are known
        t = m.dropna(subset=["inchikey14", "normalized_smiles"]).drop_duplicates("inchikey14")
        for k, smi in zip(t.inchikey14, t.normalized_smiles, strict=True):
            self.smiles_of.setdefault(k, smi)
        self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._fp: dict[str, object] = {}

    # --- helpers -------------------------------------------------------------------------

    def fp(self, key: str):
        if key not in self._fp:
            mol = Chem.MolFromSmiles(self.smiles_of.get(key, "") or "")
            self._fp[key] = self._gen.GetFingerprint(mol) if mol is not None else None
        return self._fp[key]

    def candidates(self, mass: float) -> tuple[np.ndarray, np.ndarray]:
        tol = mass * self.PPM * 1e-6
        lo, hi = np.searchsorted(self.pool_mass, [mass - tol, mass + tol])
        return self.pool_key[lo:hi], np.abs(self.pool_mass[lo:hi] - mass) / mass * 1e6

    def cosine_rows(self, queries: pd.DataFrame, scenarios: list[str], policy, k: int):
        """Yield (scenario, query index, global row ids, cosine sims) of the top-k neighbours."""
        for md, qdf in queries.groupby("ionization_mode"):
            if md not in self.mats:
                continue
            mat = self.mats[md]
            for start in range(0, len(qdf), self.CHUNK):
                sub = qdf.iloc[start : start + self.CHUNK]
                sims = (mat @ self.ref[sub.row_id.values].T).toarray()
                for j, (qi, row) in enumerate(sub.iterrows()):
                    for sc in scenarios:
                        s = sims[:, j].copy()
                        masked = self.local[md][policy.rows_to_mask(row.mkey, row.query_lib, sc)]
                        s[masked[masked >= 0]] = 0.0
                        kk = min(k, len(s) - 1)
                        top = np.argpartition(-s, kk)[:kk]
                        top = top[s[top] > 0]
                        yield sc, qi, self.mode_rows[md][top], s[top]

    def neighbours(self, queries: pd.DataFrame, scenarios: list[str], policy):
        """Yield (scenario, query index, neighbour keys, sims)."""
        for sc, qi, rows, sims in self.cosine_rows(queries, scenarios, policy, self.K):
            yield sc, qi, self.row_key[rows], sims

    # --- ranking -------------------------------------------------------------------------

    def rank(self, queries: pd.DataFrame, scenarios: list[str], policy) -> dict:
        neigh: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for sc, qi, keys, sims in self.neighbours(queries, scenarios, policy):
            best = neigh[(sc, queries.molecule_id[qi])]
            for key, sim in zip(keys, sims, strict=True):
                if key is not None and sim > best.get(key, 0.0):
                    best[key] = float(sim)

        masses, mkeys = {}, {}
        for mol, grp in queries.groupby("molecule_id"):
            ms = [neutral_mass(mz, a) for mz, a in zip(grp.precursor_mz, grp.adduct, strict=True)]
            ms = [x for x in ms if x]
            masses[mol] = float(np.median(ms)) if ms else None
            mkeys[mol] = grp.mkey.iloc[0]

        out: dict[str, dict[str, list[str]]] = {sc: {} for sc in scenarios}
        for sc in scenarios:
            for mol, mass in masses.items():
                drop = policy.pool_keys_to_drop(mkeys[mol], sc)
                out[sc][mol] = self._score(mass, neigh.get((sc, mol), {}), drop)
        return out

    def _score(
        self, mass: float | None, neighbours: dict[str, float], drop: frozenset[str] = frozenset()
    ) -> list[str]:
        if mass is None:
            return []
        keys, ppm = self.candidates(mass)
        if drop:
            keep = np.array([k not in drop for k in keys], dtype=bool)
            keys, ppm = keys[keep], ppm[keep]
        if len(keys) == 0:
            return []
        fps = [self.fp(k) for k in keys]
        valid = np.array([f is not None for f in fps])
        keys, ppm = keys[valid], ppm[valid]
        fps = [f for f in fps if f is not None]
        score = np.zeros(len(keys))
        top = sorted(neighbours.items(), key=lambda kv: -kv[1])[: self.K]
        for nkey, sim in top:
            nfp = self.fp(nkey)
            if nfp is None:
                continue
            tan = np.asarray(DataStructs.BulkTanimotoSimilarity(nfp, fps))
            np.maximum(score, sim * tan, out=score)
        order = np.lexsort((ppm, -score))[: self.MAX_OUT]
        if self.RETURN_KEYS:
            return list(keys[order])
        return [self.smiles_of[k] for k in keys[order]]
