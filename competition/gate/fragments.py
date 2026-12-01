"""Bond-cleavage fragments and peak explanation for comparing two candidates (Issue #9).

Fragments: every connected piece obtained by cutting up to two single bonds (ring bonds
only in pairs, so a ring can open). Ion m/z = fragment neutral mass -/+ proton, with the
same hydrogen-shift window for every candidate (review condition). A peak is explained
when some fragment ion is within max(ppm, abs_tol).

Chance correction: the same fragment list shifted by fixed non-integer offsets gives the
explained fraction expected by chance (E0); `explained - E0` removes the bias towards
large, flexible candidates that simply generate more masses.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem

PROTON = 1.007276
H = 1.007825032
H_SHIFTS = (-2, -1, 0, 1, 2)
DECOY_OFFSETS = (-13.31, -11.87, -7.29, -5.73, -3.11, 3.11, 5.73, 7.29, 11.87, 13.31)
_MASS = {}


def _atom_mass(a: Chem.Atom) -> float:
    sym = a.GetSymbol()
    if sym not in _MASS:
        _MASS[sym] = Chem.GetPeriodicTable().GetMostCommonIsotopeMass(sym)
    return _MASS[sym] + a.GetTotalNumHs() * H


@lru_cache(maxsize=50_000)
def fragment_masses(smiles: str, max_atoms: int = 80) -> np.ndarray:
    """Sorted unique neutral masses of fragments from <= 2 single-bond cleavages."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() > max_atoms:
        return np.empty(0)
    n = mol.GetNumAtoms()
    w = np.array([_atom_mass(a) for a in mol.GetAtoms()])
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append((j, b.GetIdx()))
        adj[j].append((i, b.GetIdx()))
        if b.GetBondType() == Chem.BondType.SINGLE:
            bonds.append(b.GetIdx())

    def components(cut: set[int]) -> list[float]:
        seen = np.zeros(n, dtype=bool)
        out = []
        for s in range(n):
            if seen[s]:
                continue
            stack, m = [s], 0.0
            seen[s] = True
            while stack:
                u = stack.pop()
                m += w[u]
                for v, bi in adj[u]:
                    if bi in cut or seen[v]:
                        continue
                    seen[v] = True
                    stack.append(v)
            out.append(m)
        return out

    masses: set[float] = set()
    for i, b1 in enumerate(bonds):
        comps = components({b1})
        if len(comps) > 1:
            masses.update(comps)
        for b2 in bonds[i + 1 :]:
            comps = components({b1, b2})
            if len(comps) > 1:
                masses.update(comps)
    if not masses:
        return np.empty(0)
    return np.unique(np.round(np.array(sorted(masses)), 5))


def ion_masses(neutral: np.ndarray, mode: str) -> np.ndarray:
    sign = 1.0 if mode == "positive" else -1.0
    shifts = np.array(H_SHIFTS) * H
    ions = (neutral[:, None] + sign * PROTON + shifts[None, :]).ravel()
    return np.unique(ions)


def explained_mask(peaks: np.ndarray, ions: np.ndarray, ppm: float = 10.0, abs_tol=0.005):
    if len(ions) == 0 or len(peaks) == 0:
        return np.zeros(len(peaks), dtype=bool)
    tol = np.maximum(peaks * ppm * 1e-6, abs_tol)
    idx = np.clip(np.searchsorted(ions, peaks), 1, len(ions) - 1)
    d = np.minimum(np.abs(ions[idx] - peaks), np.abs(ions[idx - 1] - peaks))
    return d <= tol


def prepare_peaks(mz, it, precursor: float, min_rel: float = 0.01):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    if len(it) == 0:
        return mz, it
    keep = (it >= min_rel * it.max()) & (mz < precursor - 0.5)
    mz, it = mz[keep], it[keep]
    return mz, it / it.sum() if it.sum() > 0 else it


def explain(spectra, smiles: str) -> dict[str, float]:
    """Mean explained intensity fraction over spectra, chance level (E0) and the mask list."""
    neutral = fragment_masses(smiles)
    ex, e0 = [], []
    masks = []
    for mz, it, mode in spectra:
        ions = ion_masses(neutral, mode) if len(neutral) else np.empty(0)
        m = explained_mask(mz, ions)
        masks.append(m)
        ex.append(float(it[m].sum()))
        e0.append(
            float(np.mean([it[explained_mask(mz, np.sort(ions + o))].sum() for o in DECOY_OFFSETS]))
            if len(ions)
            else 0.0
        )
    return {
        "explained": float(np.mean(ex)) if ex else 0.0,
        "chance": float(np.mean(e0)) if e0 else 0.0,
        "n_frag": float(len(neutral)),
        "masks": masks,
    }


def pair_features(spectra, smi1: str, smi2: str) -> dict[str, float]:
    """Candidate 2 minus candidate 1 (positive -> evidence that rank 2 is right)."""
    a, b = explain(spectra, smi1), explain(spectra, smi2)
    only = []
    for (_mz, it, _), m1, m2 in zip(spectra, a["masks"], b["masks"], strict=True):
        only.append(float(it[m2 & ~m1].sum() - it[m1 & ~m2].sum()))
    only_diff = float(np.mean(only)) if only else 0.0
    return {
        "only_diff": only_diff,
        "only_diff_norm": only_diff - (b["chance"] - a["chance"]),
        "expl_diff": b["explained"] - a["explained"],
        "expl_diff_norm": (b["explained"] - b["chance"]) - (a["explained"] - a["chance"]),
        "chance_diff": b["chance"] - a["chance"],
        "expl1": a["explained"],
        "expl2": b["explained"],
        "log_nfrag_ratio": float(np.log1p(b["n_frag"]) - np.log1p(a["n_frag"])),
    }
