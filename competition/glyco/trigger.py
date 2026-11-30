"""Neutral-loss trigger for O-glycosides (Issue #8, step 1).

A spectrum fires when precursor - fragment equals the sum of 1-3 sugar residues within
`ppm` (relative to the precursor m/z) for a peak of at least `min_rel` of the base peak.
In negative mode the radical aglycone ion [Y0-H]*- (one more H lost) also counts.
Peaks whose loss matches an acyl look-alike (caffeoyl, p-coumaroyl) are ignored.
The aglycone mass itself is derived from the precursor, never from Y0 (review condition).
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from competition.glyco.sugars import ACYL, RESIDUE

H_ATOM = 1.007825
COMBOS: list[tuple[tuple[str, ...], float]] = sorted(
    (
        (kinds, sum(RESIDUE[k] for k in kinds))
        for n in (1, 2, 3)
        for kinds in combinations_with_replacement(sorted(RESIDUE), n)
    ),
    key=lambda x: x[1],
)


def detect(
    spectra: list[tuple[np.ndarray, np.ndarray, float, str]],
    ppm: float = 10.0,
    min_rel: float = 0.02,
) -> set[tuple[str, ...]]:
    """Return the sugar combinations (sorted kind tuples) whose loss is seen in any spectrum."""
    found: set[tuple[str, ...]] = set()
    for mz, it, prec, mode in spectra:
        if len(it) == 0 or not np.isfinite(prec):
            continue
        tol = prec * ppm * 1e-6
        keep = it >= min_rel * it.max()
        loss = prec - mz[keep]
        loss = loss[loss > 100]
        if len(loss) == 0:
            continue
        acyl = np.zeros(len(loss), dtype=bool)
        for m in ACYL.values():
            acyl |= np.abs(loss - m) <= tol
        loss = loss[~acyl]
        for kinds, s in COMBOS:
            hit = np.any(np.abs(loss - s) <= tol)
            if not hit and mode == "negative":
                hit = np.any(np.abs(loss - (s + H_ATOM)) <= tol)
            if hit:
                found.add(kinds)
    return found
