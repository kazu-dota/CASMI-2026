"""Deterministic CV fold assignment grouped by InChIKey14.

PROTECTED FILE: changes require the human-only label `approved:eval-change`.
All spectra of the same molecule land in the same fold, so the validation set never
contains a structure seen during training.
"""

from __future__ import annotations

import hashlib

from competition.chem import inchikey14

N_FOLDS = 5
SALT = "casmi2026-v1"  # changing this reshuffles every fold -> protected


def fold_of(smiles: str, n_folds: int = N_FOLDS) -> int:
    key = inchikey14(smiles)
    if key is None:
        raise ValueError(f"unparsable SMILES: {smiles!r}")
    digest = hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()
    return int(digest, 16) % n_folds
