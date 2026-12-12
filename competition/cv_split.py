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


def fold_of_key(key14: str, n_folds: int = N_FOLDS) -> int:
    """Fold of an InChIKey14 (use the `inchikey14` column of train.parquet directly)."""
    digest = hashlib.sha256(f"{SALT}:{key14}".encode()).hexdigest()
    return int(digest, 16) % n_folds


def fold_of(smiles: str, n_folds: int = N_FOLDS) -> int:
    key = inchikey14(smiles)
    if key is None:
        raise ValueError(f"unparsable SMILES: {smiles!r}")
    return fold_of_key(key, n_folds)
