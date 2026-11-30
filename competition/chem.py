"""Chemistry helpers shared by the metric and CV split."""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200_000)
def inchikey14(smiles: str) -> str | None:
    """Tautomer-canonicalize with RDKit and return the first InChIKey block (14 chars).

    Returns None for unparsable SMILES so that invalid candidates never match.
    """
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)
    except Exception:  # RDKit raises various internal errors on exotic inputs
        return None
    return key.split("-")[0] if key else None
