"""Chemistry helpers shared by the metric and CV split."""

from __future__ import annotations

import re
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


def inchikey14_many(smiles: list[str], workers: int | None = None) -> list[str | None]:
    """Metric keys for many SMILES in parallel (tautomer canonicalisation is ~3 ms each)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    if workers == 1 or len(smiles) < 2000:
        return [inchikey14(s) for s in smiles]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(inchikey14, smiles, chunksize=500))


# --- masses -------------------------------------------------------------------------------

PROTON = 1.007276
_MONO = {
    "C": 12.0,
    "H": 1.007825032,
    "N": 14.003074004,
    "O": 15.994914620,
    "S": 31.972071174,
    "P": 30.973761998,
    "F": 18.998403163,
    "Cl": 34.968852682,
    "Br": 78.918337600,
    "I": 126.904473,
    "Si": 27.976926535,
    "B": 11.009305,
    "Se": 79.916522,
    "Na": 22.989769282,
    "K": 38.963706486,
    "As": 74.921595,
    "Fe": 55.934936,
    "Co": 58.933194,
    "Cu": 62.929597,
    "Zn": 63.929142,
    "Mg": 23.985041697,
    "Ca": 39.962590863,
    "Al": 26.981538,
    "Sn": 119.902202,
    "Hg": 201.970643,
    "Pt": 194.964791,
    "Gd": 157.924103,
    "Li": 7.016003,
    "Ge": 73.921178,
    "Te": 129.906223,
    "Mn": 54.938044,
    "Ni": 57.935342,
    "Cr": 51.940506,
    "Ag": 106.905095,
    "Au": 196.966569,
    "Bi": 208.980399,
    "Sb": 120.903815,
    "Ti": 47.947942,
    "W": 183.950931,
    "D": 2.014101778,
}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# neutral mass M from precursor m/z: M = (mz - delta) / n_mol
ADDUCTS: dict[str, tuple[float, int]] = {
    "[M+H]+": (PROTON, 1),
    "[M-H]-": (-PROTON, 1),
    "[M+Na]+": (22.989218, 1),
    "[M+NH4]+": (18.033823, 1),
    "[M+K]+": (38.963158, 1),
    "[M+CH2O2-H]-": (44.998201, 1),
    "[M+Cl]-": (34.969402, 1),
    "[M-H2O+H]+": (PROTON - 18.010565, 1),
    "[M+H-H2O]+": (PROTON - 18.010565, 1),
    "[M]+": (-0.000549, 1),
    "[2M+H]+": (PROTON, 2),
    "[2M+Na]+": (22.989218, 2),
    "[2M-H]-": (-PROTON, 2),
}


@lru_cache(maxsize=500_000)
def formula_mass(formula: str) -> float | None:
    """Monoisotopic mass of a neutral molecular formula such as 'C10H12O3'.

    Charge annotations ('+', '-') are ignored. Returns None for unknown elements.
    """
    if not formula:
        return None
    total = 0.0
    for elem, count in _FORMULA_RE.findall(formula):
        if elem not in _MONO:
            return None
        total += _MONO[elem] * (int(count) if count else 1)
    return total if total > 0 else None


def neutral_mass(precursor_mz: float, adduct: str) -> float | None:
    spec = ADDUCTS.get(adduct)
    if spec is None:
        return None
    delta, n_mol = spec
    return (precursor_mz - delta) / n_mol
