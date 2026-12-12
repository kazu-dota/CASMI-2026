"""Spectrum-free probe (#76): rank documented natural products near the observed mass by PubChem
substance count.

The probe asks whether the test answers are popular, commercially available natural products
(as the val_np answers are). It reads no MS2 peaks: each molecule gets the structures of the
natural-product knowledge table (LOTUS + NPAtlas, `natural_products.parquet`) whose monoisotopic
mass lies within a ppm window of the observed neutral mass, ordered by `pubchem_substances`.

This module has no RDKit dependency so that `competition/kaggle/pop_probe/build.py` can inline it
into a CPU-only Kaggle script.

Local run on val_np (writes the long-format prediction CSV that `harness.eval.run` reads):
    python -m competition.pop_probe --queries data/cv/sets/val_np_queries.parquet \
        --np-table data/ext/natural_products.parquet \
        --out experiments/76-pop-probe/artifacts/pred_val_np.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

# neutral mass M = precursor_mz - shift
# (single-molecule adducts; the same values as competition.chem.ADDUCTS, checked by a test)
ADDUCT_SHIFT: dict[str, float] = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": 1.007276 - 18.010565,
    "[M+H-H2O]+": 1.007276 - 18.010565,
    "[M]+": -0.000549,
}
WINDOWS_PPM = (10.0, 20.0, 50.0)  # widen only when the narrower window is empty
TOP_K = 25
TABLE_COLUMNS = ["ik14", "smiles", "mono_mass", "pubchem_substances"]


def neutral_masses(spectra: pd.DataFrame, id_col: str = "molecule_id") -> pd.Series:
    """Median neutral mass per molecule over its spectra with a known adduct."""
    s = spectra[spectra["adduct"].isin(ADDUCT_SHIFT)]
    mass = s["precursor_mz"] - s["adduct"].map(ADDUCT_SHIFT)
    return mass.groupby(s[id_col]).median()


def prepare_table(table: pd.DataFrame) -> pd.DataFrame:
    """One row per InChIKey14, sorted by mass; missing substance counts count as 0."""
    t = table[TABLE_COLUMNS].dropna(subset=["smiles", "mono_mass"]).drop_duplicates("ik14")
    t = t.assign(subs=t["pubchem_substances"].fillna(0).astype(float))
    return t.sort_values("mono_mass", kind="stable").reset_index(drop=True)


def rank(
    masses: pd.Series,
    table: pd.DataFrame,
    windows_ppm: tuple[float, ...] = WINDOWS_PPM,
    k: int = TOP_K,
) -> dict[str, list[str]]:
    """Top-k SMILES per molecule: most PubChem substances first, ties broken by mass closeness."""
    mono = table["mono_mass"].to_numpy()
    subs = table["subs"].to_numpy()
    smiles = table["smiles"].to_numpy()
    out: dict[str, list[str]] = {}
    for mid, mass in masses.items():
        lo = hi = 0
        for ppm in windows_ppm:
            lo, hi = np.searchsorted(mono, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
            if hi > lo:
                break
        closeness = np.abs(mono[lo:hi] - mass)
        order = np.lexsort((closeness, -subs[lo:hi]))  # last key is primary
        out[str(mid)] = smiles[lo:hi][order][:k].tolist()
    return out


def write_long(ranked: dict[str, list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rank", "candidate"])
        for mid, cands in ranked.items():
            for r, smi in enumerate(cands, 1):
                w.writerow([mid, r, smi])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--queries", type=Path, required=True, help="molecule_id/adduct/precursor_mz")
    p.add_argument("--np-table", type=Path, required=True, help="natural_products.parquet")
    p.add_argument("--out", type=Path, required=True, help="long-format prediction CSV")
    args = p.parse_args(argv)

    spectra = pd.read_parquet(args.queries, columns=["molecule_id", "adduct", "precursor_mz"])
    table = prepare_table(pd.read_parquet(args.np_table, columns=TABLE_COLUMNS))
    masses = neutral_masses(spectra)
    ranked = rank(masses, table)
    write_long(ranked, args.out)
    n_empty = sum(not v for v in ranked.values())
    n_mol = spectra.molecule_id.nunique()
    print(f"molecules={n_mol} with_mass={len(masses)} empty={n_empty} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
