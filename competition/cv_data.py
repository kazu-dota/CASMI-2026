"""Build the local CV sets (Issue #3).

PROTECTED FILE: changes require the human-only label `approved:eval-change`.

Sets (all spectra of a molecule share one InChIKey14 group; see cv_split.fold_of_key):
  val_np  : every molecule of `enveda-np-examples` (natural products, timsTOF) - test-like.
  val_big : N_BIG molecules of fold 0 from libraries other than enveda-180 / np-examples,
            queried with up to one [M+H]+ and one [M-H]- spectrum from a single library.

Scenarios (applied by competition.cv_suite when it masks the reference library):
  lib-present : drop the query molecule's spectra from the query library only, so the
                same structure may still be found through other instruments/libraries.
  lib-absent  : drop every spectrum of the query molecule (structure known, spectrum not).

Candidate pool (cv_dir/pool.parquet): train structures + the public pipeline's pool
(casmi26-v2-pool/pool_meta.parquet, ~711k) + natural_products.parquet (~154k), deduplicated
by InChIKey14. Rankers must draw candidates from this pool (they may add generated ones).

Outputs (cv_dir/sets/): <set>_queries.parquet in the test.parquet schema (+ row_id,
query_lib, inchikey14), and <set>_truth.csv (id, answer) for harness.eval.

Usage: python -m competition.cv_data --data data --out data/cv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition.chem import formula_mass
from competition.cv_split import fold_of_key
from competition.spectra import build_index, take_rows

SEED = 20261201
N_BIG = 3000
NP_LIB = "enveda-np-examples"
EXCLUDED_BIG_LIBS = {"enveda-180", NP_LIB}
BIG_ADDUCTS = ("[M+H]+", "[M-H]-")
TEST_COLUMNS = [
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
]


def select_sets(meta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {set: DataFrame(row_id, molecule_id, inchikey14, query_lib)} of query spectra."""
    meta = meta.reset_index(drop=True)
    np_rows = meta.index[meta.ingest_lib == NP_LIB]
    val_np = pd.DataFrame({"row_id": np_rows, "inchikey14": meta.loc[np_rows, "inchikey14"].values})
    val_np["query_lib"] = NP_LIB
    val_np["molecule_id"] = "np_" + val_np.inchikey14

    np_keys = set(val_np.inchikey14)
    pool = meta[
        ~meta.ingest_lib.isin(EXCLUDED_BIG_LIBS)
        & meta.adduct.isin(BIG_ADDUCTS)
        & ~meta.inchikey14.isin(np_keys)
        & meta.inchikey14.notna()
    ]
    keys = pd.Series(pool.inchikey14.unique())
    keys = keys[keys.map(fold_of_key) == 0]
    rng = np.random.default_rng(SEED)
    chosen = set(rng.choice(keys.sort_values().values, size=min(N_BIG, len(keys)), replace=False))
    pool = pool[pool.inchikey14.isin(chosen)]

    rows = []
    for key, grp in pool.groupby("inchikey14", sort=True):
        libs = sorted(grp.ingest_lib.unique())
        lib = libs[rng.integers(len(libs))]
        g = grp[grp.ingest_lib == lib]
        for adduct in BIG_ADDUCTS:
            cand = g.index[g.adduct == adduct]
            if len(cand):
                rows.append((int(cand[rng.integers(len(cand))]), key, lib))
    val_big = pd.DataFrame(rows, columns=["row_id", "inchikey14", "query_lib"])
    val_big["molecule_id"] = "big_" + val_big.inchikey14
    return {"val_np": val_np, "val_big": val_big}


def write_sets(train_path: Path, meta: pd.DataFrame, sets: dict, out: Path) -> None:
    (out / "sets").mkdir(parents=True, exist_ok=True)
    for name, info in sets.items():
        q = take_rows(train_path, info.row_id.values, TEST_COLUMNS)
        q.insert(0, "molecule_id", info.molecule_id.values)
        q.insert(1, "spectrum_id", [f"s_{r}" for r in info.row_id.values])
        q["query_lib"] = info.query_lib.values
        q["inchikey14"] = info.inchikey14.values
        q.to_parquet(out / "sets" / f"{name}_queries.parquet", index=False)
        truth = (
            meta.loc[info.row_id.values, ["normalized_smiles"]]
            .assign(id=info.molecule_id.values)
            .drop_duplicates("id")
            .rename(columns={"normalized_smiles": "answer"})[["id", "answer"]]
        )
        truth.to_csv(out / "sets" / f"{name}_truth.csv", index=False)
        print(f"[cv_data] {name}: {truth.shape[0]} molecules, {len(q)} query spectra")


def build_pool(meta: pd.DataFrame, ext: Path) -> pd.DataFrame:
    """Candidate structures shared by every ranker: train + public pipeline pool + NP table.

    Every CV answer is a train structure, so it is always in the pool (structure known).
    External sources make the mass windows as crowded as on the real test.
    """
    train = meta.dropna(subset=["inchikey14", "normalized_smiles"]).drop_duplicates("inchikey14")
    parts = [
        pd.DataFrame(
            {
                "key14": train.inchikey14.values,
                "smiles": train.normalized_smiles.values,
                "mass": train.molecular_formula.map(formula_mass).values,
                "src": "train",
            }
        )
    ]
    sources = {
        "pool_meta.parquet": ("key", "smiles", "mass", "public_pool"),
        "natural_products.parquet": ("ik14", "smiles", "mono_mass", "np_table"),
    }
    for fname, (k, s, m, src) in sources.items():
        path = ext / fname
        if not path.exists():
            print(f"[cv_data] WARNING: {path} missing; pool is smaller than intended")
            continue
        d = pd.read_parquet(path, columns=[k, s, m])
        parts.append(pd.DataFrame({"key14": d[k], "smiles": d[s], "mass": d[m], "src": src}))
    pool = pd.concat(parts, ignore_index=True).dropna(subset=["key14", "smiles", "mass"])
    pool = pool[pool.mass > 50].drop_duplicates("key14").sort_values("mass")
    return pool.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("data/cv"))
    p.add_argument("--ext", type=Path, default=None, help="default: <data>/ext")
    args = p.parse_args(argv)
    train = args.data / "train.parquet"
    if not (args.out / "ref.npz").exists():
        build_index(train, args.out)
    meta = pd.read_parquet(args.out / "meta.parquet")
    pool = build_pool(meta, args.ext or args.data / "ext")
    pool.to_parquet(args.out / "pool.parquet", index=False)
    print(f"[cv_data] pool: {len(pool)} structures {pool.src.value_counts().to_dict()}")
    write_sets(train, meta, select_sets(meta), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
