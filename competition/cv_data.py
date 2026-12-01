"""Build the local CV sets (Issue #3).

PROTECTED FILE: changes require the human-only label `approved:eval-change`.

Grouping key: `mkey` = the metric's own key (RDKit tautomer-canonical InChIKey14, see
competition.chem.inchikey14), computed once for every train structure and stored in
cv_dir/mkeys.parquet. Folds, set membership and the exclusion policy all use `mkey`, so a
tautomer alias of the answer can never stay visible in lib-absent.

Sets:
  val_np  : every molecule of `enveda-np-examples` (natural products, timsTOF).
  val_big : N_BIG molecules of fold 0 (fold_of_key(mkey)) from libraries other than
            enveda-180 / np-examples, queried with up to one [M+H]+ and one [M-H]- spectrum
            from a single library. Spectra whose precursor disagrees with the answer's
            formula by more than MAX_PPM (mislabelled adduct/precursor) are not used.

Scenarios (applied by competition.cv_suite.ExclusionPolicy):
  lib-present : hide the query molecule's spectra in the query library only.
  lib-absent  : hide every spectrum of the query molecule (structure known, spectrum not).

Candidate pool (cv_dir/pool.parquet: key14, smiles, mass): train structures + the public
pipeline's pool (casmi26-v2-pool/pool_meta.parquet) + natural_products.parquet, deduplicated
by InChIKey14, masses recomputed from formulas. The source of a structure is deliberately
not stored (see the ranker contract in cv_suite).

cv_dir/pool_mkeys.parquet maps every pool key14 to its metric key (pool-absent scenario).

Outputs (cv_dir/sets/): <set>_queries.parquet in the test.parquet schema (+ row_id,
query_lib, inchikey14, mkey), and <set>_truth.csv (id, answer).

Usage: python -m competition.cv_data --data data --out data/cv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition.chem import formula_mass, inchikey14_many, neutral_mass
from competition.cv_split import fold_of_key
from competition.spectra import build_index, take_rows

SEED = 20261201
N_BIG = 3000
MAX_PPM = 10.0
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


def metric_keys(meta: pd.DataFrame, cv_dir: Path) -> pd.Series:
    """Per-row metric key (tautomer-canonical InChIKey14), cached in cv_dir/mkeys.parquet."""
    path = cv_dir / "mkeys.parquet"
    if path.exists():
        table = pd.read_parquet(path)
    else:
        u = meta.dropna(subset=["inchikey14", "normalized_smiles"]).drop_duplicates("inchikey14")
        print(f"[cv_data] computing metric keys for {len(u)} structures ...", flush=True)
        keys = inchikey14_many(u.normalized_smiles.tolist())
        table = pd.DataFrame({"inchikey14": u.inchikey14.values, "mkey": keys})
        table["mkey"] = table.mkey.fillna(table.inchikey14)  # unparsable -> raw key
        table.to_parquet(path, index=False)
    return meta.inchikey14.map(dict(zip(table.inchikey14, table.mkey, strict=True)))


def pool_metric_keys(
    pool: pd.DataFrame, meta: pd.DataFrame, answer_mkeys: set[str], cv_dir: Path
) -> pd.DataFrame:
    """key14 -> mkey for pool structures (cached in cv_dir/pool_mkeys.parquet).

    Only aliases of CV answers matter (pool-absent drops them), and a tautomer alias has the
    answer's formula, hence exactly its mass. So external structures are canonicalised only
    when their mass equals some answer's mass; every other structure keeps its own key14.
    """
    path = cv_dir / "pool_mkeys.parquet"
    if path.exists():
        return pd.read_parquet(path)
    known = dict(zip(meta.inchikey14, meta.mkey, strict=True))
    ans_keys = meta.inchikey14[meta.mkey.isin(answer_mkeys)].unique()
    ans_mass = np.unique(np.round(pool.mass[pool.key14.isin(ans_keys)].values, 5))
    same_mass = np.isin(np.round(pool.mass.values, 5), ans_mass)
    todo = pool[same_mass & ~pool.key14.isin(known)]
    print(f"[cv_data] computing metric keys for {len(todo)} external same-mass structures ...")
    ext = dict(zip(todo.key14, inchikey14_many(todo.smiles.tolist()), strict=True))
    out = pd.DataFrame({"key14": pool.key14.values})
    out["mkey"] = [known.get(k) or ext.get(k) or k for k in out.key14]
    out.to_parquet(path, index=False)
    return out


def select_sets(meta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {set: DataFrame(row_id, molecule_id, mkey, query_lib)} of query spectra.

    `meta` must carry the `mkey` column (see metric_keys).
    """
    meta = meta.reset_index(drop=True)
    np_rows = meta.index[(meta.ingest_lib == NP_LIB) & meta.mkey.notna()]
    val_np = pd.DataFrame({"row_id": np_rows, "mkey": meta.loc[np_rows, "mkey"].values})
    val_np["query_lib"] = NP_LIB
    val_np["molecule_id"] = "np_" + val_np.mkey

    ppm = (
        np.abs(
            [
                neutral_mass(mz, a) or np.nan
                for mz, a in zip(meta.precursor_mz, meta.adduct, strict=True)
            ]
            - meta.molecular_formula.map(formula_mass).astype(float).values
        )
        / meta.molecular_formula.map(formula_mass).astype(float).values
        * 1e6
    )
    np_keys = set(val_np.mkey)
    pool = meta[
        ~meta.ingest_lib.isin(EXCLUDED_BIG_LIBS)
        & meta.adduct.isin(BIG_ADDUCTS)
        & ~meta.mkey.isin(np_keys)
        & meta.mkey.notna()
        & (ppm <= MAX_PPM)
    ]
    keys = pd.Series(pool.mkey.unique())
    keys = keys[keys.map(fold_of_key) == 0]
    rng = np.random.default_rng(SEED)
    chosen = set(rng.choice(keys.sort_values().values, size=min(N_BIG, len(keys)), replace=False))
    pool = pool[pool.mkey.isin(chosen)]

    rows = []
    for key, grp in pool.groupby("mkey", sort=True):
        libs = sorted(grp.ingest_lib.unique())
        lib = libs[rng.integers(len(libs))]
        g = grp[grp.ingest_lib == lib]
        for adduct in BIG_ADDUCTS:
            cand = g.index[g.adduct == adduct]
            if len(cand):
                rows.append((int(cand[rng.integers(len(cand))]), key, lib))
    val_big = pd.DataFrame(rows, columns=["row_id", "mkey", "query_lib"])
    val_big["molecule_id"] = "big_" + val_big.mkey
    return {"val_np": val_np, "val_big": val_big}


def write_sets(train_path: Path, meta: pd.DataFrame, sets: dict, out: Path) -> None:
    (out / "sets").mkdir(parents=True, exist_ok=True)
    for name, info in sets.items():
        q = take_rows(train_path, info.row_id.values, TEST_COLUMNS)
        q.insert(0, "molecule_id", info.molecule_id.values)
        q.insert(1, "spectrum_id", [f"s_{r}" for r in info.row_id.values])
        q["query_lib"] = info.query_lib.values
        q["inchikey14"] = meta.loc[info.row_id.values, "inchikey14"].values
        q["mkey"] = info.mkey.values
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
    """Candidate structures shared by every ranker (columns: key14, smiles, mass).

    Every CV answer is a train structure, so it is always in the pool (structure known).
    External sources make the mass windows as crowded as on the real test.
    """
    train = meta.dropna(subset=["inchikey14", "normalized_smiles"]).drop_duplicates("inchikey14")
    parts = [
        pd.DataFrame(
            {
                "key14": train.inchikey14.values,
                "smiles": train.normalized_smiles.values,
                "formula": train.molecular_formula.values,
            }
        )
    ]
    sources = {
        "pool_meta.parquet": ("key", "smiles", "formula"),
        "natural_products.parquet": ("ik14", "smiles", "formula"),
    }
    for fname, (k, s, f) in sources.items():
        path = ext / fname
        if not path.exists():
            print(f"[cv_data] WARNING: {path} missing; pool is smaller than intended")
            continue
        d = pd.read_parquet(path, columns=[k, s, f])
        parts.append(pd.DataFrame({"key14": d[k], "smiles": d[s], "formula": d[f]}))
    pool = pd.concat(parts, ignore_index=True).dropna(subset=["key14", "smiles", "formula"])
    pool = pool.drop_duplicates("key14")
    pool["mass"] = pool.formula.map(formula_mass)
    pool = pool.dropna(subset=["mass"])
    pool = pool[pool.mass > 50].sort_values(["mass", "key14"])
    return pool[["key14", "smiles", "mass"]].reset_index(drop=True)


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
    meta["mkey"] = metric_keys(meta, args.out)
    pool = build_pool(meta, args.ext or args.data / "ext")
    pool.to_parquet(args.out / "pool.parquet", index=False)
    print(f"[cv_data] pool: {len(pool)} structures")
    sets = select_sets(meta)
    write_sets(train, meta, sets, args.out)
    pool_metric_keys(pool, meta, set().union(*(set(s.mkey) for s in sets.values())), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
