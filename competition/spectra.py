"""Sparse spectral vectors for fast cosine search over the whole train library.

Each spectrum becomes one L2-normalised row: peaks below (precursor - 0.5) are kept, the
`TOP_K` most intense survive, intensities are square-rooted and binned at `BIN` Da.
Everything is vectorised over pyarrow list arrays, so 2.5M spectra take a few minutes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

BIN = 0.01
MAX_MZ = 2000.0
N_BINS = int(MAX_MZ / BIN) + 1
TOP_K = 50

META_COLUMNS = [
    "inchikey14",
    "normalized_smiles",
    "molecular_formula",
    "ingest_lib",
    "instrument_type",
    "ionization_mode",
    "adduct",
    "precursor_mz",
    "num_peaks",
]


def _flat(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    arr = col.combine_chunks()
    offsets = arr.offsets.to_numpy()
    values = arr.flatten().to_numpy(zero_copy_only=False)
    return values, offsets - offsets[0]


def vectorize(
    mzs: np.ndarray,
    intensities: np.ndarray,
    offsets: np.ndarray,
    precursor_mz: np.ndarray,
    top_k: int = TOP_K,
) -> sparse.csr_matrix:
    """Return an (n_spectra, N_BINS) float32 CSR matrix with unit-norm rows."""
    n = len(offsets) - 1
    lens = np.diff(offsets)
    row = np.repeat(np.arange(n, dtype=np.int64), lens)
    prec = np.nan_to_num(np.asarray(precursor_mz, dtype=np.float64), nan=np.inf)
    keep = (mzs > 0) & (intensities > 0) & (mzs < np.repeat(prec, lens) - 0.5) & (mzs < MAX_MZ)
    row, mz, it = row[keep], mzs[keep], intensities[keep]

    order = np.lexsort((-it, row))
    row, mz, it = row[order], mz[order], it[order]
    if len(row):
        starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
        counts = np.diff(np.r_[starts, len(row)])
        rank = np.arange(len(row)) - np.repeat(starts, counts)
        sel = rank < top_k
        row, mz, it = row[sel], mz[sel], it[sel]

    col = np.rint(mz / BIN).astype(np.int32)
    val = np.sqrt(it).astype(np.float32)
    mat = sparse.coo_matrix((val, (row, col)), shape=(n, N_BINS), dtype=np.float32).tocsr()
    mat.sum_duplicates()
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sparse.diags((1.0 / norms).astype(np.float32)) @ mat).tocsr()


def vectorize_table(table: pa.Table) -> sparse.csr_matrix:
    mzs, offsets = _flat(table.column("ms2_mzs"))
    ints, _ = _flat(table.column("ms2_normalized_intensities"))
    prec = table.column("precursor_mz").to_numpy(zero_copy_only=False)
    return vectorize(mzs.astype(np.float64), ints.astype(np.float64), offsets, prec)


def build_index(train_path: Path, cache_dir: Path, verbose: bool = True) -> None:
    """Write cache_dir/meta.parquet (one row per train spectrum) and cache_dir/ref.npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(train_path)
    mats, metas = [], []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=META_COLUMNS + ["ms2_mzs", "ms2_normalized_intensities"])
        mats.append(vectorize_table(t))
        metas.append(t.select(META_COLUMNS))
        if verbose:
            print(f"[index] group {g + 1}/{pf.num_row_groups}: {t.num_rows} spectra", flush=True)
    meta = pa.concat_tables(metas)
    pq.write_table(meta, cache_dir / "meta.parquet")
    sparse.save_npz(cache_dir / "ref.npz", sparse.vstack(mats, format="csr"), compressed=False)


def load_index(cache_dir: Path):
    import pandas as pd

    meta = pd.read_parquet(cache_dir / "meta.parquet")
    ref = sparse.load_npz(cache_dir / "ref.npz").tocsr()
    return meta, ref


def take_rows(train_path: Path, rows: np.ndarray, columns: list[str] | None = None) -> pa.Table:
    """Read the given global row positions of train.parquet (any order) as one table."""
    pf = pq.ParquetFile(train_path)
    bounds = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    rows = np.asarray(rows)
    parts = []
    for g in range(pf.num_row_groups):
        sel = rows[(rows >= bounds[g]) & (rows < bounds[g + 1])]
        if len(sel):
            t = pf.read_row_group(g, columns=columns)
            t = t.take(pa.array(sel - bounds[g]))
            parts.append(t.append_column("row_id", pa.array(sel, pa.int64())))
    out = pa.concat_tables(parts).to_pandas()
    return out.set_index("row_id").loc[rows].reset_index()
