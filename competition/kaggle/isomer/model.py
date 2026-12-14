"""実測異性体の群内差を使って、候補の局所構造を採点する。"""

import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy.sparse import csr_matrix, vstack

from competition.kaggle.generation.parents import COLS, features

WIDTH = 16384
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=WIDTH)
KEYS = ["adduct", "ingest_lib", "molecular_formula"]
IONS = ("[M+H]+", "[M-H]-")


def fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return {}
    return FP.GetCountFingerprint(mol).GetNonzeroElements()


def matrix(smiles):
    idx, val, ptr = [], [], [0]
    for s in smiles:
        bits = fingerprint(s)
        idx.extend(bits)
        val.extend(bits.values())
        ptr.append(len(idx))
    return csr_matrix((np.sqrt(np.asarray(val, dtype="f")), idx, ptr), shape=(len(smiles), WIDTH))


def unit(x):
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return x.multiply((1 / np.maximum(norm, 1e-6))[:, None]).tocsr()


def load_reference(path, exclude=()):
    cols = KEYS + ["inchikey14", "num_peaks", "precursor_mz"]
    data = pd.read_parquet(path, columns=cols)
    subset = data.loc[
        data.adduct.isin(IONS)
        & (data.ingest_lib != "enveda-np-examples")
        & data.precursor_mz.between(40, 2000)
        & (data.num_peaks >= 5)
        & ~data.inchikey14.isin(exclude)
    ].dropna()
    subset = subset.sort_values("num_peaks", kind="stable").drop_duplicates(
        ["adduct", "ingest_lib", "inchikey14"], keep="last"
    )
    subset = subset[subset.duplicated(KEYS, keep=False)].sort_index()
    mask = np.zeros(len(data), dtype=bool)
    mask[subset.index] = True
    del data
    blocks, offset = [], 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=16384, columns=["normalized_smiles", *COLS[2:]]
    ):
        use = mask[offset : offset + len(batch)]
        if use.any():
            blocks.append(batch.filter(use).to_pandas())
        offset += len(batch)
    assert offset == len(mask)
    return pd.concat([subset.reset_index(drop=True), pd.concat(blocks, ignore_index=True)], axis=1)


def encode(ref):
    start = time.monotonic()
    smiles = ref.normalized_smiles
    codes, unique = pd.factorize(smiles.fillna(""))
    f = matrix(unique)[codes]
    print("isomer fingerprints", len(unique), round(time.monotonic() - start), flush=True)
    x = vstack([features(ref.iloc[i : i + 5000], False) for i in range(0, len(ref), 5000)])
    return x, f


def query_matrix(test, ids):
    # Equal total weight for repeated spectra of one ion.
    q = test[test.molecule_id.isin(ids)]
    pos = pd.Index(ids).get_indexer(q.molecule_id)
    counts = np.bincount(pos, minlength=len(ids))
    avg = csr_matrix(
        (1 / counts[pos].astype("f"), (pos, np.arange(len(pos)))), shape=(len(ids), len(pos))
    )
    return avg @ features(q, True)


def project(ref, x, f, test, ids, formulas):
    """群平均を引いたスペクトル類似度を、対応する原子環境に投影する。"""
    groups = ref.groupby(KEYS, observed=True, sort=False).ngroup().to_numpy()
    count = np.bincount(groups)
    g = csr_matrix(
        (np.ones(len(groups), dtype="f"), (np.arange(len(groups)), groups)),
        shape=(len(groups), len(count)),
    )
    inv = (1 / count).astype("f")
    fm = ref.molecular_formula.to_numpy()
    prec = ref.precursor_mz.to_numpy()
    q = query_matrix(test, ids)
    masses = test.groupby("molecule_id").precursor_mz.median().reindex(ids).to_numpy()
    xt = x.T.tocsr()
    result = []
    for start in range(0, len(ids), 24):
        batch = ids[start : start + 24]
        # No same-formula retrieval. Use only transferable evidence from other masses.
        w = (q[start : start + len(batch)] @ xt).toarray()
        for k, mid in enumerate(batch):
            w[k, (fm == formulas[mid]) | (np.abs(prec - masses[start + k]) < 0.10)] = 0
        w **= 2
        centered = w - (w @ g * inv)[..., groups]
        z = np.concatenate((w, centered)).astype("f", copy=False)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
        result.append((z @ f).reshape(2, len(batch), WIDTH))
    return np.concatenate(result, axis=1)


def predict(ref, x, f, test, base):
    first = {m: Chem.MolFromSmiles(v[0]) for m, v in base.items()}
    formulas = {
        m: rdMolDescriptors.CalcMolFormula(mol) for m, mol in first.items() if mol is not None
    }
    out = {}
    for ion in IONS:
        q = test[(test.adduct == ion) & test.precursor_mz.between(40, 2000)]
        ids = sorted(set(q.molecule_id) & formulas.keys())
        ix = (ref.adduct == ion).to_numpy() & (f.getnnz(axis=1) > 0)
        if not ids or not ix.any():
            continue
        fi = f[ix]
        # Suppress ubiquitous atoms, without giving rare hashed bits unlimited weight.
        weight = np.sqrt(np.log1p(fi.shape[0] / (5 + fi.getnnz(axis=0)))).astype("f")
        fi = unit(fi.multiply(weight))
        signal = project(ref[ix], x[ix], fi, q, ids, formulas)
        for j, mid in enumerate(ids):
            cf = unit(matrix(base[mid]).multiply(weight))
            scores = (cf @ signal[:, j].T).T
            out.setdefault(mid, {})[ion] = scores.tolist()
    return out
