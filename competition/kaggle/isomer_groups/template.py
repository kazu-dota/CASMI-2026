# Same-formula isomer groups from the library, with all their spectra and metadata (Issue #55). CPU, nothing learned.
# For every val_np answer that is in the non-enveda library: the group = library structures with the answer's formula
# (the answer and its isomers). For each member, up to ROWS library spectra with adduct, polarity, instrument and
# collision energy; for each molecule, its query spectra with the same metadata. Ways of comparing a query with the
# members (CE-merged vs CE-matched vs breakdown curves) are computed offline from this dump.
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]], check=True)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

RDLogger.DisableLog("rdApp.*")
OUT = os.environ.get("GROUP_OUT", "/kaggle/working")
T0 = time.time()
ROWS = 10  # library spectra kept per member
MAX_MEMBERS = 80  # per group (the answer is always kept)
TOP_PEAKS = 60


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def std_key(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def formula(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def peaks(mz, it):
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    if len(mz) > TOP_PEAKS:
        k = np.sort(np.argsort(-it)[:TOP_PEAKS])
        mz, it = mz[k], it[k]
    return mz.round(4).tolist(), it.round(5).tolist()


def ce_list(v):
    try:
        return [float(x) for x in v] if v is not None else []
    except TypeError:
        return []


# ---------- answers and queries ----------
CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TEST = pd.read_parquet(f"{CV}/test.parquet")
ANS = {}
for r in truth.itertuples(index=False):
    ANS[str(r.molecule_id)] = dict(ik=std_key(r.normalized_smiles), f=formula(r.normalized_smiles))
Q = {}
for r in TEST.itertuples(index=False):
    mz, it = peaks(r.ms2_mzs, r.ms2_normalized_intensities)
    Q.setdefault(str(r.molecule_id), []).append(
        dict(
            adduct=str(r.adduct), mode=str(r.ionization_mode), inst=str(r.instrument_type),
            ce=ce_list(r.collision_energy_ev), prec=float(r.precursor_mz), mz=mz, it=it,
        )
    )
FORMS = {a["f"] for a in ANS.values() if a["f"]}
log("answers", len(ANS), "formulas", len(FORMS))

# ---------- pass 1: library structures with an answer formula ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
SMI = {}
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).to_pandas()
    sel = ~h.ingest_lib.astype(str).str.startswith("enveda")
    for ik, smi in zip(h.inchikey14[sel], h.normalized_smiles[sel], strict=True):
        SMI.setdefault(ik, smi)
BYF = {}
for ik, smi in SMI.items():
    f = formula(smi)
    if f in FORMS:
        BYF.setdefault(f, []).append(ik)
log("library structures", len(SMI), "with an answer formula", sum(map(len, BYF.values())))

rng = np.random.default_rng(0)
GROUP = {}
for mid, a in ANS.items():
    mem = sorted(BYF.get(a["f"], []))
    if a["ik"] not in mem or len(mem) < 2:
        continue
    others = [x for x in mem if x != a["ik"]]
    if len(others) > MAX_MEMBERS - 1:
        others = sorted(rng.choice(others, MAX_MEMBERS - 1, replace=False).tolist())
    GROUP[mid] = [a["ik"], *others]
need = set().union(*map(set, GROUP.values())) if GROUP else set()
log("molecules with the answer and >=1 isomer in the library", len(GROUP), "members", len(need))

# ---------- pass 2: spectra of the members ----------
SPEC = {}
cols = [
    "ingest_lib", "inchikey14", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev",
    "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
]
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14"]).to_pandas()
    sel = ~h.ingest_lib.astype(str).str.startswith("enveda") & h.inchikey14.isin(need)
    if not sel.any():
        continue
    tab = pf.read_row_group(g, columns=cols).to_pandas().loc[sel.to_numpy()]
    for r in tab.itertuples(index=False):
        L = SPEC.setdefault(r.inchikey14, [])
        if len(L) >= ROWS:
            continue
        mz, it = peaks(r.ms2_mzs, r.ms2_normalized_intensities)
        L.append(
            dict(
                adduct=str(r.adduct), mode=str(r.ionization_mode), inst=str(r.instrument_type),
                ce=ce_list(r.collision_energy_ev), prec=float(r.precursor_mz), mz=mz, it=it, lib=str(r.ingest_lib),
            )
        )
log("members with spectra", len(SPEC))

REC = {
    mid: dict(answer=ANS[mid]["ik"], formula=ANS[mid]["f"], queries=Q.get(mid, []),
              members=[dict(ik=ik, smiles=SMI[ik], spectra=SPEC.get(ik, [])) for ik in mem])
    for mid, mem in GROUP.items()
}
json.dump(REC, open(f"{OUT}/groups.json", "w"))
sizes = [len(m) for m in GROUP.values()]
summ = dict(
    seconds=time.time() - T0, molecules=len(GROUP),
    group_size_median=float(np.median(sizes)) if sizes else 0, group_size_p90=float(np.percentile(sizes, 90)) if sizes else 0,
)
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
log("done", summ)
