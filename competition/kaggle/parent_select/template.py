# Candidate parents of one-step derivatives, with features, for choosing parents (Issue #51). CPU only, nothing learned.
# Targets:
#   "np"     = the val_np answers (enveda-np-examples, pipeline-CV split), queried with their test spectra.
#   "pseudo" = N_PSEUDO random non-enveda library structures (not val_np answers), queried with their own library
#              spectra; they stand in for answers when a selection rule has to be fitted (never fitted on val_np).
# For every target T: candidate parents = non-enveda library structures (other than T) whose mass is T's mass minus
# the mass change of a one-step transform (+-MASS_TOL). Each candidate gets spectral features against T's queries
# (modified cosine, its matched / shifted peak counts, plain cosine) and the label "reaches T" (the formula change
# matches a transform and applying it at every site gives T). The answer is used only for the label and the target
# mass (a stand-in for the precursor). Structure-only features are computed offline from the dumped SMILES.
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _whl = [
        w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w
    ]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]],
        check=True,
    )
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402

OUT = os.environ.get("PARENT_OUT", "/kaggle/working")
sys.path.insert(0, OUT)
import twostep as ts  # noqa: E402  (written by the first cell)

RDLogger.DisableLog("rdApp.*")
T0 = time.time()
MASS_TOL = 0.002  # Da
ROWS_PER_MODE = 2  # library spectra kept per (parent, polarity)
Q_PER_MODE = 3  # query spectra per (target, polarity)
TOP_PEAKS = 40
N_PSEUDO = int(os.environ.get("PARENT_N_PSEUDO", "300"))
MAX_PARENTS = int(os.environ.get("PARENT_MAX", "3000"))
TIME_GUARD = float(os.environ.get("PARENT_HOURS", "8")) * 3600
print("python", sys.version, flush=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def std_key(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def counts(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    out = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", rdMolDescriptors.CalcMolFormula(m)):
        out[el] += int(n) if n else 1
    return out


def fdiff(a, b):
    d = Counter(a)
    d.subtract(b)
    return frozenset((k, v) for k, v in d.items() if v)


def top(spec):
    if len(spec[0]) > TOP_PEAKS:
        keep = np.sort(np.argsort(-spec[1])[:TOP_PEAKS])
        spec = (spec[0][keep], spec[1][keep])
    return spec


def modcos2(q, r, shift, tol=0.015):
    """greedy modified cosine -> (score, matched peaks, matched only through the shift)"""
    (m1, a), (m2, b) = q, r
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0, 0
    cand = []
    for s in (0.0, shift) if abs(shift) > tol else (0.0,):
        lo = np.searchsorted(m2, m1 - s - tol)
        hi = np.searchsorted(m2, m1 - s + tol, "right")
        for i in range(len(m1)):
            for j in range(lo[i], hi[i]):
                cand.append((a[i] * b[j], i, j, s != 0.0))
    cand.sort(reverse=True)
    ui, uj, tot, n, ns = set(), set(), 0.0, 0, 0
    for v, i, j, sh in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        tot += v
        n += 1
        ns += sh
    return tot, n, ns


# ---------- paths (one step) and their formula changes ----------
PATHS = ts.paths(1)
PF = {}
for s in ts.PROBES:
    c0 = counts(s)
    for name in ts.RXN:
        if name not in PF:
            for smi in ts.apply(s, name).values():
                PF[name] = fdiff(counts(smi), c0)
                break
PLIST = sorted(((p[0], d) for p, d in PATHS.items()), key=lambda kv: kv[1])
log("one-step transforms", len(PLIST))

# ---------- val_np targets ----------
CV = os.path.dirname(
    sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0]
)
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TEST = pd.read_parquet(f"{CV}/test.parquet").sort_values(
    "base_peak_intensity", ascending=False, kind="stable"
)
T, Q = {}, {}
for r in truth.itertuples(index=False):
    m = Chem.MolFromSmiles(r.normalized_smiles)
    if m is not None:
        T[str(r.molecule_id)] = dict(
            set="np",
            smiles=r.normalized_smiles,
            ik=std_key(r.normalized_smiles),
            mass=Descriptors.ExactMolWt(m),
        )
for r in TEST.itertuples(index=False):
    mid = str(r.molecule_id)
    if mid not in T or sum(x[0] == str(r.ionization_mode) for x in Q.get(mid, [])) >= Q_PER_MODE:
        continue
    Q.setdefault(mid, []).append(
        (
            str(r.ionization_mode),
            float(r.precursor_mz),
            top(ts.prep(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))),
        )
    )
NP_KEYS = {v["ik"] for v in T.values()}

# ---------- pass 1: library structures ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
STRUCT = {}  # ik14 -> dict(smiles, libs Counter)
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).to_pandas()
    lib = h.ingest_lib.astype(str)
    sel = ~lib.str.startswith("enveda")
    for ik, smi, lb in zip(h.inchikey14[sel], h.normalized_smiles[sel], lib[sel], strict=True):
        e = STRUCT.setdefault(ik, dict(smiles=smi, libs=Counter()))
        e["libs"][lb] += 1
SK, SM = [], []
for ik, e in STRUCT.items():
    m = Chem.MolFromSmiles(e["smiles"]) if isinstance(e["smiles"], str) else None
    if m is not None:
        SK.append(ik)
        SM.append(Descriptors.ExactMolWt(m))
SM = np.array(SM)
o = np.argsort(SM)
SK, SM = [SK[i] for i in o], SM[o]
log("library structures", len(STRUCT), "with a mass", len(SK))

# pseudo targets: random library structures in the val_np mass range, not val_np answers
rng = np.random.default_rng(0)
lo_m, hi_m = np.percentile([t["mass"] for t in T.values()], [2, 98])
pool = [i for i in range(len(SK)) if lo_m <= SM[i] <= hi_m and SK[i] not in NP_KEYS]
for i in rng.choice(pool, size=min(N_PSEUDO * 2, len(pool)), replace=False):
    ik = SK[int(i)]
    T[f"ps_{ik}"] = dict(set="pseudo", smiles=STRUCT[ik]["smiles"], ik=ik, mass=float(SM[int(i)]))
PSEUDO_IK = {t["ik"]: k for k, t in T.items() if t["set"] == "pseudo"}

# candidate parents: mass match for some one-step transform
CAND = {}
for tid, t in T.items():
    c = {}
    for name, d in PLIST:
        a = np.searchsorted(SM, t["mass"] - d - MASS_TOL)
        b = np.searchsorted(SM, t["mass"] - d + MASS_TOL, "right")
        for i in range(a, b):
            if SK[i] != t["ik"]:
                c.setdefault(SK[i], []).append(name)
    if len(c) > MAX_PARENTS:
        log("cap", tid, len(c))
        c = dict(sorted(c.items())[:MAX_PARENTS])
    CAND[tid] = c
need = set().union(*[set(c) for c in CAND.values()])
log(
    "candidate parents per target: median",
    int(np.median([len(c) for c in CAND.values()])),
    "union",
    len(need),
)

# ---------- pass 2: spectra of candidate parents and pseudo-target queries ----------
SPEC = {}
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14"]).to_pandas()
    ext = ~h.ingest_lib.astype(str).str.startswith("enveda")
    sel = ext & (h.inchikey14.isin(need) | h.inchikey14.isin(PSEUDO_IK))
    if not sel.any():
        continue
    cols = [
        "inchikey14",
        "ionization_mode",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    tab = pf.read_row_group(g, columns=cols).to_pandas().loc[sel.to_numpy()]
    for r in tab.itertuples(index=False):
        mode, prec = str(r.ionization_mode), float(r.precursor_mz)
        spec = None
        if r.inchikey14 in need:
            L = SPEC.setdefault(r.inchikey14, {}).setdefault(mode, [])
            if len(L) < ROWS_PER_MODE:
                spec = top(ts.prep(r.ms2_mzs, r.ms2_normalized_intensities, prec))
                if len(spec[0]) >= 3:
                    L.append((prec, spec))
        tid = PSEUDO_IK.get(r.inchikey14)
        if tid is not None and sum(x[0] == mode for x in Q.get(tid, [])) < Q_PER_MODE:
            spec = (
                spec
                if spec is not None
                else top(ts.prep(r.ms2_mzs, r.ms2_normalized_intensities, prec))
            )
            if len(spec[0]) >= 3:
                Q.setdefault(tid, []).append((mode, prec, spec))
# keep N_PSEUDO pseudo targets that have query spectra
ps = [k for k, t in T.items() if t["set"] == "pseudo" and Q.get(k)][:N_PSEUDO]
T = {k: t for k, t in T.items() if t["set"] == "np" or k in set(ps)}
log("parents with spectra", len(SPEC), "targets", Counter(t["set"] for t in T.values()))

_F = {}


def formula_of(ik):
    if ik not in _F:
        _F[ik] = counts(STRUCT[ik]["smiles"])
    return _F[ik]


# ---------- per target ----------
REC = {}
timed_out = False
for n_done, (tid, t) in enumerate(T.items()):
    if time.time() - T0 > TIME_GUARD:
        timed_out = True
        break
    tf = counts(t["smiles"])
    rows = []
    for ik, names in CAND[tid].items():
        best = (0.0, 0, 0)
        c0 = 0.0
        for mode, qp, qs in Q.get(tid, []):
            for rp, rs in SPEC.get(ik, {}).get(mode, []):
                v = modcos2(qs, rs, qp - rp)
                if v[1] >= 4 and v[0] > best[0]:
                    best = v
                w = modcos2(qs, rs, 0.0)
                if w[1] >= 4:
                    c0 = max(c0, w[0])
        fd = fdiff(tf, formula_of(ik))
        reach = [
            n for n in names if PF[n] == fd and t["ik"] in ts.generate(STRUCT[ik]["smiles"], (n,))
        ]
        libs = STRUCT[ik]["libs"]
        rows.append(
            [
                ik,
                STRUCT[ik]["smiles"],
                round(best[0], 4),
                best[1],
                best[2],
                round(c0, 4),
                names,
                reach,
                sorted(libs),
                sum(libs.values()),
                ik in SPEC,
            ]
        )
    REC[tid] = dict(
        set=t["set"],
        ik=t["ik"],
        smiles=t["smiles"],
        mass=t["mass"],
        queries=[
            [m, p, s[0].round(4).tolist(), s[1].round(5).tolist()] for m, p, s in Q.get(tid, [])
        ],
        parents=rows,
    )
    if n_done % 50 == 0:
        log(
            f"target {n_done + 1}/{len(T)} ({t['set']}): parents {len(rows)}, reach {sum(bool(r[7]) for r in rows)}"
        )

COLS = [
    "ik",
    "smiles",
    "mc",
    "mc_n",
    "mc_shift_n",
    "cos0",
    "paths",
    "reach",
    "libs",
    "n_rows",
    "has_spec",
]
json.dump(dict(cols=COLS, records=REC), open(f"{OUT}/parents.json", "w"))
summ = {}
for s in ("np", "pseudo"):
    R = [r for r in REC.values() if r["set"] == s]
    summ[s] = dict(
        targets=len(R),
        reach=sum(any(p[7] for p in r["parents"]) for r in R),
        median_parents=float(np.median([len(r["parents"]) for r in R])) if R else 0,
    )
json.dump(
    dict(timed_out=timed_out, seconds=time.time() - T0, **summ),
    open(f"{OUT}/summary.json", "w"),
    indent=1,
)
pd.DataFrame(
    dict(
        id=[k for k, t in T.items() if t["set"] == "np"],
        answer=[t["smiles"] for t in T.values() if t["set"] == "np"],
    )
).to_csv(f"{OUT}/truth_harness.csv", index=False)
log("done", json.dumps(summ))
