# Two-step reachability of val_np answers from library structures (Issue #44). CPU only, nothing learned.
# For every val_np answer T:
#   reach: is there a library structure P (with spectra) and a path of one or two transforms (twostep.py) with
#          T in path(P)? (standard InChIKey14; the formula change must match the path, then the path is applied)
#   rank:  candidate parents = library structures whose mass is T's mass minus some path's mass change. Each is scored
#          by the best modified cosine between T's query spectra and its library spectra (same polarity). Where does
#          the best reaching parent rank?
#   generator: the top-K parents by modified cosine, every path whose mass change fits T's mass (+-MASS_TOL; T's
#          formula is not used), all sites -> how many distinct products, and is T among them?
# Libraries: "ext" = non-enveda train rows; "ext+np" = ext plus the other val_np molecules (enveda-np-examples).
# The answer is used only as the label and to fix the target mass (a stand-in for the precursor).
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
    _whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]], check=True)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402

OUT = os.environ.get("TWO_STEP_OUT", "/kaggle/working")
sys.path.insert(0, OUT)
import twostep as ts  # noqa: E402  (written by the first cell)

RDLogger.DisableLog("rdApp.*")
T0 = time.time()
MASS_TOL = 0.002  # Da, parent mass vs target mass minus path change
ROWS_PER_MODE = 2  # library spectra kept per (structure, polarity)
Q_PER_MODE = 3  # query spectra used per polarity (highest base peak first)
TOP_PEAKS = 40
KS = (1, 3, 5, 8)
K_PRED = 5
MAX_PARENTS = int(os.environ.get("TWO_STEP_MAX_PARENTS", "3000"))  # per molecule, by mass match
TIME_GUARD = float(os.environ.get("TWO_STEP_HOURS", "8")) * 3600
ADDUCT = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003289,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}
print("python", sys.version, flush=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def std_key(s):
    m = Chem.MolFromSmiles(s) if s else None
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def counts(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    f = rdMolDescriptors.CalcMolFormula(m)
    out = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        out[el] += int(n) if n else 1
    return out


def fdiff(a, b):
    d = Counter(a)
    d.subtract(b)
    return frozenset((k, v) for k, v in d.items() if v)


# ---------- answers and queries ----------
CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TEST = pd.read_parquet(f"{CV}/test.parquet")
T = {}
for r in truth.itertuples(index=False):
    m = Chem.MolFromSmiles(r.normalized_smiles)
    if m is None:
        continue
    T[str(r.molecule_id)] = dict(
        smiles=r.normalized_smiles, ik=std_key(r.normalized_smiles), mass=Descriptors.ExactMolWt(m)
    )
    T[str(r.molecule_id)]["f"] = counts(r.normalized_smiles)
Q = {}
TEST = TEST.sort_values("base_peak_intensity", ascending=False, kind="stable")
for r in TEST.itertuples(index=False):
    if sum(x[0] == str(r.ionization_mode) for x in Q.get(str(r.molecule_id), [])) >= Q_PER_MODE:
        continue
    spec = ts.prep(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
    if len(spec[0]) > TOP_PEAKS:
        keep = np.sort(np.argsort(-spec[1])[:TOP_PEAKS])
        spec = (spec[0][keep], spec[1][keep])
    Q.setdefault(str(r.molecule_id), []).append((str(r.ionization_mode), float(r.precursor_mz), spec))
NP_KEYS = {v["ik"] for v in T.values()}

# ---------- paths and their formula changes ----------
PATHS = ts.paths(2)
PF = {}
for s in ts.PROBES:  # formula change of each single transform, from probe products
    c0 = counts(s)
    for name in ts.RXN:
        if name not in PF:
            for smi in ts.apply(s, name).values():
                PF[name] = fdiff(counts(smi), c0)
                break


def path_formula(p):
    tot = Counter()
    for name in p:
        tot.update(dict(PF[name]))
    return frozenset((k, v) for k, v in tot.items() if v)


PFORM = {p: path_formula(p) for p in PATHS}
PLIST = sorted(PATHS.items(), key=lambda kv: kv[1])
PD = np.array([d for _, d in PLIST])
log("answers", len(T), "paths", len(PATHS), "(one-step", sum(len(p) == 1 for p in PATHS), ")")

# ---------- pass 1: library structures and masses ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
STRUCT = {}  # std ik14 -> dict(smiles, ext: bool, np: bool)
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).to_pandas()
    lib = h.ingest_lib.astype(str)
    sel = ~lib.str.startswith("enveda") | (lib == "enveda-np-examples")
    for ik, smi, lb in zip(h.inchikey14[sel], h.normalized_smiles[sel], lib[sel], strict=True):
        e = STRUCT.get(ik)
        if e is None:
            e = STRUCT[ik] = dict(smiles=smi, ext=False, np=False)
        if lb == "enveda-np-examples":
            e["np"] = True
        else:
            e["ext"] = True
log("library structures", len(STRUCT))
SK, SM = [], []
for ik, e in STRUCT.items():
    m = Chem.MolFromSmiles(e["smiles"]) if isinstance(e["smiles"], str) else None
    if m is None:
        continue
    SK.append(ik)
    SM.append(Descriptors.ExactMolWt(m))
SM = np.array(SM)
o = np.argsort(SM)
SK, SM = [SK[i] for i in o], SM[o]
log("structures with a mass", len(SK))

# candidate parents per molecule: mass match for some path (formula checked later, only for reachability)
CAND = {}
for mid, t in T.items():
    c = {}
    for p, d in PLIST:
        target = t["mass"] - d
        a, b = np.searchsorted(SM, target - MASS_TOL), np.searchsorted(SM, target + MASS_TOL, "right")
        for i in range(a, b):
            if SK[i] != t["ik"]:
                c.setdefault(SK[i], []).append(p)
    if len(c) > MAX_PARENTS:  # cap the work per molecule (deterministic subset, counted in the log)
        log("cap", mid, len(c))
        c = dict(sorted(c.items())[:MAX_PARENTS])
    CAND[mid] = c
need = set().union(*[set(c) for c in CAND.values()])
log("candidate parents per molecule: median", int(np.median([len(c) for c in CAND.values()])), "union", len(need))

# ---------- pass 2: spectra of candidate parents ----------
SPEC = {}  # ik -> {mode: [(prec, spec)]}
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14"]).to_pandas()
    lib = h.ingest_lib.astype(str)
    sel = ((~lib.str.startswith("enveda")) | (lib == "enveda-np-examples")) & h.inchikey14.isin(need)
    if not sel.any():
        continue
    cols = ["inchikey14", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    tab = pf.read_row_group(g, columns=cols).to_pandas().loc[sel.to_numpy()]
    for r in tab.itertuples(index=False):
        L = SPEC.setdefault(r.inchikey14, {}).setdefault(str(r.ionization_mode), [])
        if len(L) >= ROWS_PER_MODE:
            continue
        spec = ts.prep(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
        if len(spec[0]) > TOP_PEAKS:
            keep = np.sort(np.argsort(-spec[1])[:TOP_PEAKS])
            spec = (spec[0][keep], spec[1][keep])
        if len(spec[0]) >= 3:
            L.append((float(r.precursor_mz), spec))
log("parents with spectra", len(SPEC))


def parent_score(mid, ik):
    best, bn = 0.0, 0
    for mode, qp, qs in Q.get(mid, []):
        for rp, rs in SPEC.get(ik, {}).get(mode, []):
            c, n = ts.modcos(qs, rs, qp - rp)
            if n >= 4 and c > best:
                best, bn = c, n
    return best, bn


_F = {}


def formula_of(ik):
    if ik not in _F:
        _F[ik] = counts(STRUCT[ik]["smiles"])
    return _F[ik]


# ---------- per molecule ----------
REC = {}
PRED = {sc: [] for sc in ("ext", "ext+np")}
timed_out = False
for n_done, (mid, t) in enumerate(T.items()):
    if time.time() - T0 > TIME_GUARD:
        timed_out = True
        break
    cand = CAND[mid]
    scored = {}
    for ik in cand:
        if ik in SPEC:
            scored[ik] = parent_score(mid, ik)
    # reachability (formula filter, then apply the path)
    reach = []  # (ik, path)
    for ik, ps in cand.items():
        if ik not in SPEC:
            continue
        fd = fdiff(t["f"], formula_of(ik))
        for p in ps:
            if PFORM[p] != fd:
                continue
            if t["ik"] in ts.generate(STRUCT[ik]["smiles"], p):
                reach.append((ik, p))
    rec = dict(n_cand=len(cand), n_scored=len(scored), reach=[[ik, list(p)] for ik, p in reach])
    for sc in ("ext", "ext+np"):
        ok = {ik: v for ik, v in scored.items() if STRUCT[ik]["ext"] or (sc == "ext+np" and STRUCT[ik]["np"])}
        order = sorted(ok, key=lambda k: (-ok[k][0], k))
        rank = {k: i + 1 for i, k in enumerate(order)}
        r1 = [rank[ik] for ik, p in reach if ik in rank and len(p) == 1]
        r2 = [rank[ik] for ik, p in reach if ik in rank and len(p) == 2]
        s = dict(
            n_parents=len(order),
            reach1=bool(r1),
            reach2=bool(r2),
            best_rank1=min(r1) if r1 else None,
            best_rank2=min(r2) if r2 else None,
            cos_rank1=ok[order[min(r1) - 1]][0] if r1 else None,
            cos_rank2=ok[order[min(r2) - 1]][0] if r2 else None,
            top_cos=ok[order[0]][0] if order else 0.0,
        )
        # generator: top-K parents, every path whose mass change fits T's mass
        seen, prods, gen = set(), [], {}
        for i, ik in enumerate(order[: max(KS)]):
            for p in sorted(cand[ik], key=len):  # one-step products are labelled first
                for k, smi in ts.generate(STRUCT[ik]["smiles"], p).items():
                    if k in seen:
                        continue
                    seen.add(k)
                    prods.append((i + 1, len(p), k, smi))
        for K in KS:
            sel = [x for x in prods if x[0] <= K]
            gen[str(K)] = dict(
                n1=sum(x[1] == 1 for x in sel),
                n2=sum(x[1] == 2 for x in sel),
                hit1=any(x[2] == t["ik"] and x[1] == 1 for x in sel),
                hit2=any(x[2] == t["ik"] and x[1] == 2 for x in sel),
            )
        s["gen"] = gen
        # harness prediction: products of the top K_PRED parents, by parent rank, then steps
        ranked = sorted((x for x in prods if x[0] <= K_PRED), key=lambda x: (x[0], x[1]))
        for j, x in enumerate(ranked[:25]):
            PRED[sc].append((mid, j + 1, x[3]))
        rec[sc] = s
    REC[mid] = rec
    if n_done % 25 == 0:
        log(f"molecule {n_done + 1}/{len(T)}: parents {len(cand)}, scored {len(scored)}, reach {len(reach)}")


# ---------- summary ----------
def summary(sc):
    R = [r[sc] for r in REC.values()]
    r1 = [r for r in R if r["reach1"]]
    only2 = [r for r in R if r["reach2"] and not r["reach1"]]
    not1 = [r for r in R if not r["reach1"]]
    out = dict(
        molecules=len(R),
        reach1=len(r1),
        reach2_any=sum(r["reach2"] for r in R),
        not_reach1=len(not1),
        reach2_only=len(only2),
        reach2_only_rank_le5=sum(r["best_rank2"] <= 5 for r in only2),
        reach1_rank_le5=sum(r["best_rank1"] <= 5 for r in r1),
        median_parents=float(np.median([r["n_parents"] for r in R])),
    )
    for K in KS:
        g = [r["gen"][str(K)] for r in R]
        out[f"gen_top{K}"] = dict(
            hit_any=sum(x["hit1"] or x["hit2"] for x in g),
            hit_first_as_1step=sum(x["hit1"] for x in g),
            median_n1=float(np.median([x["n1"] for x in g if x["n1"] + x["n2"]] or [0])),
            median_n2=float(np.median([x["n2"] for x in g if x["n1"] + x["n2"]] or [0])),
            molecules_with_products=sum(1 for x in g if x["n1"] + x["n2"]),
        )
    return out


REPORT = dict(timed_out=timed_out, molecules_done=len(REC), seconds=None)
for sc in ("ext", "ext+np"):
    REPORT[sc] = summary(sc)
    pd.DataFrame(PRED[sc], columns=["id", "rank", "candidate"]).to_csv(
        f"{OUT}/pred_{sc.replace('+', '_')}.csv", index=False
    )
pd.DataFrame(dict(id=list(T), answer=[T[m]["smiles"] for m in T])).to_csv(f"{OUT}/truth_harness.csv", index=False)
REPORT["seconds"] = time.time() - T0
json.dump(REC, open(f"{OUT}/two_step_records.json", "w"))
json.dump(REPORT, open(f"{OUT}/two_step.json", "w"), indent=1)
print(json.dumps(REPORT, indent=1))
