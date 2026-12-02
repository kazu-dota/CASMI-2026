# Own virtual natural-product channel on val_np, open scenario (Issue #43; Issue #49 runs it with the extended
# transform table of siteloc.py). For every val_np molecule:
#   1. parents: non-enveda library structures whose neutral mass is the query's minus a transform delta (reaction
#      SMARTS of siteloc.py); the answer's own structure never serves as a parent (open: the answer is not in the library);
#   2. evidence per parent: modified cosine between the query and the parent's library spectra of the same adduct
#      (shift = precursor difference), the rule the public tier uses as "parent-spectrum evidence";
#   3. candidates: one-step derivatives t(P) of the top parents whose mass matches the query;
#   4. ICEBERG 2.1 + GLACIER (trained outside the competition data) score the first candidates.
# The answer is read only to drop its own structure from the parent list; the labels are joined later (analyze.py).
import glob
import json
import os
import shutil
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
from rdkit.Chem import Descriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

OUT = "/kaggle/working"
sys.path.insert(0, OUT)
import siteloc as sl  # noqa: E402  (written by the first cell)

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
T0 = time.time()
SMOKE = int(os.environ.get("C2_SMOKE", "0"))
MASS_TOL = 0.003  # Da, parent exact mass vs needed mass, and candidate mass vs query mass
TOL = 0.015  # Da, peak matching
MAX_ROWS = 8  # library rows kept per (structure, adduct)
PMAX = 40  # parents per molecule that are expanded into derivatives
CMAX = 60  # candidates per molecule written out
KFWD = 30  # candidates per molecule scored by ICEBERG / GLACIER
P = 1.007276
WAT = 18.010565
ADDUCT_SHIFT = {
    "[M+H]+": P,
    "[M-H]-": -P,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": P - WAT,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}
print("python", sys.version, flush=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def key(s, cache={}):
    if s not in cache:
        m = Chem.MolFromSmiles(s) if s else None
        try:
            cache[s] = Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] if m is not None else None
        except Exception:
            cache[s] = None
    return cache[s]


def std_key(s, cache={}):
    if s not in cache:
        m = Chem.MolFromSmiles(s)
        try:
            cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            cache[s] = None
    return cache[s]


def modcos(q, r, shift):
    """greedy modified cosine of two consensus spectra (unit-norm sqrt weights) -> (score, matched peaks)"""
    (m1, x), (m2, y) = q, r
    pairs = []
    for s in (0.0, shift) if abs(shift) > TOL else (0.0,):
        lo = np.searchsorted(m2, m1 - s - TOL)
        hi = np.searchsorted(m2, m1 - s + TOL, "right")
        for i in np.flatnonzero(hi > lo):
            for j in range(lo[i], hi[i]):
                pairs.append((x[i] * y[j], i, j))
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, tot, n = set(), set(), 0.0, 0
    for v, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        tot += v
        n += 1
    return float(tot), n


# ---------- queries ----------
CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
ANS_IK = {}
for r in truth.itertuples(index=False):
    ANS_IK[str(r.molecule_id)] = std_key(r.normalized_smiles)
TEST = pd.read_parquet(f"{CV}/test.parquet")
TEST = TEST[TEST.adduct.astype(str).isin(ADDUCT_SHIFT)]
Q = {}
for mid, g in TEST.groupby(TEST.molecule_id.astype(str)):
    neu = (g.precursor_mz.astype(float) - g.adduct.astype(str).map(ADDUCT_SHIFT)).to_numpy()
    spec = {}
    for ad, h in g.groupby(g.adduct.astype(str)):
        prec = float(np.median(h.precursor_mz.astype(float)))
        c = sl.consensus(list(zip(h.ms2_mzs, h.ms2_normalized_intensities, strict=True)), prec)
        if c is not None:
            spec[ad] = (prec, c)
    Q[mid] = dict(mass=float(np.median(neu)), spec=spec)
if SMOKE:
    Q = dict(list(Q.items())[:SMOKE])
DELTA = sl.transform_deltas()
log("queries", len(Q), "transforms", len(DELTA))

need = sorted((q["mass"] - d, mid, tf) for mid, q in Q.items() for tf, d in DELTA.items())
NEED_M = np.array([x[0] for x in need])

# ---------- library scan ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
COLS = ["ingest_lib", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
COLS += ["inchikey14", "normalized_smiles"]
LIB = {}  # inchikey14 -> dict(smiles, rows={adduct: [(prec, mz, it)]}, n)
n_rows = 0
for g in range(pf.num_row_groups):
    head = pf.read_row_group(g, columns=["ingest_lib", "precursor_mz", "adduct"]).to_pandas()
    keep = (~head.ingest_lib.astype(str).str.startswith("enveda")).to_numpy()
    shift = head.adduct.astype(str).map(ADDUCT_SHIFT).to_numpy(dtype=np.float64)
    neu = head.precursor_mz.to_numpy(dtype=np.float64) - shift
    ok = keep & np.isfinite(neu)
    k = np.clip(np.searchsorted(NEED_M, neu), 1, len(NEED_M) - 1)
    near = np.minimum(np.abs(NEED_M[k] - neu), np.abs(NEED_M[k - 1] - neu))
    hit = ok & (near <= 0.02)
    if not hit.any():
        continue
    tab = pf.read_row_group(g, columns=COLS).to_pandas().loc[hit]
    for r in tab.itertuples(index=False):
        e = LIB.setdefault(str(r.inchikey14), dict(smiles=r.normalized_smiles, rows={}, n=0))
        e["n"] += 1
        L = e["rows"].setdefault(str(r.adduct), [])
        if len(L) < MAX_ROWS:
            L.append((float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities))
            n_rows += 1
    log(f"row group {g + 1}/{pf.num_row_groups}: structures {len(LIB)}, rows kept {n_rows}")

# exact parent masses, consensus spectra per adduct
PM = {}
for ik, e in LIB.items():
    m = Chem.MolFromSmiles(e["smiles"])
    if m is not None:
        PM[ik] = Descriptors.ExactMolWt(m)
PIK = np.array(sorted(PM, key=PM.get))
PMS = np.array([PM[i] for i in PIK])
PSPEC = {}


def pspec(ik):
    if ik not in PSPEC:
        out = {}
        for ad, rows in LIB[ik]["rows"].items():
            prec = float(np.median([x[0] for x in rows]))
            c = sl.consensus([(x[1], x[2]) for x in rows], prec)
            if c is not None:
                out[ad] = (prec, c)
        PSPEC[ik] = out
    return PSPEC[ik]


log("library structures with a mass", len(PM))

# ---------- per molecule: parents, evidence, derivatives ----------
RES = {}
n_par_tot = 0
for qi, (mid, q) in enumerate(Q.items()):
    ans_ik = ANS_IK.get(mid)
    par = {}  # ik -> set(transforms)
    for tf, d in DELTA.items():
        want = q["mass"] - d
        a, b = np.searchsorted(PMS, want - MASS_TOL), np.searchsorted(PMS, want + MASS_TOL, "right")
        for ik in PIK[a:b]:
            if ik != ans_ik:
                par.setdefault(str(ik), set()).add(tf)
    ev = []
    for ik, tfs in par.items():
        best, bn = 0.0, 0
        ps = pspec(ik)
        for ad, (qprec, qs) in q["spec"].items():
            if ad in ps:
                pprec, rs = ps[ad]
                c, n = modcos(qs, rs, qprec - pprec)
                if c > best:
                    best, bn = c, n
        ev.append((best if bn >= 3 else 0.0, bn, ik, sorted(tfs)))
    ev.sort(key=lambda x: (-x[0], -LIB[x[2]]["n"]))
    n_par_tot += len(ev)
    cands = {}
    for rank, (c, n, ik, tfs) in enumerate(ev[:PMAX]):
        pm = Chem.MolFromSmiles(LIB[ik]["smiles"])
        for tf, grp in sl.derivatives(pm, std_key, only=set(tfs)).items():
            for cik, e in grp.items():
                cm = Chem.MolFromSmiles(e["smiles"])
                if cm is None or abs(Descriptors.ExactMolWt(cm) - q["mass"]) > MASS_TOL:
                    continue
                x = cands.setdefault(cik, dict(smiles=e["smiles"], ik=cik, cos=c, matched=n, parent=ik,
                                               parent_rank=rank, parent_rows=LIB[ik]["n"], tf=tf, n_par=0,
                                               n_sites=len(e["sites"]), group=0))
                x["n_par"] += 1
    # group size = number of candidates from the same (parent, transform)
    gs = {}
    for x in cands.values():
        gs[(x["parent"], x["tf"])] = gs.get((x["parent"], x["tf"]), 0) + 1
    for x in cands.values():
        x["group"] = gs[(x["parent"], x["tf"])]
    L = sorted(cands.values(), key=lambda x: (-x["cos"], -x["n_par"], -x["parent_rows"]))[:CMAX]
    for x in L:
        x["key"] = key(x["smiles"])
    RES[mid] = dict(
        mass=q["mass"],
        adducts=sorted(q["spec"]),
        n_parents=len(ev),
        parents=[dict(ik=ik, cos=c, matched=n, tfs=tfs, rows=LIB[ik]["n"]) for c, n, ik, tfs in ev[:200]],
        n_cands=len(cands),
        cand_iks=sorted(cands),
        cands=L,
    )
    if qi % 25 == 0:
        log(f"molecule {qi + 1}/{len(Q)}: parents {len(ev)}, candidates {len(cands)}")
REPORT = dict(molecules=len(RES), library_structures=len(LIB), library_rows=n_rows, parent_pairs=n_par_tot)
log("channel", json.dumps(REPORT))
json.dump(RES, open(f"{OUT}/c2.json", "w"), default=float)

# ---------- ICEBERG + GLACIER on the first candidates ----------
try:
    import torch
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    gl_hits = sorted(
        [p for p in glob.glob("/kaggle/input/**/gl_runner.py", recursive=True) if "glacier" in p.lower()], key=len
    )
    ice_hits = sorted(
        [p for p in glob.glob("/kaggle/input/**/fuse.py", recursive=True) if "iceberg" in p.lower()], key=len
    )
    gl_pkg, ice_pkg = os.path.dirname(gl_hits[0]), os.path.dirname(ice_hits[0])

    def preseed_site(pkg, site):
        """install the package wheels with the rdkit 2025.3.6 build that matches this interpreter (pipeline's fix)"""
        srcs = sorted(
            glob.glob(os.path.join(pkg, "wheels", "*.whl.ice")) + glob.glob(os.path.join(pkg, "wheels", "*.whl"))
        )
        keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
        tags = set(sys_tags())
        cand = sorted(
            glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*"))
            + glob.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl*", recursive=True)
        )
        rd = [w for w in cand if tags.intersection(parse_wheel_filename(os.path.basename(w).removesuffix(".ice"))[3])]
        keep += rd[:1]
        wdir = os.path.join(site, ".wheels")
        os.makedirs(wdir, exist_ok=True)
        whl = []
        for w in keep:
            dst = os.path.join(wdir, os.path.basename(w).removesuffix(".ice"))
            shutil.copyfile(w, dst)
            whl.append(dst)
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile"]
        cmd += ["--disable-pip-version-check", "--upgrade", "--target", site] + whl
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log("[fwd] preseed rc", r.returncode, (r.stdout or "")[-400:])
        shutil.rmtree(wdir, ignore_errors=True)
        open(os.path.join(site, ".ice_site_ok"), "w").write(chr(10).join(os.path.basename(w) for w in srcs))

    preseed_site(ice_pkg, f"{OUT}/ice_site")
    sys.path.insert(0, gl_pkg)
    sys.path.insert(0, ice_pkg)
    import fuse as ice_fuse
    import gl_fuse

    cands = {mid: [x["smiles"] for x in m["cands"][:KFWD]] for mid, m in RES.items() if len(m["cands"]) >= 2}
    log("[fwd] molecules to score", len(cands), "candidates", sum(map(len, cands.values())))
    items = ice_fuse.build_ice_input(TEST, cands, covered_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ice = ice_fuse.run_ice(
        ice_pkg, items, workdir=f"{OUT}/ice_work", device=dev, budget_s=9000.0, site=f"{OUT}/ice_site"
    )
    gl = gl_fuse.run_gl(
        gl_pkg,
        items,
        workdir=f"{OUT}/gl_work",
        device=dev,
        budget_s=9000.0,
        site=f"{OUT}/ice_site",
        wheels=os.path.join(ice_pkg, "wheels"),
    )
    log(f"[fwd] ice={len(ice)} gl={len(gl)}")
    fwd = {mid: {"cands": L, "ice": ice.get(mid), "gl": gl.get(mid)} for mid, L in cands.items()}
    json.dump(fwd, open(f"{OUT}/fwd_scores.json", "w"), default=float)
    REPORT["fwd_molecules"] = len(cands)
except Exception as exc:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    REPORT["fwd_error"] = repr(exc)

for d in ("ice_work", "gl_work", "ice_site"):
    shutil.rmtree(f"{OUT}/{d}", ignore_errors=True)
REPORT["seconds"] = time.time() - T0
json.dump(REPORT, open(f"{OUT}/c2_channel.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
