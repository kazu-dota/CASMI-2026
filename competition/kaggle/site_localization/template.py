# Site localisation on val_np (Issue #35). For every val_np answer T that is a one-step derivative t(P) of a library
# structure P (a non-enveda train row with a spectrum), list the positional isomers t(P) and score them:
#   - loc: which fragments of P's library spectrum appear shifted by delta in the query (siteloc.py, nothing learned);
#   - ICEBERG 2.1 / GLACIER (trained outside the competition data) on the same isomers.
# The answer is used only to pick the (T, P, t) triples and as the label; T's own library rows are never read.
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
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

OUT = "/kaggle/working"
sys.path.insert(0, OUT)
import siteloc as sl  # noqa: E402  (written by the first cell)

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
T0 = time.time()
MASS_TOL = 0.003
MAX_ROWS = 12  # library rows kept per (structure, polarity)
ADDUCT_SHIFT = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823}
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


def std_key(s):
    m = Chem.MolFromSmiles(s)
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TEST = pd.read_parquet(f"{CV}/test.parquet")
DELTA = sl.transform_deltas()
T = {}
for r in truth.itertuples(index=False):
    m = Chem.MolFromSmiles(r.normalized_smiles)
    if m is None:
        continue
    T[str(r.molecule_id)] = dict(
        mkey=r.mkey,
        ik=std_key(r.normalized_smiles),
        smiles=r.normalized_smiles,
        mass=Descriptors.ExactMolWt(m),
        formula=rdMolDescriptors.CalcMolFormula(m),
    )
log("answers", len(T), "transforms", len(DELTA))

# parent neutral masses that could reach an answer in one step
need = sorted((t["mass"] - d, mid, tf) for mid, t in T.items() for tf, d in DELTA.items())
NEED_M = np.array([x[0] for x in need])

# ---------- library scan: non-enveda rows whose neutral mass is near a needed parent mass ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
COLS = ["ingest_lib", "ionization_mode", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
COLS += ["inchikey14", "normalized_smiles", "instrument_type"]
LIB = {}  # ik14 -> dict(smiles, rows={mode: [(adduct, prec, mz, it, instrument)]})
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
        e = LIB.setdefault(r.inchikey14, dict(smiles=r.normalized_smiles, rows={}))
        L = e["rows"].setdefault(str(r.ionization_mode), [])
        if len(L) < MAX_ROWS:
            L.append(
                (
                    str(r.adduct),
                    float(r.precursor_mz),
                    np.asarray(r.ms2_mzs, np.float64),
                    np.asarray(r.ms2_normalized_intensities, np.float64),
                    str(r.instrument_type),
                )
            )
            n_rows += 1
    log(f"row group {g + 1}/{pf.num_row_groups}: structures {len(LIB)}, rows kept {n_rows}")

# ---------- reachable (T, P, t) ----------
TRIPLES = []
n_mass = n_formula = 0
for ik, e in LIB.items():
    P = Chem.MolFromSmiles(e["smiles"])
    if P is None:
        continue
    pm = Descriptors.ExactMolWt(P)
    a, b = np.searchsorted(NEED_M, pm - MASS_TOL), np.searchsorted(NEED_M, pm + MASS_TOL, "right")
    if b <= a:
        continue
    by_tf = {}
    for _, mid, tf in need[a:b]:
        by_tf.setdefault(tf, []).append(mid)
    n_mass += 1
    der = sl.derivatives(P, std_key, only=set(by_tf))
    for tf, mids in by_tf.items():
        grp = der.get(tf, {})
        for mid in mids:
            if T[mid]["ik"] in grp:
                n_formula += 1
                TRIPLES.append((mid, ik, tf))
log("parents in mass window", n_mass, "reachable triples", len(TRIPLES), "molecules", len({x[0] for x in TRIPLES}))


# ---------- localisation ----------
def query_spec(mid, mode):
    rows = TEST[(TEST.molecule_id.astype(str) == mid) & (TEST.ionization_mode.astype(str) == mode)]
    if rows.empty:
        return None, None, False
    prec = float(np.median(rows.precursor_mz.astype(float)))
    spec = sl.consensus(list(zip(rows.ms2_mzs, rows.ms2_normalized_intensities, strict=True)), prec)
    na = rows.adduct.astype(str).str.contains("Na").mean() > 0.5
    return spec, prec, bool(na)


FRAG = {}
RES = {}
for mid, ik, tf in TRIPLES:
    e = LIB[ik]
    P = Chem.MolFromSmiles(e["smiles"])
    grp = sl.derivatives(P, key, only={tf}).get(tf, {})
    keys = list(grp)
    if T[mid]["mkey"] not in keys:
        continue
    rec = dict(
        parent_ik=ik,
        parent_smiles=e["smiles"],
        transform=tf,
        keys=keys,
        smiles=[grp[k]["smiles"] for k in keys],
        loc=[0.0] * len(keys),
        n_inf=0,
        modes=[],
        n_parent_rows=0,
        instruments=[],
    )
    if len(keys) >= 2:
        if ik not in FRAG:
            FRAG[ik] = sl.fragments(P)
        flat = [s for k in keys for s in grp[k]["sites"]]
        owner = [i for i, k in enumerate(keys) for _ in grp[k]["sites"]]
        tot = np.zeros(len(keys))
        for mode, prow in e["rows"].items():
            qs, qprec, na = query_spec(mid, mode)
            if qs is None:
                continue
            pprec = float(np.median([x[1] for x in prow]))
            ps = sl.consensus([(x[2], x[3]) for x in prow], pprec)
            if ps is None:
                continue
            ann = sl.annotate(FRAG[ik], ps[0], mode, na)
            sc, ninf = sl.site_scores(ps, qs, ann, DELTA[tf], flat)
            best = np.full(len(keys), -np.inf)
            for o, v in zip(owner, sc, strict=True):
                best[o] = max(best[o], v)
            tot += best
            rec["n_inf"] += ninf
            rec["modes"].append(mode)
            rec["n_parent_rows"] += len(prow)
            rec["instruments"] += sorted({x[4] for x in prow})
        rec["loc"] = tot.tolist()
    RES.setdefault(mid, dict(truth=T[mid]["mkey"], groups=[]))["groups"].append(rec)
sizes = [len(g["keys"]) for m in RES.values() for g in m["groups"]]
REPORT = dict(
    answers=len(T),
    library_structures=len(LIB),
    library_rows=n_rows,
    parents_in_mass_window=n_mass,
    triples=len(TRIPLES),
    molecules_reachable=len(RES),
    groups=len(sizes),
    groups_ge2=sum(s >= 2 for s in sizes),
    molecules_ge2=sum(any(len(g["keys"]) >= 2 and g["modes"] for g in m["groups"]) for m in RES.values()),
)
log("localisation", json.dumps(REPORT))
json.dump(RES, open(f"{OUT}/loc.json", "w"))

# ---------- ICEBERG + GLACIER on the isomer groups ----------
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
        """The pipeline's cp313 fix: install the package wheels with the rdkit 2025.3.6 build that matches this
        interpreter, then write the marker install_site() checks so it skips pip."""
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

    cands = {}
    for mid, m in RES.items():
        seen, L = set(), []
        for g in m["groups"]:
            if len(g["keys"]) < 2:
                continue
            for k, s in zip(g["keys"], g["smiles"], strict=True):
                if k not in seen:
                    seen.add(k)
                    L.append(s)
        if len(L) >= 2:
            cands[mid] = L[:120]
    log("[fwd] molecules to score", len(cands), "candidates", sum(map(len, cands.values())))
    items = ice_fuse.build_ice_input(TEST, cands, covered_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ice = ice_fuse.run_ice(
        ice_pkg, items, workdir=f"{OUT}/ice_work", device=dev, budget_s=5400.0, site=f"{OUT}/ice_site"
    )
    gl = gl_fuse.run_gl(
        gl_pkg,
        items,
        workdir=f"{OUT}/gl_work",
        device=dev,
        budget_s=5400.0,
        site=f"{OUT}/ice_site",
        wheels=os.path.join(ice_pkg, "wheels"),
    )
    log(f"[fwd] ice={len(ice)} gl={len(gl)}")
    fwd = {
        mid: {"cands": L, "keys": [key(s) for s in L], "ice": ice.get(mid), "gl": gl.get(mid)}
        for mid, L in cands.items()
    }
    json.dump(fwd, open(f"{OUT}/fwd_scores.json", "w"), default=float)
    REPORT["fwd_molecules"] = len(cands)
except Exception as exc:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    REPORT["fwd_error"] = repr(exc)

for d in ("ice_work", "gl_work", "ice_site"):
    shutil.rmtree(f"{OUT}/{d}", ignore_errors=True)
REPORT["seconds"] = time.time() - T0
json.dump(REPORT, open(f"{OUT}/site_localization.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
