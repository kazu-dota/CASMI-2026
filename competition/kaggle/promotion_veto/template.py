# Promotion-veto check on val_np (Issue #33). The public stack's external-library overlay promotes its best library
# structure to rank 1 at cosine >= 0.80 (rank 2 at 0.72-0.80). On natural products it also promotes a same-formula
# isomer when the answer has no library spectrum (yuna5577's leak-free benchmark: 32 % false promotions). Here:
#   1. re-implement the overlay match (sqrt-intensity greedy cosine, 0.015 Da, same polarity, precursor within
#      10 ppm + 0.002 Da, >= 4 matched peaks) of the val_np timsTOF queries against every non-enveda train row,
#      in two scenarios: closed (library as is) and open (the answer's rows removed);
#   2. score each promoted structure and its same-formula alternatives (the pipeline-CV top 25 + library structures
#      in the window) with ICEBERG 2.1 and GLACIER, which were trained outside the competition data.
# No competition-trained weights are involved. Raw outputs only; the veto rules are analysed offline.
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
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
T0 = time.time()
OUT = "/kaggle/working"
TOL, PPM, ABS, MIN_MATCH = 0.015, 10e-6, 0.002, 4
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


def formula(s, cache={}):
    if s not in cache:
        m = Chem.MolFromSmiles(s) if s else None
        cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
    return cache[s]


CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TRUTH = dict(zip(truth.molecule_id, truth.mkey))
TEST = pd.read_parquet(f"{CV}/test.parquet")
sub = pd.read_csv(f"{CV}/submission_before_vt.csv", dtype=str, keep_default_na=False)
LISTS = {m: [t for t in x.split(";") if t][:25] for m, x in zip(sub.molecule_id, sub.smiles)}
log("queries", len(TEST), "spectra /", TEST.molecule_id.nunique(), "molecules")


def prep(mz, it):
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], np.sqrt(it[ok])
    o = np.argsort(mz)
    return mz[o], it[o]


def cos_greedy(q, r):
    (m1, a), (m2, b) = q, r
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0
    lo = np.searchsorted(m2, m1 - TOL, "left")
    hi = np.searchsorted(m2, m1 + TOL, "right")
    pi, pj, pv = [], [], []
    for i in range(len(m1)):
        for j in range(lo[i], hi[i]):
            pi.append(i)
            pj.append(j)
            pv.append(a[i] * b[j])
    if not pv:
        return 0.0, 0
    order = np.argsort(-np.asarray(pv), kind="stable")
    ui, uj, num, n = set(), set(), 0.0, 0
    for k in order:
        i, j = pi[k], pj[k]
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        num += pv[k]
        n += 1
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) or 1.0
    return num / den, n


# ---------- queries ----------
Q = []
for r in TEST.itertuples(index=False):
    Q.append(
        dict(
            mid=str(r.molecule_id),
            mode=str(r.ionization_mode),
            prec=float(r.precursor_mz),
            spec=prep(r.ms2_mzs, r.ms2_normalized_intensities),
        )
    )
QP = {}
for i, q in enumerate(Q):
    QP.setdefault(q["mode"], []).append((q["prec"], i))
QP = {m: (np.array([p for p, _ in v]), np.array([i for _, i in v])) for m, v in QP.items()}
for m in QP:
    o = np.argsort(QP[m][0])
    QP[m] = (QP[m][0][o], QP[m][1][o])

# ---------- library scan (non-enveda train rows near a query precursor) ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
COLS = [
    "ingest_lib",
    "ionization_mode",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "inchikey14",
    "normalized_smiles",
    "adduct",
    "instrument_type",
]
best = {}  # mid -> {ik14: [best_cos, matched, smiles, lib, instrument, n_rows]}
n_lib = n_pairs = 0
for g in range(pf.num_row_groups):
    head = pf.read_row_group(g, columns=["ingest_lib", "ionization_mode", "precursor_mz"]).to_pandas()
    keep = (~head.ingest_lib.astype(str).str.startswith("enveda")).to_numpy()
    lp_all = head.precursor_mz.to_numpy(dtype=np.float64)
    hit = np.zeros(len(head), dtype=bool)
    for mode, (ps, _) in QP.items():
        sel = (head.ionization_mode.astype(str) == mode).to_numpy() & keep
        k = np.clip(np.searchsorted(ps, lp_all), 1, len(ps) - 1)
        near = np.minimum(np.abs(ps[k] - lp_all), np.abs(ps[k - 1] - lp_all))
        hit |= sel & (near <= lp_all * PPM + ABS + 1e-6)
    if not hit.any():
        continue
    tab = pf.read_row_group(g, columns=COLS).to_pandas().loc[hit]
    n_lib += len(tab)
    for r in tab.itertuples(index=False):
        ps, qi = QP[str(r.ionization_mode)]
        lp = float(r.precursor_mz)
        w = lp * PPM + ABS + 1e-6
        a, b = np.searchsorted(ps, lp - w), np.searchsorted(ps, lp + w, "right")
        rs = None
        for i in qi[a:b]:
            q = Q[i]
            if abs(q["prec"] - lp) > q["prec"] * PPM + ABS:
                continue
            if rs is None:
                rs = prep(r.ms2_mzs, r.ms2_normalized_intensities)
            c, n = cos_greedy(q["spec"], rs)
            n_pairs += 1
            d = best.setdefault(q["mid"], {})
            e = d.get(r.inchikey14)
            if e is None:
                d[r.inchikey14] = e = [0.0, 0, r.normalized_smiles, r.ingest_lib, r.instrument_type, 0]
            e[5] += 1
            if n >= MIN_MATCH and c > e[0]:
                e[0], e[1], e[3], e[4] = float(c), int(n), r.ingest_lib, r.instrument_type
    log(f"row group {g + 1}/{pf.num_row_groups}: library rows kept {n_lib}, cosine pairs {n_pairs}")

# ---------- per molecule: ranked structures, closed / open ----------
MATCH = {}
for mid, target in TRUTH.items():
    d = best.get(mid, {})
    ranked = sorted(d.items(), key=lambda kv: -kv[1][0])
    rows = []
    for ik, (c, n, smi, lib, inst, nr) in ranked[:30]:
        rows.append(
            dict(
                ik14=ik,
                key=key(smi),
                smiles=smi,
                formula=formula(smi),
                cos=c,
                matched=n,
                lib=lib,
                instrument=inst,
                n_rows=nr,
            )
        )
    MATCH[mid] = dict(
        truth=target,
        n_structures=len(d),
        closed=rows[:10],
        open=[x for x in rows if x["key"] != target][:10],
    )


def summary(th):
    out = {}
    for sc in ("closed", "open"):
        right = wrong = 0
        for m in MATCH.values():
            top = m[sc][0] if m[sc] else None
            if top and top["cos"] >= th:
                if top["key"] == m["truth"]:
                    right += 1
                else:
                    wrong += 1
        out[sc] = dict(right=right, wrong=wrong)
    return out


REPORT = {
    "n_library_rows": n_lib,
    "n_cosine_pairs": n_pairs,
    "promotion_080": summary(0.80),
    "promotion_072": summary(0.72),
    "molecules": len(TRUTH),
}
log("promotions", json.dumps(REPORT))
json.dump(MATCH, open(f"{OUT}/match.json", "w"))

# ---------- ICEBERG + GLACIER on the promoted structure and its same-formula alternatives ----------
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
        log("[fwd] rdkit 2025.3.6 ->", [os.path.basename(c) for c in rd])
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
    for mid, m in MATCH.items():
        tops = [m[sc][0] for sc in ("closed", "open") if m[sc] and m[sc][0]["cos"] >= 0.60]
        if not tops:
            continue
        fs = {t["formula"] for t in tops}
        pool = [t["smiles"] for t in tops]
        pool += [s for s in LISTS.get(mid, []) if formula(s) in fs]
        pool += [x["smiles"] for sc in ("closed", "open") for x in m[sc] if x["formula"] in fs]
        seen, L = set(), []
        for s in pool:
            k = key(s) or s
            if k not in seen:
                seen.add(k)
                L.append(s)
        if len(L) >= 2:
            cands[mid] = L[:40]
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
json.dump(REPORT, open(f"{OUT}/promotion_veto.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
