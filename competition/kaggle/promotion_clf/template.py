# Library-match features for a promotion classifier (Issue #37). The public overlay promotes its best library
# structure to rank 1 at cosine >= 0.80. Here the same match (sqrt-intensity greedy cosine, 0.015 Da, same polarity,
# precursor within 10 ppm + 0.002 Da, >= 4 matched peaks, best per structure) is run for two query sets:
#   train: N_TRAIN molecules of enveda-180 (timsTOF, synthetic; disjoint from val_np), up to 5 spectra each;
#   eval:  val_np (enveda-np-examples, timsTOF natural products) from the pipeline-CV run (Issue #29);
# against every non-enveda train row, in two scenarios: closed (library as is) and open (the answer's rows removed).
# Output: match_train.json / match_eval.json with the top structures and their match features. CPU only.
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
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
T0 = time.time()
OUT = "/kaggle/working"
TOL, PPM, ABS, MIN_MATCH = 0.015, 10e-6, 0.002, 4
N_TRAIN, SPEC_PER_MOL, TOP = 3000, 5, 10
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


# ---------- eval queries: val_np ----------
CV = os.path.dirname(sorted(glob.glob("/kaggle/input/**/cv_out/truth.csv", recursive=True), key=len)[0])
truth = pd.read_csv(f"{CV}/truth.csv", dtype=str)
TRUTH = {str(m): k for m, k in zip(truth.molecule_id, truth.mkey, strict=True)}
TEST = pd.read_parquet(f"{CV}/test.parquet")
Q = []
for r in TEST.itertuples(index=False):
    Q.append(
        dict(
            mid=str(r.molecule_id),
            split="eval",
            mode=str(r.ionization_mode),
            prec=float(r.precursor_mz),
            spec=prep(r.ms2_mzs, r.ms2_normalized_intensities),
        )
    )
eval_keys = set(TRUTH.values())

# ---------- train queries: a seeded sample of enveda-180 molecules ----------
TRAIN = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
pf = pq.ParquetFile(TRAIN)
iks = set()
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14"]).to_pandas()
    iks.update(h.inchikey14[h.ingest_lib.astype(str) == "enveda-180"].astype(str).tolist())
iks = sorted(iks)
rng = np.random.default_rng(0)
pick = set(rng.choice(iks, size=min(len(iks), int(N_TRAIN * 1.1)), replace=False).tolist())
log("enveda-180 molecules", len(iks), "sampled", len(pick))
got = {}
for g in range(pf.num_row_groups):
    h = pf.read_row_group(g, columns=["ingest_lib", "inchikey14"]).to_pandas()
    sel = ((h.ingest_lib.astype(str) == "enveda-180") & h.inchikey14.astype(str).isin(pick)).to_numpy()
    if not sel.any():
        continue
    cols = ["inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz", "ms2_mzs"]
    cols += ["ms2_normalized_intensities"]
    tab = pf.read_row_group(g, columns=cols).to_pandas().loc[sel]
    for r in tab.itertuples(index=False):
        L = got.setdefault(str(r.inchikey14), [])
        if len(L) < SPEC_PER_MOL:
            L.append(r)
n_tr = 0
for ik, rows in got.items():
    k = key(rows[0].normalized_smiles)
    if not k or k in eval_keys or n_tr >= N_TRAIN:
        continue
    mid = "e_" + ik
    TRUTH[mid] = k
    n_tr += 1
    for r in rows:
        Q.append(
            dict(
                mid=mid,
                split="train",
                mode=str(r.ionization_mode),
                prec=float(r.precursor_mz),
                spec=prep(r.ms2_mzs, r.ms2_normalized_intensities),
            )
        )
SPLIT = {q["mid"]: q["split"] for q in Q}
NQ = {}
for q in Q:
    NQ[q["mid"]] = NQ.get(q["mid"], 0) + 1
log("queries", len(Q), "spectra; molecules", len(NQ), "train", n_tr)

QP = {}
for i, q in enumerate(Q):
    QP.setdefault(q["mode"], []).append((q["prec"], i))
QP = {m: (np.array([p for p, _ in v]), np.array([i for _, i in v])) for m, v in QP.items()}
for m in QP:
    o = np.argsort(QP[m][0])
    QP[m] = (QP[m][0][o], QP[m][1][o])

# ---------- library scan (non-enveda train rows near a query precursor) ----------
COLS = ["ingest_lib", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
COLS += ["inchikey14", "normalized_smiles", "instrument_type"]
best = {}  # mid -> {ik14: [cos, matched, smiles, lib, instrument, n_rows, {query idx: cos}, ppm at best]}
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
        seen_mid = set()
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
                d[r.inchikey14] = e = [0.0, 0, r.normalized_smiles, r.ingest_lib, r.instrument_type, 0, {}, 0.0]
            if q["mid"] not in seen_mid:
                e[5] += 1
                seen_mid.add(q["mid"])
            if n >= MIN_MATCH:
                e[6][i] = max(e[6].get(i, 0.0), float(c))
                if c > e[0]:
                    e[0], e[1], e[3], e[4] = float(c), int(n), r.ingest_lib, r.instrument_type
                    e[7] = (lp - q["prec"]) / q["prec"] * 1e6
    log(f"row group {g + 1}/{pf.num_row_groups}: library rows kept {n_lib}, cosine pairs {n_pairs}")

# ---------- per molecule: ranked structures with features, closed / open ----------
MATCH = {"train": {}, "eval": {}}
for mid, target in TRUTH.items():
    d = best.get(mid, {})
    ranked = sorted(d.items(), key=lambda kv: -kv[1][0])
    rows = []
    for ik, (c, n, smi, lib, inst, nr, qb, ppm) in ranked[: 3 * TOP]:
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
                q_hit=sum(v >= 0.6 for v in qb.values()),
                q_mean=float(sum(qb.values()) / NQ[mid]),
                ppm=ppm,
            )
        )
    MATCH[SPLIT[mid]][mid] = dict(
        truth=target,
        n_query=NQ[mid],
        n_structures=len(d),
        closed=rows[:TOP],
        open=[x for x in rows if x["key"] != target][:TOP],
    )


def summary(split, th):
    out = {}
    for sc in ("closed", "open"):
        right = wrong = 0
        for m in MATCH[split].values():
            top = m[sc][0] if m[sc] else None
            if top and top["cos"] >= th:
                right += top["key"] == m["truth"]
                wrong += top["key"] != m["truth"]
        out[sc] = dict(right=right, wrong=wrong)
    return out


REPORT = {
    "n_library_rows": n_lib,
    "n_cosine_pairs": n_pairs,
    "molecules": {s: len(v) for s, v in MATCH.items()},
    "promotion_080": {s: summary(s, 0.80) for s in MATCH},
}
for s, v in MATCH.items():
    json.dump(v, open(f"{OUT}/match_{s}.json", "w"))
REPORT["seconds"] = time.time() - T0
json.dump(REPORT, open(f"{OUT}/promotion_clf.json", "w"), indent=1)
print(json.dumps(REPORT, indent=1))
