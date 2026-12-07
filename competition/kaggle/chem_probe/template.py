# Chemistry probe (Issues #71 / #72 / #73): do the three chemistry scores prefer the true structure over
# same-formula library structures? CPU, no leakage: K1 is leave-one-out, K2 is trained on enveda-180 only
# (val_np and a held-out part of enveda-180 are never used for training), K3 is a rule table (nothing learned).
import glob
import json
import os
import random
import subprocess
import sys
import time
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if _tag in w]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whl[0]], check=True)
from rdkit import Chem  # noqa: E402

# ==== chem_rules (inlined by build.py) ====
#CHEM_RULES#
# ==== end chem_rules ====

T0 = time.time()
OUT = os.environ.get("PROBE_OUT", "/kaggle/working")
DATA = os.environ.get("PROBE_DATA") or os.path.dirname(
    sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
)
N_LR = int(os.environ.get("PROBE_N_LR", "60000"))
N_HOLD = int(os.environ.get("PROBE_N_HOLD", "2500"))
MAX_DECOY = 30
MIN_POS = int(os.environ.get("PROBE_MIN_POS", "300"))
NP_LIBS = ["riken", "gnps", "massbank", "mona", "msdial", "spectraverse", "pluskal_ms2"]
SEED = 0


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


rng = random.Random(SEED)
light_cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "adduct"]
light = pq.read_table(f"{DATA}/train.parquet", columns=light_cols).to_pandas()
log("train rows", len(light))
uniq = light.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib"]]
uniq = uniq.dropna(subset=["normalized_smiles", "molecular_formula"]).reset_index(drop=True)

val_np_keys = sorted(set(light.loc[light.ingest_lib == "enveda-np-examples", "inchikey14"]))
e180 = light[light.ingest_lib == "enveda-180"]
e180_keys = sorted(set(e180.inchikey14))
hold_keys = sorted(rng.sample(e180_keys, min(N_HOLD, len(e180_keys))))
log("val_np", len(val_np_keys), "hold180", len(hold_keys))

# ---------- K1 table: public-library structures (not enveda-180) ----------
t = EnvTable()
for smi in uniq.loc[uniq.ingest_lib.isin(NP_LIBS), "normalized_smiles"]:
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        t.add(m)
log("K1 table structures", t.total, "envs", len(t.n))

# ---------- K2 model: enveda-180 structures minus the held-out part ----------
hold_set = set(hold_keys)
adduct_sets = e180[e180.adduct.isin(ADDUCTS)].groupby("inchikey14")["adduct"].agg(set)
lr_keys = [k for k in e180_keys if k not in hold_set]
rng.shuffle(lr_keys)
lr_keys = lr_keys[:N_LR]
smi_of = dict(zip(uniq.inchikey14, uniq.normalized_smiles))
X, rows = [], []
for k in lr_keys:
    m = Chem.MolFromSmiles(smi_of.get(k, ""))
    if m is None:
        continue
    X.append(functional_features(m))
    rows.append(adduct_sets.get(k, set()))
X = np.array(X)
mean, std = X.mean(0), X.std(0) + 1e-6
Xs = (X - mean) / std
coefs = {}
for a in ADDUCTS:
    y = np.array([a in r for r in rows], dtype=np.float64)
    if y.sum() < MIN_POS:
        log("K2 skip", a, int(y.sum()))
        continue
    w, b = fit_logreg(Xs, y, l2=10.0)
    coefs[a] = (w.tolist(), b)
    log("K2 fit", a, "pos", int(y.sum()), "of", len(y))
model = AdductModel(coefs, mean.tolist(), std.tolist())
json.dump(
    dict(names=K2_NAMES, mean=mean.tolist(), std=std.tolist(), coefs=coefs),
    open(f"{OUT}/k2_model.json", "w"),
)

# ---------- evaluation sets ----------
by_formula = uniq.groupby("molecular_formula")["inchikey14"].apply(list).to_dict()
heavy_cols = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def spectra_for(keys, lib):
    tb = pq.read_table(
        f"{DATA}/train.parquet", columns=heavy_cols, filters=[("ingest_lib", "=", lib)]
    ).to_pandas()
    tb = tb[tb.inchikey14.isin(set(keys))]
    out = {}
    for r in tb.itertuples(index=False):
        out.setdefault(r.inchikey14, []).append(
            dict(adduct=r.adduct, precursor_mz=r.precursor_mz, mzs=r.ms2_mzs, ints=r.ms2_normalized_intensities)
        )
    return out


def evaluate(name, keys, lib):
    spec = spectra_for(keys, lib)
    records = []
    for k in keys:
        if k not in spec:
            continue
        smi = smi_of.get(k)
        truth = Chem.MolFromSmiles(smi) if smi else None
        if truth is None:
            continue
        form = _formula_of.get(k)
        pool = [d for d in by_formula.get(form, []) if d != k]
        if not pool:
            continue
        rng2 = random.Random(zlib.crc32(k.encode()))
        rng2.shuffle(pool)
        decoys = [(d, Chem.MolFromSmiles(smi_of[d])) for d in pool[:MAX_DECOY]]
        decoys = [(d, m) for d, m in decoys if m is not None]
        if not decoys:
            continue
        observed = {s["adduct"] for s in spec[k] if s["adduct"] in ADDUCT_SHIFT}
        seen = observed_rules(spec[k])
        cand = [("truth", truth)] + decoys
        k1 = [t.score(m) for _, m in cand]
        k2 = [model.score(observed, functional_features(m)) for _, m in cand]
        k3 = [rule_score(m, seen)[0] for _, m in cand]
        wk = water_ladder(spec[k])
        k4 = [water_score(m, wk) for _, m in cand]
        records.append(
            dict(set=name, key=k, n_decoy=len(decoys), n_obs_rules=len(seen), water_k=wk,
                 k1=k1, k2=k2, k3=k3, k4=k4)
        )
    return records


_formula_of = dict(zip(uniq.inchikey14, uniq.molecular_formula))
records = evaluate("val_np", val_np_keys, "enveda-np-examples") + evaluate("hold180", hold_keys, "enveda-180")
log("evaluated molecules", len(records))


def summarize(recs, method):
    pairs = wins = ties = 0
    top1 = exp1 = 0.0
    diffs = []
    for r in recs:
        s = r[method]
        tr, de = s[0], s[1:]
        w = sum(tr > d for d in de)
        ti = sum(tr == d for d in de)
        pairs += len(de)
        wins += w
        ties += ti
        n_better = len(de) - w - ti
        top1 += 1.0 / (1 + ti) if n_better == 0 else 0.0
        exp1 += 1.0 / (1 + len(de))
        diffs += [tr - d for d in de]
    diffs = np.array(diffs)
    out = dict(
        molecules=len(recs),
        pairs=pairs,
        auc=(wins + 0.5 * ties) / max(pairs, 1),
        tie_rate=ties / max(pairs, 1),
        top1=top1,
        top1_random=exp1,
    )
    sd = float(diffs[diffs != 0].std()) if (diffs != 0).any() else 0.0
    out["margin_table"] = []
    for mult in (0.25, 0.5, 1.0, 1.5, 2.0):
        m = mult * sd
        if m <= 0:
            continue
        good, bad = int((diffs >= m).sum()), int((diffs <= -m).sum())
        out["margin_table"].append(
            dict(margin=round(m, 4), mult=mult, truth_wins=good, truth_loses=bad,
                 precision=good / max(good + bad, 1), coverage=(good + bad) / max(pairs, 1))
        )
    return out


summary = {}
for setname in ("val_np", "hold180"):
    recs = [r for r in records if r["set"] == setname]
    summary[setname] = {m: summarize(recs, m) for m in ("k1", "k2", "k3", "k4")}
    summary[setname]["k3_fired"] = float(np.mean([r["n_obs_rules"] > 0 for r in recs])) if recs else 0.0
    summary[setname]["k4_fired"] = float(np.mean([r["water_k"] > 0 for r in recs])) if recs else 0.0
    summary[setname]["mean_decoys"] = float(np.mean([r["n_decoy"] for r in recs])) if recs else 0.0
summary["k1_db"] = dict(structures=t.total, envs=len(t.n))
json.dump(summary, open(f"{OUT}/probe_summary.json", "w"), indent=1)
json.dump(records, open(f"{OUT}/probe_records.json", "w"))
print(json.dumps(summary, indent=1))
log("done")
