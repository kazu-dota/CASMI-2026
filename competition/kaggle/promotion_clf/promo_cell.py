# ===== LIBRARY-MATCH PROMOTION CLASSIFIER (Issue #37) =====
# Runs after the pipeline. Matches the test queries (and, for training, the enveda-np-examples queries) against every
# non-enveda train row: sqrt-intensity greedy cosine, 0.015 Da, same polarity, precursor within 10 ppm + 0.002 Da,
# >= 4 matched peaks, best per structure. A logistic regression on 13 match features, fitted here on
# enveda-np-examples (closed: library as is; open: the answer's rows removed), says whether the best library
# structure is the answer. Its threshold gives as many open-scenario false promotions as the cosine >= 0.80 rule.
# PROMO_ADD: a promoted structure that is not rank 1 goes to rank 1 (the old rank 1 moves to rank 2).
# PROMO_DEMOTE: rank 1 that equals a best library structure with cosine >= 0.80 that the classifier rejects swaps
# with rank 2. In the scoring rerun any failure keeps submission.csv untouched.
import glob as _pg
import json as _pj
import os as _po
import time as _pt
import traceback as _ptb

import numpy as _np
import pandas as _pd
import pyarrow.parquet as _pq

PROMO_ADD = True
PROMO_DEMOTE = False
_P_TOL, _P_PPM, _P_ABS, _P_MIN = 0.015, 10e-6, 0.002, 4
_P_RULE, _P_MINCOS, _P_C = 0.80, 0.5, 1.0


def _promo(is_rerun):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    t0 = _pt.time()
    work = "/kaggle/working"
    kc, fc = {}, {}

    def key(s):
        if s not in kc:
            m = Chem.MolFromSmiles(s) if s else None
            try:
                kc[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    def formula(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s) if s else None
            fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        return fc[s]

    def prep(mz, it):
        mz = _np.asarray(mz, dtype=_np.float64)
        it = _np.asarray(it, dtype=_np.float64)
        ok = _np.isfinite(mz) & _np.isfinite(it) & (it > 0)
        mz, it = mz[ok], _np.sqrt(it[ok])
        o = _np.argsort(mz)
        return mz[o], it[o]

    def cos_greedy(q, r):
        (m1, a), (m2, b) = q, r
        if len(m1) == 0 or len(m2) == 0:
            return 0.0, 0
        lo = _np.searchsorted(m2, m1 - _P_TOL, "left")
        hi = _np.searchsorted(m2, m1 + _P_TOL, "right")
        pi, pj, pv = [], [], []
        for i in range(len(m1)):
            for j in range(lo[i], hi[i]):
                pi.append(i)
                pj.append(j)
                pv.append(a[i] * b[j])
        if not pv:
            return 0.0, 0
        order = _np.argsort(-_np.asarray(pv), kind="stable")
        ui, uj, num, n = set(), set(), 0.0, 0
        for k in order:
            i, j = pi[k], pj[k]
            if i in ui or j in uj:
                continue
            ui.add(i)
            uj.add(j)
            num += pv[k]
            n += 1
        den = float(_np.sqrt((a * a).sum() * (b * b).sum())) or 1.0
        return num / den, n

    train = sorted(_pg.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
    comp = _po.path.dirname(train)
    sub_path = _po.path.join(work, "submission.csv")
    sub = _pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    test = _pd.read_parquet(_po.path.join(comp, "test.parquet"))
    pf = _pq.ParquetFile(train)

    # queries: test (split "test") and enveda-np-examples (split "fit", answer known)
    Q, truth = [], {}
    for r in test.itertuples(index=False):
        Q.append(dict(mid="t_" + str(r.molecule_id), mode=str(r.ionization_mode), prec=float(r.precursor_mz),
                      spec=prep(r.ms2_mzs, r.ms2_normalized_intensities)))
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "ionization_mode", "precursor_mz", "ms2_mzs",
            "ms2_normalized_intensities"]
    for g in range(pf.num_row_groups):
        h = pf.read_row_group(g, columns=["ingest_lib"]).to_pandas()
        sel = (h.ingest_lib.astype(str) == "enveda-np-examples").to_numpy()
        if not sel.any():
            continue
        for r in pf.read_row_group(g, columns=cols).to_pandas().loc[sel].itertuples(index=False):
            mid = "f_" + str(r.inchikey14)
            if mid not in truth:
                truth[mid] = key(r.normalized_smiles)
            Q.append(dict(mid=mid, mode=str(r.ionization_mode), prec=float(r.precursor_mz),
                          spec=prep(r.ms2_mzs, r.ms2_normalized_intensities)))
    nq = {}
    for q in Q:
        nq[q["mid"]] = nq.get(q["mid"], 0) + 1
    print(f"PROMO queries {len(Q)} spectra, test molecules {sub.shape[0]}, fit molecules {len(truth)}", flush=True)
    qp = {}
    for i, q in enumerate(Q):
        qp.setdefault(q["mode"], []).append((q["prec"], i))
    qp = {m: (_np.array([p for p, _ in v]), _np.array([i for _, i in v])) for m, v in qp.items()}
    for m in qp:
        o = _np.argsort(qp[m][0])
        qp[m] = (qp[m][0][o], qp[m][1][o])

    best = {}
    lcols = ["ingest_lib", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
             "inchikey14", "normalized_smiles", "instrument_type"]
    for g in range(pf.num_row_groups):
        head = pf.read_row_group(g, columns=["ingest_lib", "ionization_mode", "precursor_mz"]).to_pandas()
        keep = (~head.ingest_lib.astype(str).str.startswith("enveda")).to_numpy()
        lp_all = head.precursor_mz.to_numpy(dtype=_np.float64)
        hit = _np.zeros(len(head), dtype=bool)
        for mode, (ps, _) in qp.items():
            sel = (head.ionization_mode.astype(str) == mode).to_numpy() & keep
            k = _np.clip(_np.searchsorted(ps, lp_all), 1, len(ps) - 1)
            near = _np.minimum(_np.abs(ps[k] - lp_all), _np.abs(ps[k - 1] - lp_all))
            hit |= sel & (near <= lp_all * _P_PPM + _P_ABS + 1e-6)
        if not hit.any():
            continue
        for r in pf.read_row_group(g, columns=lcols).to_pandas().loc[hit].itertuples(index=False):
            ps, qi = qp[str(r.ionization_mode)]
            lp = float(r.precursor_mz)
            w = lp * _P_PPM + _P_ABS + 1e-6
            a, b = _np.searchsorted(ps, lp - w), _np.searchsorted(ps, lp + w, "right")
            rs, seen = None, set()
            for i in qi[a:b]:
                q = Q[i]
                if abs(q["prec"] - lp) > q["prec"] * _P_PPM + _P_ABS:
                    continue
                if rs is None:
                    rs = prep(r.ms2_mzs, r.ms2_normalized_intensities)
                c, n = cos_greedy(q["spec"], rs)
                d = best.setdefault(q["mid"], {})
                e = d.get(r.inchikey14)
                if e is None:
                    d[r.inchikey14] = e = [0.0, 0, r.normalized_smiles, r.instrument_type, 0, {}, 0.0]
                if q["mid"] not in seen:
                    e[4] += 1
                    seen.add(q["mid"])
                if n >= _P_MIN:
                    e[5][i] = max(e[5].get(i, 0.0), float(c))
                    if c > e[0]:
                        e[0], e[1], e[3] = float(c), int(n), r.instrument_type
                        e[6] = (lp - q["prec"]) / q["prec"] * 1e6
    print(f"PROMO library scan done {_pt.time() - t0:.0f}s", flush=True)

    def ranked(mid, drop=None):
        d = best.get(mid, {})
        rows = []
        for _ik, (c, n, smi, inst, nr, qb, ppm) in sorted(d.items(), key=lambda kv: -kv[1][0])[:30]:
            k = key(smi)
            if drop is not None and k == drop:
                continue
            rows.append(dict(key=k, smiles=smi, formula=formula(smi), cos=c, matched=n, instrument=inst,
                             n_rows=nr, q_hit=sum(v >= 0.6 for v in qb.values()),
                             q_mean=float(sum(qb.values()) / nq[mid]), ppm=ppm))
            if len(rows) >= 10:
                break
        return rows

    def feats(mid, rows):
        t, alts = rows[0], rows[1:]
        same = [a["cos"] for a in alts if a["formula"] == t["formula"]]
        inst = str(t["instrument"]).lower()
        return [t["cos"], t["matched"], _np.log1p(t["n_rows"]), t["cos"] - (alts[0]["cos"] if alts else 0.0),
                t["cos"] - (max(same) if same else 0.0), len(same),
                sum(a["cos"] >= t["cos"] - 0.05 for a in alts), _np.log1p(len(best.get(mid, {}))),
                float("qft" in inst or "orbi" in inst or "ft" in inst), t["q_hit"] / max(nq[mid], 1), t["q_mean"],
                abs(t["ppm"]), alts[0]["matched"] if alts else 0]

    X, y, grp, scn = [], [], [], []
    for mid, tk in truth.items():
        for sc, rows in (("closed", ranked(mid)), ("open", ranked(mid, drop=tk))):
            if rows and rows[0]["cos"] >= _P_MINCOS:
                X.append(feats(mid, rows))
                y.append(rows[0]["key"] == tk)
                grp.append(mid)
                scn.append(sc)
    X, y, scn = _np.array(X, float), _np.array(y, float), _np.array(scn)
    mu, sd = X.mean(0), X.std(0) + 1e-9

    def fit(Xs, ys):  # L2 logistic regression, sklearn's objective with C = _P_C, Newton steps
        A = _np.hstack([Xs, _np.ones((len(Xs), 1))])
        w = _np.zeros(A.shape[1])
        reg = _np.eye(A.shape[1]) / _P_C
        reg[-1, -1] = 1e-6
        for _ in range(50):
            p = 1.0 / (1.0 + _np.exp(-_np.clip(A @ w, -30, 30)))
            grad = A.T @ (p - ys) + reg @ w
            hess = (A * (p * (1 - p))[:, None]).T @ A + reg
            step = _np.linalg.lstsq(hess, grad, rcond=None)[0]
            w -= step
            if _np.abs(step).max() < 1e-8:
                break
        return w

    def score(w, Xs):
        return 1.0 / (1.0 + _np.exp(-_np.clip(_np.hstack([Xs, _np.ones((len(Xs), 1))]) @ w, -30, 30)))

    Z = (X - mu) / sd
    mids = sorted(set(grp))
    fold = {m: i % 5 for i, m in enumerate(_np.random.default_rng(0).permutation(mids))}
    f = _np.array([fold[m] for m in grp])
    oof = _np.zeros(len(y))
    for k in range(5):
        oof[f == k] = score(fit(Z[f != k], y[f != k]), Z[f == k])
    op = scn == "open"
    n_rule = int((X[op, 0] >= _P_RULE).sum())
    thr = float(_np.sort(oof[op])[::-1][n_rule - 1]) if n_rule > 0 else 1.0
    w = fit(Z, y)
    cl = scn == "closed"
    aud = dict(fit_samples=len(y), fit_positives=int(y.sum()), threshold=thr, rule_open_false=n_rule,
               oof_closed_right=int(((oof >= thr) & cl & (y > 0)).sum()),
               oof_open_false=int(((oof >= thr) & op).sum()),
               rule_closed_right=int(((X[:, 0] >= _P_RULE) & cl & (y > 0)).sum()))
    print("PROMO fit", _pj.dumps(aud), flush=True)

    lists = {m: [s for s in x.split(";") if s] for m, x in zip(sub.molecule_id, sub.smiles)}
    added = demoted = scored = 0
    for m, L in lists.items():
        rows = ranked("t_" + str(m))
        if not rows or rows[0]["cos"] < _P_MINCOS:
            continue
        scored += 1
        p = float(score(w, ((_np.array([feats("t_" + str(m), rows)], float) - mu) / sd))[0])
        top = rows[0]
        k1 = key(L[0]) if L else None
        if PROMO_ADD and p >= thr and top["key"] and top["key"] != k1:
            rest = [s for s in L if key(s) != top["key"]]
            lists[m] = ([top["smiles"]] + rest)[:25]
            added += 1
        elif PROMO_DEMOTE and p < thr and top["cos"] >= _P_RULE and len(L) > 1 and top["key"] == k1:
            lists[m] = [L[1], L[0]] + L[2:]
            demoted += 1
    aud.update(scored=scored, added=added, demoted=demoted, seconds=round(_pt.time() - t0, 1))
    print("PROMO", _pj.dumps(aud), flush=True)
    sub.to_csv(_po.path.join(work, "submission_before_promo.csv"), index=False)
    res = sub.assign(smiles=[";".join(lists[m]) for m in sub.molecule_id])
    assert len(res) == len(sub)
    res.to_csv(sub_path + ".promo_tmp", index=False)
    _po.replace(sub_path + ".promo_tmp", sub_path)
    _pj.dump(aud, open(_po.path.join(work, "promo_audit.json"), "w"), indent=1)


_promo_rerun = bool(_po.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
try:
    _promo(_promo_rerun)
except Exception:
    _ptb.print_exc()
    if not _promo_rerun:
        raise
