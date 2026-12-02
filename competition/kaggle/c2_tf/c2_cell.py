# ===== OWN VIRTUAL NATURAL-PRODUCT CHANNEL (Issue #43, transform table of Issue #49) =====
# Runs after the pipeline. Same channel as competition/kaggle/c2_tf/template.py (validated on val_np, open
# scenario): parents = non-enveda library structures whose neutral mass is the query's minus one of 47 transform
# deltas, ranked by the modified cosine of their library spectra (same adduct); candidates = one-step derivatives of
# the first C2_PMAX parents; the first C2_KFWD candidates are re-ranked by z(parent cosine) + mean z(ICEBERG, GLACIER).
# Insertion: the channel's first candidate goes to rank C2_RANK when its parent cosine >= C2_MINCOS and the pipeline
# does not already hold it above that rank. Ranks 1..C2_RANK-1 of the pipeline never move.
# In the scoring rerun any failure keeps submission.csv untouched.
import glob as _cg
import json as _cj
import os as _co
import shutil as _cs
import subprocess as _csp
import sys as _csys
import time as _ct
import traceback as _ctb

import numpy as _cn
import pandas as _cpd
import pyarrow.parquet as _cpq

C2_RANK = 3
C2_MINCOS = 0.5
C2_PMAX, C2_CMAX, C2_KFWD = 40, 60, 30
C2_SKIP_AFTER_H = 7.9  # hours since the notebook started: skip the channel
C2_FWD_UNTIL_H = 8.3  # hours since the notebook started: ICE/GL budget ends
_C2_TOL, _C2_MASS = 0.015, 0.003
_C2_P, _C2_W = 1.007276, 18.010565
_C2_ADD = {
    "[M+H]+": _C2_P,
    "[M-H]-": -_C2_P,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": _C2_P - _C2_W,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}


def _c2(is_rerun):
    t0 = _ct.time()
    nb0 = float(globals().get("NB_T0", t0))
    if (t0 - nb0) / 3600 > C2_SKIP_AFTER_H:
        print(f"C2 skipped: {(t0 - nb0) / 3600:.2f} h elapsed", flush=True)
        return
    work = "/kaggle/working"
    open(_co.path.join(work, "siteloc_c2.py"), "w").write(_C2_SITELOC)  # noqa: F821 (prepended by the build)
    if work not in _csys.path:
        _csys.path.insert(0, work)
    import siteloc_c2 as sl
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    kc, sc = {}, {}

    def key(s):
        if s not in kc:
            m = Chem.MolFromSmiles(s) if s else None
            try:
                kc[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    def std_key(s):
        if s not in sc:
            m = Chem.MolFromSmiles(s)
            try:
                sc[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
            except Exception:
                sc[s] = None
        return sc[s]

    def modcos(q, r, shift):
        (m1, x), (m2, y) = q, r
        pairs = []
        for s in (0.0, shift) if abs(shift) > _C2_TOL else (0.0,):
            lo = _cn.searchsorted(m2, m1 - s - _C2_TOL)
            hi = _cn.searchsorted(m2, m1 - s + _C2_TOL, "right")
            for i in _cn.flatnonzero(hi > lo):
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

    train = sorted(_cg.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)[0]
    comp = _co.path.dirname(train)
    sub_path = _co.path.join(work, "submission.csv")
    sub = _cpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    test = _cpd.read_parquet(_co.path.join(comp, "test.parquet"))
    test = test[test.adduct.astype(str).isin(_C2_ADD)]

    Q = {}
    for mid, g in test.groupby(test.molecule_id.astype(str)):
        neu = (g.precursor_mz.astype(float) - g.adduct.astype(str).map(_C2_ADD)).to_numpy()
        spec = {}
        for ad, h in g.groupby(g.adduct.astype(str)):
            prec = float(_cn.median(h.precursor_mz.astype(float)))
            c = sl.consensus(list(zip(h.ms2_mzs, h.ms2_normalized_intensities, strict=True)), prec)
            if c is not None:
                spec[ad] = (prec, c)
        if spec:
            Q[mid] = dict(mass=float(_cn.median(neu)), spec=spec)
    delta = sl.transform_deltas()
    need = _cn.array(sorted(q["mass"] - d for q in Q.values() for d in delta.values()))
    print(f"C2 queries {len(Q)} of {sub.shape[0]} molecules", flush=True)

    pf = _cpq.ParquetFile(train)
    cols = ["ingest_lib", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities", "inchikey14",
            "normalized_smiles"]
    lib = {}
    for g in range(pf.num_row_groups):
        head = pf.read_row_group(g, columns=["ingest_lib", "precursor_mz", "adduct"]).to_pandas()
        keep = (~head.ingest_lib.astype(str).str.startswith("enveda")).to_numpy()
        neu = head.precursor_mz.to_numpy(dtype=_cn.float64) - head.adduct.astype(str).map(_C2_ADD).to_numpy(
            dtype=_cn.float64
        )
        ok = keep & _cn.isfinite(neu)
        k = _cn.clip(_cn.searchsorted(need, neu), 1, len(need) - 1)
        near = _cn.minimum(_cn.abs(need[k] - neu), _cn.abs(need[k - 1] - neu))
        hit = ok & (near <= 0.02)
        if not hit.any():
            continue
        for r in pf.read_row_group(g, columns=cols).to_pandas().loc[hit].itertuples(index=False):
            e = lib.setdefault(str(r.inchikey14), dict(smiles=r.normalized_smiles, rows={}, n=0))
            e["n"] += 1
            L = e["rows"].setdefault(str(r.adduct), [])
            if len(L) < 8:
                L.append((float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities))
    pm = {}
    for ik, e in lib.items():
        m = Chem.MolFromSmiles(e["smiles"])
        if m is not None:
            pm[ik] = Descriptors.ExactMolWt(m)
    pik = _cn.array(sorted(pm, key=pm.get))
    pms = _cn.array([pm[i] for i in pik])
    print(f"C2 library structures {len(pm)}, {_ct.time() - t0:.0f}s", flush=True)
    psc = {}

    def pspec(ik):
        if ik not in psc:
            out = {}
            for ad, rows in lib[ik]["rows"].items():
                prec = float(_cn.median([x[0] for x in rows]))
                c = sl.consensus([(x[1], x[2]) for x in rows], prec)
                if c is not None:
                    out[ad] = (prec, c)
            psc[ik] = out
        return psc[ik]

    chan = {}
    for mid, q in Q.items():
        par = {}
        for tf, d in delta.items():
            a, b = _cn.searchsorted(pms, q["mass"] - d - _C2_MASS), _cn.searchsorted(pms, q["mass"] - d + _C2_MASS, "right")
            for ik in pik[a:b]:
                par.setdefault(str(ik), set()).add(tf)
        ev = []
        for ik, tfs in par.items():
            best, bn = 0.0, 0
            ps = pspec(ik)
            for ad, (qprec, qs) in q["spec"].items():
                if ad in ps:
                    c, n = modcos(qs, ps[ad][1], qprec - ps[ad][0])
                    if c > best:
                        best, bn = c, n
            ev.append((best if bn >= 3 else 0.0, ik, sorted(tfs)))
        ev.sort(key=lambda x: (-x[0], -lib[x[1]]["n"]))
        cands = {}
        for c, ik, tfs in ev[:C2_PMAX]:
            if c <= 0:
                break
            pmol = Chem.MolFromSmiles(lib[ik]["smiles"])
            for grp in sl.derivatives(pmol, std_key, only=set(tfs)).values():
                for cik, e in grp.items():
                    cm = Chem.MolFromSmiles(e["smiles"])
                    if cm is None or abs(Descriptors.ExactMolWt(cm) - q["mass"]) > _C2_MASS:
                        continue
                    x = cands.setdefault(cik, dict(smiles=e["smiles"], cos=c, n_par=0, rows=lib[ik]["n"]))
                    x["n_par"] += 1
        L = sorted(cands.values(), key=lambda x: (-x["cos"], -x["n_par"], -x["rows"]))[:C2_CMAX]
        if L:
            chan[mid] = L
    print(f"C2 channel: molecules with candidates {len(chan)}, {_ct.time() - t0:.0f}s", flush=True)

    fwd, fwd_err = {}, None
    budget = min(1800.0, (C2_FWD_UNTIL_H * 3600 - (_ct.time() - nb0)) / 2)
    if budget > 120:
        try:
            import torch
            from pip._vendor.packaging.tags import sys_tags
            from pip._vendor.packaging.utils import parse_wheel_filename

            gl_pkg = _co.path.dirname(sorted([p for p in _cg.glob("/kaggle/input/**/gl_runner.py", recursive=True)
                                               if "glacier" in p.lower()], key=len)[0])
            ice_pkg = _co.path.dirname(sorted([p for p in _cg.glob("/kaggle/input/**/fuse.py", recursive=True)
                                                if "iceberg" in p.lower()], key=len)[0])
            site = _co.path.join(work, "c2_ice_site")
            srcs = sorted(_cg.glob(_co.path.join(ice_pkg, "wheels", "*.whl.ice"))
                          + _cg.glob(_co.path.join(ice_pkg, "wheels", "*.whl")))
            keep = [w for w in srcs if not _co.path.basename(w).lower().startswith("rdkit")]
            tags = set(sys_tags())
            rdw = sorted(_cg.glob(_co.path.join(ice_pkg, "wheels", "rdkit-2025.3.6-*.whl*"))
                         + _cg.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl*", recursive=True))
            keep += [w for w in rdw if tags.intersection(parse_wheel_filename(_co.path.basename(w).removesuffix(".ice"))[3])][:1]
            wdir = _co.path.join(site, ".wheels")
            _co.makedirs(wdir, exist_ok=True)
            whl = []
            for w in keep:
                dst = _co.path.join(wdir, _co.path.basename(w).removesuffix(".ice"))
                _cs.copyfile(w, dst)
                whl.append(dst)
            _csp.run([_csys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
                      "--disable-pip-version-check", "--upgrade", "--target", site] + whl,
                     stdout=_csp.PIPE, stderr=_csp.STDOUT, text=True)
            _cs.rmtree(wdir, ignore_errors=True)
            open(_co.path.join(site, ".ice_site_ok"), "w").write(chr(10).join(_co.path.basename(w) for w in srcs))
            for p in (gl_pkg, ice_pkg):
                if p not in _csys.path:
                    _csys.path.insert(0, p)
            import fuse as ice_fuse
            import gl_fuse

            cand = {mid: [x["smiles"] for x in L[:C2_KFWD]] for mid, L in chan.items() if len(L) >= 2}
            items = ice_fuse.build_ice_input(test, cand, covered_only=True)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            ice = ice_fuse.run_ice(ice_pkg, items, workdir=_co.path.join(work, "c2_ice_work"), device=dev,
                                   budget_s=budget, site=site)
            gl = gl_fuse.run_gl(gl_pkg, items, workdir=_co.path.join(work, "c2_gl_work"), device=dev,
                                budget_s=budget, site=site, wheels=_co.path.join(ice_pkg, "wheels"))
            fwd = {mid: (ice.get(mid) or {}, gl.get(mid) or {}) for mid in cand}
        except Exception as exc:  # noqa: BLE001  ICE/GL failure: the channel keeps its parent-cosine order
            _ctb.print_exc()
            fwd_err = repr(exc)
        for d in ("c2_ice_work", "c2_gl_work", "c2_ice_site"):
            _cs.rmtree(_co.path.join(work, d), ignore_errors=True)

    def zs(v):
        sd = v.std()
        return (v - v.mean()) / sd if sd > 1e-12 else _cn.zeros_like(v)

    def first(mid):
        L = chan[mid]
        ps = _cn.array([x["cos"] for x in L]) + 1e-3 * _cn.log1p([x["n_par"] for x in L])
        f = fwd.get(mid)
        k = min(C2_KFWD, len(L))
        if f and k >= 2:
            parts = []
            for d in f:
                v = _cn.array([float(d[x["smiles"]]) if d.get(x["smiles"]) is not None else _cn.nan for x in L[:k]])
                okv = _cn.isfinite(v)
                if okv.sum() >= 2:
                    o = _cn.full(k, -3.0)
                    o[okv] = zs(v[okv])
                    parts.append(o)
            if parts:
                s = zs(ps[:k]) + _cn.mean(parts, axis=0)
                return L[int(_cn.argmax(s))]
        return L[0]

    lists = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles, strict=True)}
    inserted = moved = 0
    for mid in chan:
        if mid not in lists:
            continue
        top = first(mid)
        if top["cos"] < C2_MINCOS:
            continue
        k0 = key(top["smiles"])
        L = lists[mid]
        ks = [key(s) for s in L]
        if not k0 or k0 in ks[: C2_RANK - 1]:
            continue
        if k0 in ks:
            del L[ks.index(k0)]
            moved += 1
        L.insert(min(C2_RANK - 1, len(L)), top["smiles"])
        lists[mid] = L[:25]
        inserted += 1
    aud = dict(queries=len(Q), library_structures=len(pm), channel_molecules=len(chan), fwd_molecules=len(fwd),
               fwd_error=fwd_err, inserted=inserted, moved_from_lower_rank=moved, rank=C2_RANK, min_cos=C2_MINCOS,
               seconds=round(_ct.time() - t0, 1), hours_since_start=round((_ct.time() - nb0) / 3600, 2))
    print("C2", _cj.dumps(aud), flush=True)
    sub.to_csv(_co.path.join(work, "submission_before_c2.csv"), index=False)
    res = sub.assign(smiles=[";".join(lists[str(m)]) for m in sub.molecule_id])
    assert len(res) == len(sub)
    res.to_csv(sub_path + ".c2_tmp", index=False)
    _co.replace(sub_path + ".c2_tmp", sub_path)
    _cj.dump(aud, open(_co.path.join(work, "c2_audit.json"), "w"), indent=1)


_c2_rerun = bool(_co.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
try:
    _c2(_c2_rerun)
except Exception:
    _ctb.print_exc()
    if not _c2_rerun:
        raise
