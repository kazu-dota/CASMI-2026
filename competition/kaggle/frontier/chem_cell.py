# ===== ours (Dec 2026): chemistry rerank of same-formula candidates (Issues #71 / #72 / #73) =====
# Final lists (after the swap cell) -> inside each same-formula group of the top 25, reorder members by one chemistry score:
#   k2  adduct -> groups : P(observed adducts | functional groups of the candidate), fitted on enveda-180 only
#   k3  loss/ion rules   : observed neutral losses / diagnostic ions require substructures (glycosides, OMe radical loss, ...)
#   k4  water ladder     : observed consecutive H2O losses must not exceed the candidate's dehydratable groups (aliphatic OH, COOH)
# Rule: a member that scores >= TAU above its predecessor moves up past it (insertion); others keep their order. Rank 1 is replaced only if the
# challenger beats the leader by TAU_R1, at most CAP_R1 lists. Any error / late session: submission.csv is left as it was.
# In a commit run (visible test is a dummy) it is a dry run: it raises on code errors and writes chem_dryrun.csv only.
import json as _cj
import math as _cm
import os as _co
import time as _ct
import traceback as _ctb

import numpy as _cnp
import pandas as _cpd
import pyarrow.parquet as _cpq
from rdkit import Chem as _cChem
from rdkit.Chem import rdMolDescriptors as _crd

# ==== chem_rules (inlined by build.py) ====
#CHEM_RULES#
# ==== end chem_rules ====

CHEM_METHOD = '#METHOD#'          # 'k2' | 'k3' | 'k4'  (k1 was rejected in #71)
CHEM_TAU = #TAU#                  # bucket width of the score (same-formula reorder)
CHEM_TAU_R1 = #TAU_R1#            # margin needed to replace rank 1
CHEM_CAP_R1 = #CAP_R1#            # lists whose rank 1 may change
CHEM_START_MAX_H = 8.3            # session hours: later -> unchanged
CHEM_K2_MODEL = #K2_MODEL#        # fitted on enveda-180 (probe output); used by k2 only
CHEM_NP_LIBS = ['riken', 'gnps', 'massbank', 'mona', 'msdial', 'spectraverse', 'pluskal_ms2']


class _ChemAbort(Exception):
    pass


def _chem_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _ct.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    audit = dict(method=CHEM_METHOD, rerun=rerun, session_h=round(el, 3))
    sub_path = _co.path.join(work, 'submission.csv')
    sub = _cpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    reason, picks_r1, new_rows = None, 0, {}
    try:
        if rerun and el > CHEM_START_MAX_H:
            raise _ChemAbort(f'session {el:.2f} h > {CHEM_START_MAX_H} h')
        comp = str(g['COMP'])
        tst = _cpq.read_table(
            _co.path.join(comp, 'test.parquet'),
            columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
        ).to_pandas()
        spectra = {}
        for r in tst.itertuples(index=False):
            spectra.setdefault(str(r.molecule_id), []).append(
                dict(adduct=r.adduct, precursor_mz=r.precursor_mz, mzs=r.ms2_mzs, ints=r.ms2_normalized_intensities))
        table = model = None
        if CHEM_METHOD == 'k1':
            lib = _cpq.read_table(_co.path.join(comp, 'train.parquet'),
                                  columns=['ingest_lib', 'normalized_smiles']).to_pandas()
            lib = lib[lib.ingest_lib.isin(CHEM_NP_LIBS)].normalized_smiles.drop_duplicates()
            table = EnvTable()
            for smi in lib:
                m = _cChem.MolFromSmiles(smi)
                if m is not None:
                    table.add(m)
            audit['k1_db'] = table.total
            del lib
        if CHEM_METHOD == 'k2':
            model = AdductModel(CHEM_K2_MODEL['coefs'], CHEM_K2_MODEL['mean'], CHEM_K2_MODEL['std'])
        cache = {}

        def score(smi, mid):
            key = (smi, mid if CHEM_METHOD != 'k1' else '')
            if key in cache:
                return cache[key]
            m = _cChem.MolFromSmiles(smi)
            if m is None:
                cache[key] = None
                return None
            if CHEM_METHOD == 'k1':
                v = table.score(m)
            elif CHEM_METHOD == 'k2':
                obs = {s['adduct'] for s in spectra.get(mid, []) if s['adduct'] in ADDUCT_SHIFT}
                v = model.score(obs, functional_features(m)) if obs else None
            elif CHEM_METHOD == 'k4':
                wk = water_ladder(spectra.get(mid, []))
                v = water_score(m, wk) if wk > 0 else None
            else:
                seen = observed_rules(spectra.get(mid, []))
                v = rule_score(m, seen)[0] if seen else None
            cache[key] = v
            return v

        formula_cache = {}

        def formula(smi):
            if smi not in formula_cache:
                m = _cChem.MolFromSmiles(smi)
                formula_cache[smi] = _crd.CalcMolFormula(m) if m is not None else None
            return formula_cache[smi]

        changes = []
        for mid, x in zip(sub.molecule_id, sub.smiles):
            if _ct.time() - t0 > 1500:
                raise _ChemAbort('time guard (25 min)')
            L = [t for t in x.split(';') if t]
            if len(L) < 2:
                continue
            groups = {}
            for i, s in enumerate(L):
                f = formula(s)
                if f:
                    groups.setdefault(f, []).append(i)
            newL = list(L)
            lead_margin = None
            for f, idx in groups.items():
                if len(idx) < 2:
                    continue
                sc = {i: score(L[i], str(mid)) for i in idx}
                if any(v is None for v in sc.values()):
                    continue
                order = []
                for i in idx:                      # insertion: move up past predecessors that are >= TAU worse
                    p = len(order)
                    while p > 0 and sc[i] - sc[order[p - 1]] >= CHEM_TAU:
                        p -= 1
                    order.insert(p, i)
                if 0 in idx and order[0] != 0:
                    margin = sc[order[0]] - sc[0]
                    if margin < CHEM_TAU_R1:
                        order = [0] + [i for i in order if i != 0]
                    else:
                        lead_margin = margin
                for pos, i in zip(idx, order):
                    newL[pos] = L[i]
            if newL != L:
                changes.append((mid, newL, lead_margin if newL[0] != L[0] else None))
        # at most CAP_R1 lists may change rank 1 (largest margin first); the others keep their old leader
        r1 = sorted([c for c in changes if c[2] is not None], key=lambda c: -c[2])
        allowed = {c[0] for c in r1[:CHEM_CAP_R1]}
        for mid, newL, lm in changes:
            if lm is not None and mid not in allowed:
                old = dict(zip(sub.molecule_id, sub.smiles))[mid].split(';')
                lead = old[0]
                newL = [lead] + [s for s in newL if s != lead]
            new_rows[mid] = ';'.join(newL)
        picks_r1 = sum(1 for c in r1[:CHEM_CAP_R1])
        audit.update(lists_changed=len(new_rows), rank1_changed=picks_r1, rank1_eligible=len(r1))
        if not new_rows:
            raise _ChemAbort('no list changed')
    except _ChemAbort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _ctb.format_exc()[-1500:]
    if reason is not None:
        new_rows = {}
    out = [new_rows.get(m, x) for m, x in zip(sub.molecule_id, sub.smiles)]
    res = sub.assign(smiles=out)
    for a, b in zip(sub.smiles, res.smiles):
        la, lb = a.split(';'), b.split(';')
        assert sorted(la) == sorted(lb) and len(set(lb)) == len(lb), (a[:60], b[:60])
    audit.update(reason=reason, written=len(new_rows), seconds=round(_ct.time() - t0, 1))
    _cj.dump(audit, open(_co.path.join(work, f'chem_{CHEM_METHOD}_audit.json'), 'w'), indent=1, default=str)
    print(f'[chem {CHEM_METHOD}]', _cj.dumps(audit, default=str), flush=True)
    if not rerun:
        res.to_csv(_co.path.join(work, 'chem_dryrun.csv'), index=False)
        return
    if new_rows:
        sub.to_csv(_co.path.join(work, 'submission_pre_chem.csv'), index=False)
        res.to_csv(sub_path + '.chem_tmp', index=False)
        _co.replace(sub_path + '.chem_tmp', sub_path)


try:
    _chem_run()
except Exception:
    _ctb.print_exc()
    if not IS_RERUN:
        raise
    print('[chem] unexpected error: submission.csv left as it was', flush=True)
