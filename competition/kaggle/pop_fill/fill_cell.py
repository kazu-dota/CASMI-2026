# ===== ours (Dec 2026): free-slot fill of the weak lists with an independent candidate source (Issue #81) =====
# f531's weak group (library_max < 0.825, the external library left rank 1 alone, positive spectra only) holds its answer at rank 1 or
# outside the list; ranks 2-25 there hold about 0.001 (public board probes). Those slots are given to the popularity probe of #76:
# the documented natural products (LOTUS + NPAtlas table) within 10 ppm of the neutral mass, ordered by PubChem substance count
# (public LB of the probe alone: 0.165). Rank 1 is never changed. Candidates are compared by the standard InChIKey14, so
# nothing is repeated. Any error / late session / missing input: submission.csv is left as it was.
# In a commit run the pipeline is skipped (the visible test is a dummy): the cell is a dry run that treats every molecule as weak
# and writes pop_fill_dryrun.csv only.
import glob as _fg
import json as _fj
import os as _fo
import time as _ft
import traceback as _ftb

import pandas as _fpd

_FILL_SRC = {'probe': #POP_PROBE_SRC#, 'fill': #POP_FILL_SRC#}
FILL_WEAK_KEEP = #WEAK_KEEP#       # ranks kept at the head of a weak list (1 = only the leader)
FILL_WEAK_K = #WEAK_K#             # probe candidates put after them
FILL_OTHER_KEEP = #OTHER_KEEP#     # None = the other lists stay as they are; an int = ranks kept at their head
FILL_OTHER_K = #OTHER_K#
FILL_START_MAX_H = 8.3             # session hours: later -> unchanged


class _FillAbort(Exception):
    pass


def _fill_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _ft.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    audit = dict(rerun=rerun, session_h=round(el, 3), weak_keep=FILL_WEAK_KEEP, weak_k=FILL_WEAK_K,
                 other_keep=FILL_OTHER_KEEP, other_k=FILL_OTHER_K)
    sub_path = _fo.path.join(work, 'submission.csv')
    sub = _fpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    reason, new_rows = None, {}
    try:
        if rerun and el > FILL_START_MAX_H:
            raise _FillAbort(f'session {el:.2f} h > {FILL_START_MAX_H} h')
        from rdkit import Chem as _C
        cache = {}

        def key(smiles):
            """standard InChIKey14 (0.4 ms; the tautomer-normalised key costs 38 ms and 20 min over 400 lists).
            A probe candidate that is only a tautomer of a listed one takes one extra slot, nothing more:
            the metric counts the first occurrence of a normalised key."""
            if smiles not in cache:
                mol = _C.MolFromSmiles(smiles) if smiles else None
                k = None
                if mol is not None:
                    try:
                        k = _C.MolToInchiKey(mol).split('-')[0] or None
                    except Exception:
                        k = None
                cache[smiles] = k
            return cache[smiles]

        probe_ns, fill_ns = {}, {}
        exec(compile(_FILL_SRC['probe'], 'pop_probe_inline', 'exec'), probe_ns)
        exec(compile(_FILL_SRC['fill'], 'pop_fill_inline', 'exec'), fill_ns)

        ids = [str(m) for m in sub.molecule_id]
        evidence = _fo.path.join(work, 'frozen_candidate_evidence.parquet')
        if _fo.path.isfile(evidence):
            weak = {str(m) for m in g['_weak_group'](work)}
            audit['weak_source'] = '_weak_group'
        elif not rerun:
            weak = set(ids)  # commit run: the pipeline was skipped; exercise the code on the dummy lists
            audit['weak_source'] = 'dry run: every molecule'
        else:
            raise _FillAbort('pipeline evidence missing in the scoring rerun')
        audit['n_weak'] = len(weak & set(ids))

        comp = str(g['COMP'])
        test = _fpd.read_parquet(_fo.path.join(comp, 'test.parquet'), columns=['molecule_id', 'adduct', 'precursor_mz'])
        test['molecule_id'] = test.molecule_id.astype(str)
        hits = [p for p in _fg.glob('/kaggle/input/**/natural_products.parquet', recursive=True)
                if 'knowledge-table' in p.replace('\\', '/')] or _fg.glob('/kaggle/input/**/natural_products.parquet', recursive=True)
        if not hits:
            raise _FillAbort('natural_products.parquet not found')
        table = probe_ns['prepare_table'](_fpd.read_parquet(sorted(hits, key=len)[0], columns=probe_ns['TABLE_COLUMNS']))
        masses = probe_ns['neutral_masses'](test)
        probe = probe_ns['rank'](masses, table)
        audit.update(table_rows=int(len(table)), probe_lists=int(sum(bool(v) for v in probe.values())), molecules_with_mass=int(len(masses)))

        final = {str(m): [t for t in x.split(';') if t] for m, x in zip(sub.molecule_id, sub.smiles)}
        new_rows = fill_ns['apply'](final, probe, weak, key, FILL_WEAK_KEEP, FILL_WEAK_K, FILL_OTHER_KEEP, FILL_OTHER_K)
        for mid, new in new_rows.items():
            old = final[mid]
            assert 1 <= len(new) <= 25 and len(set(new)) == len(new), mid
            assert new[0] == old[0], mid                      # rank 1 is never changed
        audit.update(lists_changed=len(new_rows), weak_changed=sum(m in weak for m in new_rows),
                     candidates_inserted=sum(len(set(n) - set(final[m])) for m, n in new_rows.items()))
        if not new_rows:
            raise _FillAbort('no list changed')
    except _FillAbort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _ftb.format_exc()[-1500:]
    if reason is not None:
        new_rows = {}
    res = sub.assign(smiles=[';'.join(new_rows[str(m)]) if str(m) in new_rows else x for m, x in zip(sub.molecule_id, sub.smiles)])
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    audit.update(reason=reason, written=len(new_rows), seconds=round(_ft.time() - t0, 1))
    _fj.dump(audit, open(_fo.path.join(work, 'pop_fill_audit.json'), 'w'), indent=1, default=str)
    print('[pop_fill]', _fj.dumps(audit, default=str), flush=True)
    if not rerun:
        res.to_csv(_fo.path.join(work, 'pop_fill_dryrun.csv'), index=False)
        return
    if new_rows:
        sub.to_csv(_fo.path.join(work, 'submission_pre_popfill.csv'), index=False)
        res.to_csv(sub_path + '.fill_tmp', index=False)
        _fo.replace(sub_path + '.fill_tmp', sub_path)


try:
    _fill_run()
except Exception:
    _ftb.print_exc()
    if not IS_RERUN:
        raise
    print('[pop_fill] unexpected error: submission.csv left as it was', flush=True)
