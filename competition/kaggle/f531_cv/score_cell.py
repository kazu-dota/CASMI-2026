# ===== f531-CV scoring (Issue #78) =====
# MRR@25 (tautomer-canonical InChIKey14, first occurrence of a key only) of the final list and of every intermediate
# answer file in /kaggle/working, f531's own weak group, and copies of the pipeline's internal candidate lists
# (the lists behind ranks 26+) so that the diagnosis runs offline on CPU.
import glob
import json
import os
import shutil
import time

import pandas as pd

_truth = pd.read_csv(os.path.join(CV_OUT, 'truth.csv'), dtype=str)  # noqa: F821
_ans = dict(zip(_truth.molecule_id, _truth.mkey))
_key_cache = {}


def _k(s):
    if s not in _key_cache:
        _key_cache[s] = cv_metric_key(s)  # noqa: F821
    return _key_cache[s]


def _ranks(path):
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(sub.columns[:2]) != ['molecule_id', 'smiles']:
        return None
    lists = dict(zip(sub.molecule_id, sub.smiles))
    out = {}
    for mid, target in _ans.items():
        seen, rank, hit = set(), 0, None
        for smi in [t for t in lists.get(mid, '').split(';') if t][:25]:
            key = _k(smi)
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            rank += 1
            if key == target:
                hit = rank
                break
        out[mid] = hit
    return out


def _summary(r):
    rr = [1.0 / v if v else 0.0 for v in r.values()]
    n = len(rr)
    return {'mrr@25': sum(rr) / n, 'top1': sum(v == 1 for v in r.values()) / n,
            'top25': sum(bool(v) for v in r.values()) / n, 'n': n}


_res, _per = {}, {}
for _p in sorted(glob.glob('/kaggle/working/*.csv') + glob.glob('/kaggle/working/variants/*.csv')):
    try:
        _r = _ranks(_p)
    except Exception as _e:  # not an answer file
        print('[cv] skip', _p, repr(_e)[:120])
        continue
    if _r is None:
        continue
    _name = os.path.relpath(_p, '/kaggle/working')
    _res[_name], _per[_name] = _summary(_r), _r
    print(f"[cv] {_name:50s} mrr@25 {_res[_name]['mrr@25']:.4f} top1 {_res[_name]['top1']:.3f} "
          f"top25 {_res[_name]['top25']:.3f}", flush=True)

_diag = {}
try:
    _weak = sorted(_weak_group())  # noqa: F821  (f531's own low-confidence group)
    _diag['weak_group_size'] = len(_weak)
    json.dump(_weak, open(os.path.join(CV_OUT, 'weak_group.json'), 'w'))  # noqa: F821
except Exception as _e:
    _diag['weak_group_error'] = repr(_e)
_ev = '/kaggle/working/frozen_candidate_evidence.parquet'
if os.path.isfile(_ev):
    _lm = pd.read_parquet(_ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max()
    _lm = _lm.reindex(list(_ans)).fillna(0.0)
    _diag['library_max_quantiles'] = {str(q): float(_lm.quantile(q)) for q in (0.5, 0.75, 0.9, 0.95, 1.0)}
    _diag['share_library_max_ge_0.825'] = float((_lm >= 0.825).mean())

json.dump({'files': _res, 'diagnostics': _diag, 'prelude': CV_LOG,  # noqa: F821
           'notebook_hours': (time.time() - CV_T0) / 3600},  # noqa: F821
          open(os.path.join(CV_OUT, 'metrics.json'), 'w'), indent=1, default=str)  # noqa: F821
pd.DataFrame(_per).rename_axis('molecule_id').to_csv(os.path.join(CV_OUT, 'ranks.csv'))  # noqa: F821

_copy = set(glob.glob('/kaggle/working/*.csv') + glob.glob('/kaggle/working/*.json') + glob.glob('/kaggle/working/*.parquet')
            + glob.glob('/kaggle/working/variants/*.csv'))
for _name in ('e004_candidate_inputs.json', 'vt_lists.json', 'frozen_candidate_evidence.parquet',
              'neural_candidate_features.parquet', 'effective_query_spectra.parquet'):
    _copy |= set(glob.glob(f'/kaggle/working/**/{_name}', recursive=True))
_copied = []
for _p in sorted(_copy):
    if os.path.isfile(_p) and os.path.getsize(_p) < (900 << 20) and not _p.startswith(CV_OUT):  # noqa: F821
        _dst = os.path.join(CV_OUT, os.path.relpath(_p, '/kaggle/working').replace('/', '__'))  # noqa: F821
        shutil.copy2(_p, _dst)
        _copied.append(os.path.basename(_dst))
shutil.copy2(os.path.join(CV_COMP, 'test.parquet'), os.path.join(CV_OUT, 'cv_test.parquet'))  # noqa: F821
print('[cv] copied', len(_copied), 'files:', _copied, flush=True)
print('[cv] done', json.dumps(_diag), flush=True)
