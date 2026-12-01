# ===== pipeline-CV prelude (Issue #29) =====
# Runs the public pipeline on a labelled evaluation set instead of the hidden test.
#  - test.parquet  <- every `enveda-np-examples` spectrum of train.parquet (val_np: 250 natural products, timsTOF)
#  - train.parquet <- train without any spectrum whose metric key (tautomer-canonical InChIKey14) is a val_np answer
#  - external spectral libraries: rows of those molecules get an impossible precursor mass (lib-absent)
# Every path '/kaggle/input' in the notebook (and in the embedded pipeline) was rewritten to CV_INPUT by
# make_notebook.py; this cell builds that mirror: real directories, file symlinks (pathlib's ** does not
# descend into symlinked directories on Python <= 3.12), patched copies of dataset .py files that name
# /kaggle/input, and the replaced competition files.
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CV_N_MOLECULES = __CV_N_MOLECULES__  # None = all 250 val_np molecules
CV_SRC, CV_INPUT, CV_OUT = '/kaggle/input', '__CV_INPUT__', '/kaggle/working/cv_out'
CV_QUERY_LIB = 'enveda-np-examples'
os.makedirs(CV_OUT, exist_ok=True)
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'  # behave like the scoring rerun everywhere (also in subprocesses)
_t0 = time.time()
CV_LOG = {'n_molecules_requested': CV_N_MOLECULES}


def _plain(col):
    return col.cast(pa.string()) if pa.types.is_dictionary(col.type) else col


def _cv_log(key, value):
    CV_LOG[key] = value
    print(f'[cv] {key}: {value}', flush=True)
    json.dump(CV_LOG, open(os.path.join(CV_OUT, 'prelude_log.json'), 'w'), indent=1, default=str)


# --- RDKit (the pipeline installs the same pinned wheel later; doing it now is idempotent) ---
try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    _whl = [w for w in glob.glob(CV_SRC + '/**/rdkit-2026.3.3-*.whl', recursive=True) if _tag in w]
    assert _whl, 'RDKit wheel missing'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()


def cv_metric_key(smiles):
    """Same definition as competition/chem.py inchikey14 (tautomer-canonical, first InChIKey block)."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(_TAUT.Canonicalize(mol))
    except Exception:
        return None
    return key.split('-')[0] if key else None


def _std_key(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol).split('-')[0] or None
    except Exception:
        return None


# --- locate the competition directory ---
_comp = [os.path.dirname(p) for p in glob.glob(CV_SRC + '/**/sample_submission.csv', recursive=True)
         if os.path.isfile(os.path.join(os.path.dirname(p), 'train.parquet'))]
assert _comp, 'competition data not attached'
CV_COMP_SRC = sorted(_comp, key=len)[0]
_cv_log('competition_dir', CV_COMP_SRC)
_train_src = os.path.join(CV_COMP_SRC, 'train.parquet')

# --- evaluation molecules and the keys to exclude ---
_meta = pq.read_table(_train_src, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
_q = _meta[_meta.ingest_lib == CV_QUERY_LIB]
_answers = _q.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']].copy()
_answers['mkey'] = [cv_metric_key(s) for s in _answers.normalized_smiles]
assert _answers.mkey.notna().all(), 'unparsable answer'
if CV_N_MOLECULES:
    _answers['h'] = [hashlib.md5(k.encode()).hexdigest() for k in _answers.inchikey14]
    _answers = _answers.sort_values('h').head(int(CV_N_MOLECULES)).drop(columns='h')
_val_mkeys = set(_answers.mkey)
# every train structure with an answer's formula (tautomers share it) -> metric key -> exclude on a match
_same = _meta[_meta.molecular_formula.isin(set(_answers.molecular_formula))].drop_duplicates('inchikey14')
_excl = {ik for ik, s in zip(_same.inchikey14, _same.normalized_smiles) if cv_metric_key(s) in _val_mkeys}
_excl |= set(_answers.inchikey14)
CV_EXCLUDE_IK14 = _excl
_cv_log('n_molecules', len(_answers))
_cv_log('n_exclude_inchikey14', len(_excl))
_cv_log('n_train_rows_excluded', int(_meta.inchikey14.isin(_excl).sum()))
del _meta, _same

# --- mirror /kaggle/input ---
_patched, _n_links = [], 0
_comp_rel = os.path.relpath(CV_COMP_SRC, CV_SRC)
for _root, _dirs, _files in os.walk(CV_SRC, followlinks=True):
    _rel = os.path.relpath(_root, CV_SRC)
    _out = os.path.normpath(os.path.join(CV_INPUT, _rel))
    os.makedirs(_out, exist_ok=True)
    if _rel == _comp_rel:
        continue  # written below
    for _f in _files:
        _s, _d = os.path.join(_root, _f), os.path.join(_out, _f)
        if os.path.lexists(_d):
            continue
        if _f.endswith('.py') and os.path.getsize(_s) < (4 << 20):
            _txt = open(_s, 'rb').read()
            if b'/kaggle/input' in _txt:
                open(_d, 'wb').write(_txt.replace(b'/kaggle/input', CV_INPUT.encode()))
                _patched.append(os.path.join(_rel, _f))
                continue
        os.symlink(_s, _d)
        _n_links += 1
_cv_log('mirror_links', _n_links)
_cv_log('mirror_patched_py', _patched)

# --- competition files ---
CV_COMP = os.path.normpath(os.path.join(CV_INPUT, _comp_rel))
for _f in os.listdir(CV_COMP_SRC):
    if _f not in ('train.parquet', 'test.parquet', 'sample_submission.csv'):
        os.symlink(os.path.join(CV_COMP_SRC, _f), os.path.join(CV_COMP, _f))

_pf = pq.ParquetFile(_train_src)
_excl_arr = pa.array(sorted(_excl))
_test_schema = pq.read_schema(os.path.join(CV_COMP_SRC, 'test.parquet'))
_test_cols = [c for c in _test_schema.names if c not in ('molecule_id', 'spectrum_id')]
_answer_ik = pa.array(sorted(set(_answers.inchikey14)))
_queries, _kept = [], 0
with pq.ParquetWriter(os.path.join(CV_COMP, 'train.parquet'), _pf.schema_arrow, compression='zstd') as _w:
    for _b in _pf.iter_batches(batch_size=100_000):
        _t = pa.Table.from_batches([_b])
        _ik = _plain(_t['inchikey14'])
        _is_q = pc.and_(pc.equal(_plain(_t['ingest_lib']), CV_QUERY_LIB), pc.is_in(_ik, value_set=_answer_ik))
        if pc.any(_is_q).as_py():
            _queries.append(_t.filter(_is_q).select(['inchikey14'] + _test_cols))
        _keep = pc.invert(pc.is_in(_ik, value_set=_excl_arr))
        _t = _t.filter(_keep)
        _kept += _t.num_rows
        _w.write_table(_t)
_cv_log('train_rows_kept', _kept)

_qt = pa.concat_tables(_queries).to_pandas()
_qt['molecule_id'] = ['m_' + hashlib.md5(k.encode()).hexdigest()[:6] for k in _qt.inchikey14]
assert _qt.groupby('molecule_id').inchikey14.nunique().max() == 1, 'molecule id collision'
_qt['spectrum_id'] = ['s_' + hashlib.md5(f'{k}/{i}'.encode()).hexdigest()[:8] for i, k in enumerate(_qt.inchikey14)]
_test = pa.Table.from_pandas(_qt[_test_schema.names], preserve_index=False).cast(_test_schema)
pq.write_table(_test, os.path.join(CV_COMP, 'test.parquet'))
_ss = pd.read_csv(os.path.join(CV_COMP_SRC, 'sample_submission.csv'), dtype=str, keep_default_na=False)
_mids = sorted(_qt.molecule_id.unique())
pd.DataFrame({'molecule_id': _mids, 'smiles': [_ss.smiles.iloc[0]] * len(_mids)}).to_csv(
    os.path.join(CV_COMP, 'sample_submission.csv'), index=False)
_truth = _qt.drop_duplicates('molecule_id')[['molecule_id', 'inchikey14']].merge(_answers, on='inchikey14')
_truth[['molecule_id', 'inchikey14', 'mkey', 'normalized_smiles']].to_csv(os.path.join(CV_OUT, 'truth.csv'), index=False)
_cv_log('test_spectra', len(_qt))
_cv_log('test_molecules', len(_mids))


# --- external spectral libraries: lib-absent ---
_KEY_COLS = ('inchikey14', 'inchikey', 'InChIKey', 'ik14')
_PEAK_COLS = ('ms2_mzs', 'mzs', 'peaks', 'ms2_normalized_intensities', 'intensities')
_MASS_COLS = {'precursor_mz': -1.0e4, 'exact_mass': -1.0, 'neutral_mono_mass': -1.0, 'nm': -1.0}


def _mask_rows(table, rows, cols):
    for c in cols:
        if c in table.column_names:
            arr = table[c]
            fill = pa.scalar(_MASS_COLS[c], type=arr.type)
            table = table.set_column(table.column_names.index(c), c, pc.if_else(pa.array(rows), fill, arr))
    return table


_masked = []
for _p in glob.glob(CV_SRC + '/**/*.parquet', recursive=True):
    if os.path.dirname(_p) == CV_COMP_SRC or os.path.dirname(os.path.realpath(_p)) == os.path.realpath(CV_COMP_SRC):
        continue  # the competition files were written above
    try:
        _names = pq.read_schema(_p).names
    except Exception:
        continue
    _mass = [c for c in _MASS_COLS if c in _names]
    _spectral = 'precursor_mz' in _names or any(c in _names for c in _PEAK_COLS) or os.path.basename(_p) in ('ext_meta.parquet', 'ext2_meta.parquet')
    if not _mass or not _spectral or os.path.getsize(_p) > (1 << 30):
        continue
    _key = next((c for c in _KEY_COLS if c in _names), None)
    _smi = next((c for c in ('normalized_smiles', 'smiles', 'SMILES') if c in _names), None)
    if _key is None and _smi is None:
        _masked.append((os.path.relpath(_p, CV_SRC), 'no key column: left as is'))
        continue
    _t = pq.read_table(_p)
    if _key is not None:
        _k = pd.Series(_t[_key].to_pandas()).astype(str).str[:14]
    else:
        _u = pd.Series(_t[_smi].to_pandas()).astype(str)
        _map = {s: _std_key(s) for s in _u.unique()}
        _k = _u.map(_map)
    _rows = _k.isin(_excl).to_numpy()
    _dst = os.path.join(CV_INPUT, os.path.relpath(_p, CV_SRC))
    _masked.append((os.path.relpath(_p, CV_SRC), f'{int(_rows.sum())} of {len(_rows)} rows masked via {_key or _smi}'))
    if not _rows.any():
        continue
    os.remove(_dst)
    pq.write_table(_mask_rows(_t, _rows, _mass), _dst)
    _side = os.path.join(os.path.dirname(_p), 'ext_mass.parquet')  # aligned side table of ext_meta.parquet
    if os.path.basename(_p) == 'ext_meta.parquet' and os.path.isfile(_side):
        _st = pq.read_table(_side)
        if _st.num_rows == len(_rows):
            _sd = os.path.join(CV_INPUT, os.path.relpath(_side, CV_SRC))
            os.remove(_sd)
            pq.write_table(_mask_rows(_st, _rows, [c for c in _MASS_COLS if c in _st.column_names]), _sd)
            _masked.append((os.path.relpath(_side, CV_SRC), f'{int(_rows.sum())} rows masked (aligned)'))
_cv_log('external_masking', _masked)
_big = sorted(((os.path.getsize(p), os.path.relpath(p, CV_SRC)) for p in glob.glob(CV_SRC + '/**/*', recursive=True)
               if os.path.isfile(p) and os.path.getsize(p) > (200 << 20)), reverse=True)
_cv_log('large_input_files', [f'{s / 1e9:.2f} GB {p}' for s, p in _big])
_cv_log('prelude_seconds', round(time.time() - _t0))
