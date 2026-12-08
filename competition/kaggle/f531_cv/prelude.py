# ===== f531-CV prelude (Issue #78; the mirror and masking come from #29's pipeline-CV) =====
# Runs the public 0.531 notebook on a labelled evaluation set instead of the hidden test.
#  - test.parquet  <- external natural-product spectra (`casmi26-extlib-gnps-full`): [M+H]+ / [M-H]-, structure in the
#                     natural-product knowledge table, NOT in train (also not under the metric's tautomer identity)
#  - train.parquet <- unchanged (no answer is in train)
#  - external spectral libraries: rows of those molecules get an impossible precursor mass (reference absent)
# The structures stay in the candidate pool / PubChem tier / VT: that is the situation of a documented test compound.
# Spectra format: the library keeps the top 128 peaks as sqrt(intensity / max); intensities are squared back. The
# library has no collision energy: every spectrum gets 40 eV (the commonest timsTOF value of enveda-np-examples) and
# instrument_type 'timsTOF' so that the notebook takes the same code paths as on the hidden test.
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

CV_T0 = time.time()
CV_N_MOLECULES = __CV_N_MOLECULES__  # None = every eligible molecule
CV_PINS = set(__CV_PINS__)           # SHA-256 values pinned anywhere in the notebook: never patch such a file
CV_SRC, CV_INPUT, CV_OUT = '/kaggle/input', '__CV_INPUT__', '/kaggle/working/cv_out'
CV_ADDUCTS = ('[M+H]+', '[M-H]-')
CV_CE = 40.0
CV_PPM = 5.0  # precursor vs the answer's theoretical m/z
os.makedirs(CV_OUT, exist_ok=True)
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'  # behave like the scoring rerun everywhere (also in subprocesses)
CV_LOG = {'n_molecules_requested': CV_N_MOLECULES}


def _plain(col):
    return col.cast(pa.string()) if pa.types.is_dictionary(col.type) else col


def _cv_log(key, value):
    CV_LOG[key] = value
    print(f'[cv] {key}: {value}', flush=True)
    json.dump(CV_LOG, open(os.path.join(CV_OUT, 'prelude_log.json'), 'w'), indent=1, default=str)


try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    _whl = [w for w in glob.glob(CV_SRC + '/**/rdkit-2026.3.3-*.whl', recursive=True) if _tag in w]
    assert _whl, 'RDKit wheel missing'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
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


def _formula(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def _one(pattern, must=None):
    hits = [p for p in glob.glob(CV_SRC + '/**/' + pattern, recursive=True) if must is None or must in p]
    assert hits, f'{pattern} not found under {CV_SRC}'
    return sorted(hits, key=len)[0]


# --- locate the inputs ---
_comp = [os.path.dirname(p) for p in glob.glob(CV_SRC + '/**/sample_submission.csv', recursive=True)
         if os.path.isfile(os.path.join(os.path.dirname(p), 'train.parquet'))]
assert _comp, 'competition data not attached'
CV_COMP_SRC = sorted(_comp, key=len)[0]
_train_src = os.path.join(CV_COMP_SRC, 'train.parquet')
_ext_dir = os.path.dirname(_one('ext_meta.parquet', 'extlib-gnps-full'))
_np_table = _one('natural_products.parquet', 'natural-product-knowledge-table')
_cv_log('competition_dir', CV_COMP_SRC)
_cv_log('external_library', _ext_dir)

# --- evaluation molecules ---
_ext = pd.read_parquet(os.path.join(_ext_dir, 'ext_meta.parquet'))
_ext['row'] = np.arange(len(_ext))
_train = pq.read_table(_train_src, columns=['inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
_train_ik = set(_train.inchikey14)
_np_ik = set(pd.read_parquet(_np_table, columns=['ik14']).ik14)
_q = _ext[_ext.adduct.isin(CV_ADDUCTS) & ~_ext.inchikey14.isin(_train_ik) & _ext.inchikey14.isin(_np_ik)].copy()
# keep a spectrum only if its precursor agrees with the structure (the library has precursor 0, adducts that do not
# match the mass, and values rounded to 0.1): the hidden test is timsTOF, so a molecule never fails on its mass there
from rdkit.Chem import Descriptors as _Desc  # noqa: E402
_mono = {s: _Desc.ExactMolWt(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else np.nan
         for s in _q.normalized_smiles.unique()}
_theo = _q.normalized_smiles.map(_mono) + np.where(_q.adduct == '[M+H]+', 1.007276, -1.007276)
_q['ppm'] = (_q.precursor_mz - _theo) / _theo * 1e6
_cv_log('spectra_dropped_precursor_off_5ppm', int((~(_q.ppm.abs() <= CV_PPM)).sum()))
_q = _q[_q.ppm.abs() <= CV_PPM]
_answers = _q.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].copy()
_answers['mkey'] = [cv_metric_key(s) for s in _answers.normalized_smiles]
_answers['formula'] = [_formula(s) for s in _answers.normalized_smiles]
_answers = _answers.dropna(subset=['mkey', 'formula'])
# drop an answer whose metric identity is a train structure (a tautomer or a different stereo/charge block)
_same = _train[_train.molecular_formula.isin(set(_answers.formula))].drop_duplicates('inchikey14')
_train_mkeys = {cv_metric_key(s) for s in _same.normalized_smiles}
_n0 = len(_answers)
_answers = _answers[~_answers.mkey.isin(_train_mkeys)]
_cv_log('answers_dropped_as_train_tautomers', _n0 - len(_answers))
if CV_N_MOLECULES:
    _answers['h'] = [hashlib.md5(k.encode()).hexdigest() for k in _answers.inchikey14]
    _answers = _answers.sort_values('h').head(int(CV_N_MOLECULES)).drop(columns='h')
_q = _q[_q.inchikey14.isin(set(_answers.inchikey14))]
CV_EXCLUDE_IK14 = set(_answers.inchikey14) | {_std_key(s) for s in _answers.normalized_smiles} - {None}
_excl = CV_EXCLUDE_IK14
_cv_log('n_molecules', len(_answers))
_cv_log('n_spectra', len(_q))
_cv_log('adducts', _q.adduct.value_counts().to_dict())
del _train, _same

# --- mirror /kaggle/input (real directories, file symlinks, patched copies of unpinned .py files naming /kaggle/input) ---
_patched, _pinned_kept, _n_links = [], [], 0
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
                if hashlib.sha256(_txt).hexdigest() in CV_PINS:
                    _pinned_kept.append(os.path.join(_rel, _f))
                else:
                    open(_d, 'wb').write(_txt.replace(b'/kaggle/input', CV_INPUT.encode()))
                    _patched.append(os.path.join(_rel, _f))
                    continue
        os.symlink(_s, _d)
        _n_links += 1
_cv_log('mirror_links', _n_links)
_cv_log('mirror_patched_py', _patched)
_cv_log('mirror_pinned_py_naming_kaggle_input_kept', _pinned_kept)

# --- competition files ---
CV_COMP = os.path.normpath(os.path.join(CV_INPUT, _comp_rel))
for _f in os.listdir(CV_COMP_SRC):
    if _f not in ('test.parquet', 'sample_submission.csv'):
        os.symlink(os.path.join(CV_COMP_SRC, _f), os.path.join(CV_COMP, _f))

_mz = np.load(os.path.join(_ext_dir, 'ext_mz.npy'), mmap_mode='r')
_it = np.load(os.path.join(_ext_dir, 'ext_in.npy'), mmap_mode='r')
_rows = []
for _r in _q.itertuples(index=False):
    _m = np.asarray(_mz[_r.row], dtype=np.float64)
    _i = np.asarray(_it[_r.row], dtype=np.float64)
    _ok = (_m > 0) & (_i > 0)
    _m, _i = _m[_ok], _i[_ok] ** 2
    if len(_m) < 3:
        continue
    _rows.append(dict(inchikey14=_r.inchikey14, ms2_mzs=_m, ms2_normalized_intensities=_i / _i.max(),
                      base_peak_intensity=1.0e6, adduct=_r.adduct,
                      ionization_mode='positive' if _r.adduct.endswith('+') else 'negative',
                      instrument_type='timsTOF', precursor_mz=float(_r.precursor_mz),
                      collision_energy_orig=f'{CV_CE:g}', collision_energy_ev=np.array([CV_CE]),
                      collision_energy_orig_units='eV', source_library=_r.source_library,
                      source_instrument=_r.instrument_type))
_qt = pd.DataFrame(_rows)
_qt['molecule_id'] = ['m_' + hashlib.md5(k.encode()).hexdigest()[:6] for k in _qt.inchikey14]
assert _qt.groupby('molecule_id').inchikey14.nunique().max() == 1, 'molecule id collision'
_qt['spectrum_id'] = ['s_' + hashlib.md5(f'{k}/{i}'.encode()).hexdigest()[:8] for i, k in enumerate(_qt.inchikey14)]
_test_schema = pq.read_schema(os.path.join(CV_COMP_SRC, 'test.parquet'))
_test = pa.Table.from_pandas(_qt[_test_schema.names], preserve_index=False).cast(_test_schema)
pq.write_table(_test, os.path.join(CV_COMP, 'test.parquet'))
_ss = pd.read_csv(os.path.join(CV_COMP_SRC, 'sample_submission.csv'), dtype=str, keep_default_na=False)
_mids = sorted(_qt.molecule_id.unique())
pd.DataFrame({'molecule_id': _mids, 'smiles': [_ss.smiles.iloc[0]] * len(_mids)}).to_csv(
    os.path.join(CV_COMP, 'sample_submission.csv'), index=False)
_truth = _qt.drop_duplicates('molecule_id')[['molecule_id', 'inchikey14', 'source_library', 'source_instrument']].merge(
    _answers, on='inchikey14')
_truth['n_spectra'] = _truth.molecule_id.map(_qt.molecule_id.value_counts())
_truth['adducts'] = _truth.molecule_id.map(_qt.groupby('molecule_id').adduct.agg(lambda s: '|'.join(sorted(set(s)))))
_truth.to_csv(os.path.join(CV_OUT, 'truth.csv'), index=False)
_qt.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']).to_csv(os.path.join(CV_OUT, 'query_spectra.csv'), index=False)
_cv_log('test_spectra', len(_qt))
_cv_log('test_molecules', len(_mids))
del _mz, _it, _ext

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
_cv_log('prelude_seconds', round(time.time() - CV_T0))
