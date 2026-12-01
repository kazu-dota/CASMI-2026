# Isomer-signal check on val_np (Issue #29): do the NLC and ICEBERG+GLACIER rerankers of the public 0.514 notebooks
# (adityaraj0612 exp365) carry real same-formula isomer signal? The pipeline's own order inside a formula group is
# contaminated (its scorers were trained on val_np), so each signal orders the group alone, on lists whose
# same-formula groups were shuffled first. Inputs: the pipeline-CV run's cv_out (kazu02/casmi26-pipeline-cv).
import base64
import glob
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd

try:
    import rdkit  # noqa: F401
except ImportError:
    _tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    _whl = [w for w in glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) if _tag in w]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
T0 = time.time()
print('python', sys.version, flush=True)
OUT = '/kaggle/working'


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
        cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
    return cache[s]


CV = os.path.dirname(sorted(glob.glob('/kaggle/input/**/cv_out/truth.csv', recursive=True), key=len)[0])
truth = pd.read_csv(f'{CV}/truth.csv', dtype=str)
TRUTH = dict(zip(truth.molecule_id, truth.mkey))
TEST = pd.read_parquet(f'{CV}/test.parquet')
BASE = os.environ.get('ISO_BASE', 'submission_before_vt.csv')


def read(name):
    s = pd.read_csv(f'{CV}/{name}', dtype=str, keep_default_na=False)
    return {m: [t for t in x.split(';') if t][:25] for m, x in zip(s.molecule_id, s.smiles)}


LISTS = read(BASE)
REPORT = {'base': BASE, 'cv_dir': CV}


def rr(lists):
    out = []
    for mid, target in TRUTH.items():
        seen, rank, hit = set(), 0, 0.0
        for s in lists.get(mid, []):
            k = key(s)
            if k is not None and k in seen:
                continue
            if k is not None:
                seen.add(k)
            rank += 1
            if k == target:
                hit = 1.0 / rank
                break
        out.append(hit)
    return np.array(out)


def shuffle_groups(L, rng):
    L = list(L)
    fs = [formula(s) for s in L]
    for f in set(fs):
        idx = [i for i, x in enumerate(fs) if x == f]
        if len(idx) > 1:
            vals = [L[i] for i in rng.permutation(idx)]
            for i, v in zip(idx, vals):
                L[i] = v
    return L


def order_groups(L, score):
    """Re-order each same-formula group by score (desc, stable); other positions unchanged."""
    L = list(L)
    fs = [formula(s) for s in L]
    out = list(L)
    for f in set(fs):
        idx = [i for i, x in enumerate(fs) if x == f]
        if len(idx) > 1:
            ranked = sorted(idx, key=lambda i: -score.get(L[i], -1e9))
            for slot, i in zip(idx, ranked):
                out[slot] = L[i]
    return out


def group_stats(name, score_by_mid):
    """Truth vs same-formula decoys, using the signal alone."""
    wins = losses = ties = top = n = top_tied = 0
    exp_tied = 0.0
    exp = 0.0
    for mid, target in TRUTH.items():
        L = LISTS.get(mid, [])
        ks = [key(s) for s in L]
        if target not in ks:
            continue
        t = ks.index(target)
        f = formula(L[t])
        grp = [i for i, s in enumerate(L) if formula(s) == f and (ks[i] != target or i == t)]
        sc = score_by_mid.get(mid)
        if len(grp) < 2 or not sc:
            continue
        vals = {i: sc.get(L[i]) for i in grp}
        if vals[t] is None or sum(v is not None for v in vals.values()) < 2:
            continue
        others = [v for i, v in vals.items() if i != t and v is not None]
        if max(others + [vals[t]]) == min(others + [vals[t]]):
            ties += 1
            continue
        n += 1
        wins += sum(vals[t] > o for o in others)
        losses += sum(vals[t] < o for o in others)
        top += vals[t] > max(others)
        top_tied += vals[t] >= max(others)
        exp_tied += 1 / (1 + sum(o == vals[t] for o in others)) if vals[t] >= max(others) else 0.0
        exp += 1 / (len(others) + 1)
    REPORT[name] = dict(molecules=n, all_tied=ties, pairwise_win=wins / max(1, wins + losses), pairs=wins + losses,
                        truth_top=top, truth_top_or_tied=top_tied, expected_top_after_tie_break=exp_tied, random_expected_top=exp)
    print(name, REPORT[name], flush=True)


def shuffled_effect(name, score_by_mid, reps=20):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(reps):
        sh = {m: shuffle_groups(L, rng) for m, L in LISTS.items()}
        after = {m: order_groups(L, score_by_mid.get(m) or {}) for m, L in sh.items()}
        d.append(float((rr(after) - rr(sh)).mean()))
    REPORT[name + '_shuffled_dmrr'] = dict(mean=float(np.mean(d)), sd=float(np.std(d)), reps=reps)
    print(name, 'shuffled dMRR', REPORT[name + '_shuffled_dmrr'], flush=True)


# ---------- NLC (exp365 cell, embedded verbatim; NLC_ON switched off so only its functions load) ----------
NLC_SRC = base64.b64decode('__NLC_B64__').decode('utf-8').replace('NLC_ON = True', 'NLC_ON = False')
nlc_ns = {'__name__': 'nlc_cell'}
exec(compile(NLC_SRC, 'nlc_cell', 'exec'), nlc_ns)
nlc = types.SimpleNamespace(**nlc_ns)
groups = {str(m): g for m, g in TEST.groupby('molecule_id', sort=False)}
NLC = {}
for mid, L in LISTS.items():
    if mid in groups and len(L) > 1:
        score, strength = nlc.nlc_scores(nlc._nlc_spectra(groups[mid]), L)
        if score is not None:
            NLC[mid] = {s: float(v) for s, v in zip(L, score)}
print(f'[nlc] scored {len(NLC)} molecules in {time.time() - T0:.0f}s', flush=True)
group_stats('nlc', NLC)
shuffled_effect('nlc', NLC)

# ---------- ICEBERG 2.1 + GLACIER (exp355/exp365 cell's calls) ----------
try:
    import torch
    gl_hits = sorted([p for p in glob.glob('/kaggle/input/**/gl_runner.py', recursive=True) if 'glacier' in p.lower()], key=len)
    ice_hits = sorted([p for p in glob.glob('/kaggle/input/**/fuse.py', recursive=True) if 'iceberg' in p.lower()], key=len)
    import shutil
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    gl_pkg, ice_pkg = os.path.dirname(gl_hits[0]), os.path.dirname(ice_hits[0])

    def preseed_site(pkg, site):
        """Same approach as the pipeline's cp313 fix: install the package wheels with the rdkit 2025.3.6 build
        that matches this interpreter, then write the marker install_site() checks so it skips pip."""
        srcs = sorted(glob.glob(os.path.join(pkg, 'wheels', '*.whl.ice')) + glob.glob(os.path.join(pkg, 'wheels', '*.whl')))
        keep = [w for w in srcs if not os.path.basename(w).lower().startswith('rdkit')]
        tags = set(sys_tags())
        cand = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*')) +
                      glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl*', recursive=True))
        rd = [w for w in cand if tags.intersection(parse_wheel_filename(os.path.basename(w).removesuffix('.ice'))[3])]
        print('[fwd] rdkit 2025.3.6 candidates', [os.path.basename(c) for c in cand], '-> ok', [os.path.basename(c) for c in rd], flush=True)
        keep += rd[:1]
        wdir = os.path.join(site, '.wheels')
        os.makedirs(wdir, exist_ok=True)
        whl = []
        for w in keep:
            dst = os.path.join(wdir, os.path.basename(w).removesuffix('.ice'))
            shutil.copyfile(w, dst)
            whl.append(dst)
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--no-compile',
                            '--disable-pip-version-check', '--upgrade', '--target', site] + whl,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print('[fwd] preseed rc', r.returncode, (r.stdout or '')[-600:], flush=True)
        shutil.rmtree(wdir, ignore_errors=True)
        open(os.path.join(site, '.ice_site_ok'), 'w').write(chr(10).join(os.path.basename(w) for w in srcs))

    preseed_site(ice_pkg, f'{OUT}/ice_site')
    sys.path.insert(0, gl_pkg)
    sys.path.insert(0, ice_pkg)
    import fuse as ice_fuse
    import gl_fuse

    cands = {}
    for mid, L in LISTS.items():
        if len(L) >= 2:
            c = ice_fuse.ice_candidates(L, [formula(s) for s in L], top_n=25)
            if c:
                cands[mid] = c
    items = ice_fuse.build_ice_input(TEST, cands, covered_only=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ice = ice_fuse.run_ice(ice_pkg, items, workdir=f'{OUT}/ice_work', device=dev, budget_s=5400.0, site=f'{OUT}/ice_site')
    gl = gl_fuse.run_gl(gl_pkg, items, workdir=f'{OUT}/gl_work', device=dev, budget_s=5400.0, site=f'{OUT}/ice_site',
                        wheels=os.path.join(ice_pkg, 'wheels'))
    print(f'[fwd] ice={len(ice)} gl={len(gl)} molecules in {time.time() - T0:.0f}s', flush=True)
    sample = next(iter(ice.items()))
    REPORT['ice_sample'] = repr(sample)[:400]
    print('[fwd] sample', REPORT['ice_sample'], flush=True)

    def zmap(d):
        out = {}
        for mid, sc in d.items():
            if not isinstance(sc, dict) or len(sc) < 2:
                continue
            sc = {s: float(x) for s, x in sc.items() if x is not None}
            if len(sc) < 2:
                continue
            v = np.array(list(sc.values()))
            sd = v.std() or 1.0
            out[mid] = {s: (x - v.mean()) / sd for s, x in sc.items()}
        return out

    ICE, GL = zmap(ice), zmap(gl)
    FUSED = {m: {s: 0.5 * ICE.get(m, {}).get(s, 0.0) + 0.5 * GL.get(m, {}).get(s, 0.0)
                 for s in set(ICE.get(m, {})) | set(GL.get(m, {}))} for m in set(ICE) | set(GL)}
    for name, sc in (('iceberg', ICE), ('glacier', GL), ('ice_gl', FUSED)):
        group_stats(name, sc)
        shuffled_effect(name, sc)
    # the public cell as configured (rank-1 locked, weights 0.65, on the pipeline's own contaminated order)
    after = {}
    for mid, L in LISTS.items():
        if len(L) < 2:
            after[mid] = L
            continue
        fms = [formula(s) for s in L]
        base = [1.0 / (i + 1) for i in range(len(L))]
        o = gl_fuse.rerank_multi(L[1:], None, base[1:], fms[1:], [ice.get(mid, {}), gl.get(mid, {})], [0.65, 0.65],
                                 top_n=24, min_covered=2)
        after[mid] = [L[0]] + [L[1 + i] for i in o]
    REPORT['public_cell_on_pipeline_order_dmrr'] = float((rr(after) - rr(LISTS)).mean())
    json.dump({m: {'ice': ice.get(m), 'gl': gl.get(m)} for m in cands}, open(f'{OUT}/fwd_scores.json', 'w'), default=float)
except Exception as exc:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    REPORT['fwd_error'] = repr(exc)

json.dump({'nlc': NLC}, open(f'{OUT}/nlc_scores.json', 'w'))
REPORT['seconds'] = time.time() - T0
json.dump(REPORT, open(f'{OUT}/isomer_signal.json', 'w'), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
