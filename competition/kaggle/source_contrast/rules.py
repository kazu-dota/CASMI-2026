"""主要経路の支持が記録されなかった首位だけを再検討する。"""

import csv
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.isomer.model import encode, load_reference, predict

TAUT = rdMolStandardize.TautomerEnumerator()


def identity(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    key = Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]
    return key if len(key) == 14 else None


def eligible(rows, evidence, promoted):
    """返す値は、両経路の首位一致と異性体比較ができるかの2つ。"""
    if set(evidence.molecule_id) - rows.keys():
        raise ValueError("unknown evidence IDs")
    pairs = {}
    for mid, group in evidence.groupby("molecule_id", sort=False, observed=True):
        seq = rows[mid]
        if mid in promoted or len(seq) < 2 or not group.library_max.max() < 0.8:
            continue
        if not group.processed.all() or not (group.main_rank > 0).any():
            continue
        lookup = dict(zip(group.smiles, group.metric_key, strict=True))
        keys = [lookup[s] if s in lookup else identity(s) for s in seq[:2]]
        if not all(isinstance(k, str) and len(k) == 14 for k in keys) or keys[0] == keys[1]:
            continue
        head = group.loc[group.metric_key == keys[0]]
        other = group.loc[group.metric_key == keys[1]]
        if head.main_rank.gt(0).any() or len(other) != 1:
            continue
        main, engine = other.main_rank.iloc[0], other.engine2_rank.iloc[0]
        if not 1 <= main <= 5:
            continue
        masses = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in seq[:2]]
        pairs[mid] = (bool(main == 1 and engine == 1), abs(masses[0] - masses[1]) <= 0.005)
    return pairs


def favors_second(signals):
    if not signals:
        return False
    scores = np.asarray(list(signals.values()))[:, 1, :]
    margin = (scores[:, 1] - scores[:, 0]) / np.maximum(scores.std(axis=1), 1e-6)
    return bool(np.isfinite(margin).all() and margin.mean() > 0)


def choose(pairs, signals, mode="combined"):
    selected = set()
    for mid, (agree, comparable) in pairs.items():
        vote = comparable and favors_second(signals.get(mid))
        if (mode != "spectra" and agree) or (mode != "agreement" and vote):
            selected.add(mid)
    return selected


def reorder(rows, selected):
    return {m: (v[1::-1] + v[2:] if m in selected else v) for m, v in rows.items()}


def save_checked(path, rows, selected):
    if not selected:
        return
    tmp = path.with_suffix(".source.tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for m, v in reorder(rows, selected).items():
            w.writerow([m, ";".join(v)])
    changed = read_candidates(tmp.read_bytes())
    if list(changed) != list(rows):
        raise ValueError("ID mismatch")
    for m, old in rows.items():
        new = changed[m]
        if m in selected:
            if len(old) < 2 or new[0] != old[1] or new[1] != old[0] or new[2:] != old[2:]:
                raise ValueError("unexpected candidate change")
        elif old != new:
            raise ValueError("protected row changed")
    tmp.replace(path)


def run(work, comp, post, deadline, smoke=False):
    path = work / "submission.csv"
    rows = read_candidates(path.read_bytes())
    before = read_candidates((work / "submission_pre_apex_extlib.csv").read_bytes())
    after = read_candidates(post)
    if not (rows.keys() == before.keys() == after.keys()):
        raise ValueError("inconsistent stage IDs")
    promoted = {m for m in rows if before[m][0] != after[m][0]}
    ev = pd.read_parquet(work / "frozen_candidate_evidence.parquet")
    pairs = eligible(rows, ev, promoted)
    targets = {m: rows[m] for m, (agree, near) in pairs.items() if near and not agree}
    spectra = {}
    if (targets or smoke) and time.time() + 600 < deadline:
        q = pd.read_parquet(comp / "test.parquet")
        ref = load_reference(comp / "train.parquet")
        if smoke and not targets:
            # Exercise the full projection even if the sample has no eligible conflicts.
            ids = q.loc[q.adduct.isin(["[M+H]+", "[M-H]-"]), "molecule_id"].unique()[:2]
            targets = {m: rows[m] for m in ids}
        x, f = encode(ref)
        del ref["ms2_mzs"], ref["ms2_normalized_intensities"]
        spectra = predict(ref, x, f, q, targets)
        if smoke and not spectra:
            raise ValueError("empty smoke projection")
    selected = choose(pairs, spectra)
    save_checked(path, rows, selected)
    print(
        "source97", len(rows), "pairs", len(pairs), "scored", len(spectra), "swaps", len(selected)
    )
