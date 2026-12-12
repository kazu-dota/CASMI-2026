"""#87 の追加候補だけを4モデルの既存採点に渡し、12モデルの融合前に最大1件採用。"""

import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from competition.kaggle.generation.parents import find_parents
from competition.kaggle.generation.propose import Observation, block_index, key87, proposals


def shortlist(rows, base):
    """同一構造を除く。断片の支持が片側だけなら元の候補と同じ式を要求する。"""
    if not rows:
        return []
    mols = [Chem.MolFromSmiles(s) for s in base]
    formulas = {rdMolDescriptors.CalcMolFormula(m) for m in mols if m is not None}
    known = {Chem.MolToInchiKey(m)[:14] for m in mols if m is not None}
    keys = set()
    out = []
    for r in rows[:30]:
        if r["support"] < 2 and r["formula"] not in formulas:
            continue
        sm = r["smiles"]
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(sm))[:14]
        if key and key not in known and key not in keys:
            out.append(sm)
            keys.add(key)
        if len(out) == 2:
            break
    return out


def generate87(train, test, sub, work, deadline, smoke=False):
    q = pd.read_parquet(test)
    df = pd.read_csv(sub, dtype=str, keep_default_na=False)
    if smoke:
        df = df[df.smiles.str.contains(";")].head(12)
    ids = set(df.molecule_id)
    q = q[q.molecule_id.astype(str).isin(ids)]
    parents = find_parents(train, q, deadline)
    blocks = block_index(train)
    by_id = dict(zip(df.molecule_id, df.smiles, strict=True))
    out = {}
    log = {}
    for mid, frame in q.groupby("molecule_id"):
        mid = str(mid)
        if time.time() >= deadline:
            break
        try:
            rows = proposals(Observation(frame), parents.get(mid, []), deadline, blocks)
            candidates = shortlist(rows, by_id[mid].split(";"))
        except TimeoutError:
            break
        except (ValueError, RuntimeError) as exc:
            log[mid] = {"error": str(exc)}
            continue
        log[mid] = {"generated": len(rows), "proposed": candidates}
        if candidates:
            out[mid] = candidates
    (work / "generation87.json").write_text(json.dumps(log))
    print("Generation #87", len(log), "evaluated", len(out), "with proposals", flush=True)
    return out


def select87(base, extra, models):
    """新規構造のうち4モデル中3つ以上で末尾を上回る最初の1件を採用。"""
    if len(base) < 3 or len(models) != 4:
        return base
    for sm in extra:
        if sm in base:
            continue
        scores = [(d.get(sm), d.get(base[-1])) for d in models]
        if any(a is None or b is None or not np.isfinite([a, b]).all() for a, b in scores):
            continue
        if sum(a > b for a, b in scores) < 3:
            continue
        k = key87(sm)
        f = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(sm))
        if not k or any(
            key87(s) == k
            for s in base
            if (m := Chem.MolFromSmiles(s)) is not None and rdMolDescriptors.CalcMolFormula(m) == f
        ):
            continue
        return base[:24] + [sm]
    return base


def insert87(work, additions, state):
    if not additions or not state:
        return
    path = work / "submission.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ev = pd.read_parquet(
        work / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"]
    )
    shield = ev.groupby("molecule_id").library_max.max().to_dict()
    changed = []
    for i, row in df.iterrows():
        mid = row.molecule_id
        if mid not in additions or shield.get(mid, 0) >= 0.80:
            continue
        base = row.smiles.split(";")
        models = [
            (state.get(k) or {}).get(mid, {})
            for k in ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
        ]
        new = select87(base, additions[mid], models)
        if new != base:
            changed.append(mid)
            df.at[i, "smiles"] = ";".join(new)
    print("#87 changed", len(changed), flush=True)
    (work / "insert87.json").write_text(json.dumps(changed))
    if changed:
        tmp = work / "gen87.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(path)
