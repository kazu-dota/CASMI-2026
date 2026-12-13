"""外部参照で首位が変わった同一分子式の候補だけを再比較する。"""

import csv
from functools import lru_cache

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from competition.kaggle.guarded_fusion.guard import read_candidates


@lru_cache(maxsize=10000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False), CalcMolFormula(mol)


def decide(items, early, pre, post, promotion):
    if len(items) < 2 or not early:
        return False, False
    first, second = map(structure, items[:2])
    if not first or not second or first == second or first[1] != second[1]:
        return False, False
    if first != structure(post) or second != structure(pre) or second != structure(early):
        return False, False
    if promotion is None:
        return True, False
    cosine, promoted = promotion
    return True, 0.80 <= cosine < 0.95 and structure(promoted) == first


def decisions(work, base, trace, post_data):
    ev = pd.read_parquet(
        work / "frozen_candidate_evidence.parquet",
        columns=["molecule_id", "smiles", "baseline_rank"],
    )
    early = ev[ev.baseline_rank == 1].set_index("molecule_id").smiles
    if not early.index.is_unique:
        raise ValueError("ambiguous baseline")
    pre = read_candidates((work / "submission_pre_apex_extlib.csv").read_bytes())
    post = read_candidates(post_data)
    if not (base.keys() == pre.keys() == post.keys()):
        raise ValueError("inconsistent stage IDs")
    return {
        m: decide(seq, early.get(m), pre[m][0], post[m][0], trace.get(m)) for m, seq in base.items()
    }


def apply_audit(work, trace, post_data):
    path = work / "submission.csv"
    base = read_candidates(path.read_bytes())
    moved = set()
    if trace:
        flags = decisions(work, base, trace, post_data)
        moved = {m for m, (_, active) in flags.items() if active}
    if moved:
        tmp = path.with_suffix(".audit.tmp")
        with tmp.open("w", encoding="utf8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["molecule_id", "smiles"])
            for m, items in base.items():
                row = [items[1], items[0], *items[2:]] if m in moved else items
                writer.writerow([m, ";".join(row)])
        after = read_candidates(tmp.read_bytes())
        if list(base) != list(after):
            raise ValueError("unexpected molecule order")
        for m, old in base.items():
            expected = old[:2][::-1] + old[2:] if m in moved else old
            if after[m] != expected:
                raise ValueError("invalid rank swap")
        tmp.replace(path)
    print("promotion-audit-93", len(base), "promotions", len(trace), "swaps", len(moved))
