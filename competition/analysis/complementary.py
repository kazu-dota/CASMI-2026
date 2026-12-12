"""正負のスペクトルに共通する切断位置を検証する（#84）。"""

import csv
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

from competition.chem import PROTON
from competition.eval_impl import METRIC
from harness.eval.run import write_metrics

HYDROGEN = 1.007825032
EXP = "84-complementary-ions"


def cuts(mol):
    """環外単結合を切り、両側の中性質量の和を保つ。"""
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetFormalCharge() for a in mol.GetAtoms()):
        return
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        split = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        a, b = Chem.GetMolFrags(split, asMols=True, sanitizeFrags=False)
        for pos, neg in ((a, b), (b, a)):
            mp, mn = rd.CalcExactMolWt(pos), rd.CalcExactMolWt(neg)
            for donor, shift in ((pos, -HYDROGEN), (neg, HYDROGEN)):
                if any(atom.GetTotalNumHs() for atom in donor.GetAtoms()):
                    yield mp + shift + PROTON, mn - shift - PROTON


def matches(peaks, target):
    tol = max(0.005, target * 1e-5)
    i = bisect_left(peaks, target - tol)
    return i < len(peaks) and peaks[i] <= target + tol


def evidence(mol, positive, negative):
    single = False
    for pos, neg in cuts(mol):
        a, b = matches(positive, pos), matches(negative, neg)
        if a and b:
            return True, True
        single |= a or b
    return single, False


def rerank(candidates, positive, negative):
    """同一分子式の順位枠の中だけで安定に移動する。"""
    groups = defaultdict(list)
    flags = {}
    for i, smi in enumerate(candidates):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        groups[rd.CalcMolFormula(mol)].append(i)
        flags[i] = evidence(mol, positive, negative)
    variants = []
    for mode in (0, 1):
        out = candidates.copy()
        for ids in groups.values():
            ranked = sorted(ids, key=lambda i: not flags[i][mode])
            for dest, src in zip(ids, ranked, strict=True):
                out[dest] = candidates[src]
        variants.append(out)
    return variants


def run(cv, prediction):
    with (cv / "truth.csv").open(encoding="utf8") as f:
        truth = {r["molecule_id"]: r["normalized_smiles"] for r in csv.DictReader(f)}
    with prediction.open(encoding="utf8") as f:
        base = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(f)}
    spectra = defaultdict(dict)
    for r in pd.read_parquet(cv / "cv_test.parquet").itertuples():
        assert r.adduct not in spectra[r.molecule_id]
        spectra[r.molecule_id][r.adduct] = sorted(r.ms2_mzs)
    assert truth.keys() == base.keys() == spectra.keys() and len(base) == 186
    single, pair = base.copy(), base.copy()
    paired = {}
    for mid, sp in spectra.items():
        if "[M+H]+" in sp and "[M-H]-" in sp:
            paired[mid] = truth[mid]
            single[mid], pair[mid] = rerank(base[mid], sp["[M+H]+"], sp["[M-H]-"])
    assert len(paired) == 72
    for name, pred in (("base", base), ("single", single), ("pair", pair)):
        scores = METRIC(pred, truth)
        scores.update({"paired_" + k: v for k, v in METRIC(pred, paired).items()})
        scores["changed"] = sum(pred[m] != base[m] for m in paired)
        scores["top1_changed"] = sum(pred[m][0] != base[m][0] for m in paired)
        changes = [
            (METRIC.rank_of_answer(pred[m], t) or 26) - (METRIC.rank_of_answer(base[m], t) or 26)
            for m, t in paired.items()
        ]
        scores["improved"] = sum(d < 0 for d in changes)
        scores["worsened"] = sum(d > 0 for d in changes)
        write_metrics(
            EXP if name == "pair" else f"{EXP}/{name}",
            METRIC,
            scores[METRIC.name],
            scores,
            f"#78 external 186, #80 candidates, {name}",
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
