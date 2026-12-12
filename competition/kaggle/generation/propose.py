"""構造生成の3経路。入力は類似スペクトルの親構造と観測ピークのみ。"""

import time
from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdChemReactions, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from competition.kaggle.generation.parents import ADDUCT

MASS = Descriptors.ExactMolWt
WATER = 18.010565
HYDROGEN = 1.007825
TAUT = rdMolStandardize.TautomerEnumerator()


def key87(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14] or None


class Observation:
    def __init__(self, frame):
        mass = []
        peaks = set()
        for r in frame.itertuples(index=False):
            if r.adduct not in ADDUCT:
                continue
            delta = ADDUCT[r.adduct]
            mass.append(float(r.precursor_mz) - delta)
            w = np.asarray(r.ms2_normalized_intensities)
            for i in np.argsort(-w)[:50]:
                m = float(r.ms2_mzs[i])
                if 28 < m < r.precursor_mz - 1 and w[i] >= 0.01 * w.max():
                    peaks.add(round((m - delta) * 1000))
        self.target = float(np.median(mass)) if mass else 0.0
        self.tol = max(0.003, self.target * 6e-6)
        self.peaks = {p + i for p in peaks for i in range(-8, 9)}

    def hit(self, m):
        return round(m * 1000) in self.peaks

    def matches(self, m):
        return abs(m - self.target) <= self.tol


def cuts(mol):
    """非環状単結合を一つ切り、接続原子の元素とダミー付き部品を返す。"""
    seen = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        parts = Chem.GetMolFrags(cut, asMols=True)
        if len(parts) != 2:
            continue
        for a, b in (parts, parts[::-1]):
            if a.GetNumHeavyAtoms() < 2:
                continue
            token = Chem.MolToSmiles(a)
            if token in seen:
                continue
            seen.add(token)

            def endpoint(f):
                return next(x for x in f.GetAtoms() if not x.GetAtomicNum()).GetNeighbors()[0]

            yield a, MASS(a), endpoint(a).GetAtomicNum(), endpoint(b).GetAtomicNum()


def join_parts(a, b):
    mol = Chem.RWMol(Chem.CombineMols(a, b))
    ends = [x for x in mol.GetAtoms() if x.GetAtomicNum() == 0]
    i, j = [x.GetNeighbors()[0].GetIdx() for x in ends]
    mol.AddBond(i, j, Chem.BondType.SINGLE)
    for x in sorted([x.GetIdx() for x in ends], reverse=True):
        mol.RemoveAtom(x)
    Chem.SanitizeMol(mol)
    return mol.GetMol()


def reaction(s):
    return rdChemReactions.ReactionFromSmarts(s)


# 質量差、構造変換、中性損失として検出するか
EDITS = [
    (14.015650, reaction("[O;H1:1]>>[O:1]C"), False),
    (15.994915, reaction("[cH:1]>>[c:1]O"), False),
    (42.010565, reaction("[O;H1:1]>>[O:1]C(C)=O"), True),
    (162.052823, reaction("[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O"), True),
    (146.057909, reaction("[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O"), True),
    (132.042259, reaction("[O;H1:1]>>[O:1]C1OCC(O)C(O)C1O"), True),
    (176.032088, reaction("[O;H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O"), True),
]
ACYL = reaction("[C:1](=[O:2])[OH].[O,N;H1,H2;!$([O,N]-C=O):3]>>[C:1](=[O:2])[*:3]")
ACID = Chem.MolFromSmarts("[CX3](=O)[OH]")


HYDROLYZE = reaction("[C:1](=[O:2])-!@[O,N:3]>>[C:1](=[O:2])O.[*:3]")
NUCLEOPHILE = Chem.MolFromSmarts("[O,N;H1,H2;!$([O,N]-C=O)]")


def building_blocks(parents):
    """近傍に含まれる遊離部品と、エステル・アミドを加水分解した部品。"""
    acids = {}
    nucs = {}
    for mol, mass, sim in parents:
        if mol.HasSubstructMatch(ACID):
            acids[Chem.MolToSmiles(mol)] = (mol, mass, sim)
        if mol.HasSubstructMatch(NUCLEOPHILE):
            nucs[Chem.MolToSmiles(mol)] = (mol, mass, sim)
        for acid, nuc in HYDROLYZE.RunReactants((mol,), maxProducts=12):
            for table, part in [(acids, acid), (nucs, nuc)]:
                try:
                    Chem.SanitizeMol(part)
                except ValueError:
                    continue
                if part.GetNumHeavyAtoms() >= 2:
                    table.setdefault(Chem.MolToSmiles(part), (part, MASS(part), sim))
    return acids.values(), nucs.values()


def block_index(train):
    """学習集合に遊離型で実在する小さな酸・求核剤の索引。"""
    import pandas as pd

    data = pd.read_parquet(
        train, columns=["ingest_lib", "inchikey14", "normalized_smiles", "precursor_mz"]
    )
    data = data[
        (~data.ingest_lib.isin(["enveda-180", "enveda-np-examples"])) & (data.precursor_mz < 375)
    ].drop_duplicates("inchikey14")
    result = [defaultdict(list), defaultdict(list)]
    for smi in data.normalized_smiles:
        if not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if not mol or Chem.GetFormalCharge(mol) or not 3 <= mol.GetNumHeavyAtoms() <= 24:
            continue
        if any(a.GetSymbol() not in ("C", "O", "N", "S") for a in mol.GetAtoms()):
            continue
        mass = MASS(mol)
        for table, pat in zip(result, (ACID, NUCLEOPHILE), strict=True):
            if mol.HasSubstructMatch(pat):
                table[round(mass * 100)].append((mol, mass, 0.0))
    return result


def acyl_pairs(obs, acids, nucs, blocks):
    for a in acids:
        for b in nucs:
            if obs.matches(a[1] + b[1] - WATER):
                yield a, b
    if blocks is None:
        return
    # 一方は必ず近傍由来。反対側は両側の証拠があるときだけ索引で補う。
    for seq, idx in [(acids, 1), (nucs, 0)]:
        for part in seq:
            m = part[1]
            if not (obs.hit(m) or obs.hit(m - WATER)):
                continue
            k = round((obs.target + WATER - m) * 100)
            for j in (k - 1, k, k + 1):
                for other in blocks[idx].get(j, []):
                    n = other[1]
                    if obs.matches(m + n - WATER) and (obs.hit(n) or obs.hit(n - WATER)):
                        yield (part, other) if idx == 1 else (other, part)


def proposals(obs, parents, deadline=float("inf"), blocks=None):
    if not 70 < obs.target < 1200:
        return []
    good = []
    for smi, sim in parents:
        mol = Chem.MolFromSmiles(smi)
        if (
            mol is None
            or "." in smi
            or Chem.GetFormalCharge(mol) != 0
            or mol.GetNumHeavyAtoms() > 65
        ):
            continue
        good.append((mol, MASS(mol), sim))
    rows = {}

    def add(mol, route, evidence, score):
        try:
            Chem.SanitizeMol(mol)
            if not obs.matches(MASS(mol)) or Chem.GetFormalCharge(mol):
                return
            token = Chem.MolToSmiles(mol, isomericSmiles=False)
            if token not in rows:
                rows[token] = dict(
                    smiles=token,
                    formula=rdMolDescriptors.CalcMolFormula(mol),
                    routes=[],
                    support=0,
                    similarity=0.0,
                )
            r = rows[token]
            if route not in r["routes"]:
                r["routes"].append(route)
            r["support"] = max(r["support"], int(evidence))
            r["similarity"] = max(r["similarity"], float(score))
        except (ValueError, RuntimeError):
            return

    # 加水分解前後の形。片側だけなら相手も近傍の部品に限定し、支持数を1とする。
    acids, nucs = building_blocks(good)
    for (a, ma, sa), (b, mb, sb) in acyl_pairs(obs, acids, nucs, blocks):
        if not obs.matches(ma + mb - WATER):
            continue
        h1 = obs.hit(ma) or obs.hit(ma - WATER)
        h2 = obs.hit(mb) or obs.hit(mb - WATER)
        if not (h1 or h2):
            continue
        for (product,) in ACYL.RunReactants((a, b), maxProducts=12):
            add(product, "acyl", int(h1) + int(h2), min(sa, sb) if sa and sb else max(sa, sb) * 0.5)

    # 2段目の脱離で生じる中間体と、もう一つの対応ピークを要求。
    for a, ma, sa in good:
        for d1, r1, _ in EDITS:
            if not obs.hit(ma + d1):
                continue
            for d2, r2, labile in EDITS:
                if not labile or not obs.matches(ma + d1 + d2):
                    continue
                extra = obs.hit(ma) or obs.hit(d2) or (d1 != d2 and obs.hit(ma + d2))
                if not extra and sa < 0.4:
                    continue
                for (mid,) in r1.RunReactants((a,), maxProducts=8):
                    try:
                        Chem.SanitizeMol(mid)
                    except ValueError:
                        continue
                    for (product,) in r2.RunReactants((mid,), maxProducts=8):
                        add(product, "two_step", 1 + int(extra), sa)

    # 二つの異なる親から、切断時の元素の組が一致する部品をつなぐ。
    index = defaultdict(list)
    for a, _, sa in good:
        parts = list(cuts(a))
        if time.time() > deadline:
            raise TimeoutError("fragment generation")
        for part, m, x, y in parts:
            if m >= obs.target - 12:
                continue
            hit = obs.hit(m + HYDROGEN) or obs.hit(m - HYDROGEN)
            for bucket in range(
                round((obs.target - m) * 100) - 1, round((obs.target - m) * 100) + 2
            ):
                for other, n, sb, other_hit in index[y, x, bucket]:
                    if not (hit or other_hit) or not obs.matches(m + n):
                        continue
                    try:
                        add(
                            join_parts(part, other),
                            "exchange",
                            int(hit) + int(other_hit),
                            min(sa, sb) if sa and sb else max(sa, sb) * 0.5,
                        )
                    except (ValueError, RuntimeError):
                        continue
        for part, m, x, y in parts:
            index[x, y, round(m * 100)].append(
                (part, m, sa, obs.hit(m + HYDROGEN) or obs.hit(m - HYDROGEN))
            )
    return sorted(
        rows.values(),
        key=lambda r: (-r["support"], -len(r["routes"]), -r["similarity"], r["smiles"]),
    )
