"""#87 の事後診断。片側だけを近傍の親に限定した場合の候補数を測る。"""

from collections import defaultdict
from functools import lru_cache

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from competition.kaggle.generation.propose import (
    ACYL,
    HYDROGEN,
    MASS,
    WATER,
    join_parts,
)

OTHER = {"exchange": "exchange", "acid": "nuc", "nuc": "acid"}


def read_parts(files, library, parent_names):
    """検証集合ごとのマスクを適用してから、部品を質量と接続端で索引化する。"""
    fragments = defaultdict(dict)
    local = defaultdict(dict)
    for path in files:
        frame = pd.read_parquet(path)
        for src, kind, sm, y, x, m in frame[frame.source.isin(library)].itertuples(
            index=False, name=None
        ):
            fragments[kind, y, x, round(m * 100)][sm] = m
            if src in parent_names:
                local[src][kind, sm, y] = (x, m)
    return fragments, local


def has_peak(obs, kind, mass):
    if kind == "exchange":
        return obs.hit(mass + HYDROGEN) or obs.hit(mass - HYDROGEN)
    return obs.hit(mass) or obs.hit(mass - WATER)


def candidate_pairs(obs, anchors, fragments):
    """正解を使わず、近傍にない反対側を全参照から取得する。"""
    for (kind, sm, y), (x, m) in anchors.items():
        hit = has_peak(obs, kind, m)
        if kind != "exchange" and not hit:
            continue
        needed = obs.target - m + (0 if kind == "exchange" else WATER)
        k = round(needed * 100)
        for j in (k - 1, k, k + 1):
            for other, n in fragments.get((OTHER[kind], x, y, j), {}).items():
                if (OTHER[kind], other, x) in anchors or abs(n - needed) > obs.tol:
                    continue
                if not ((kind == "exchange" and hit) or has_peak(obs, OTHER[kind], n)):
                    continue
                if kind == "nuc":
                    yield "acid", other, sm
                else:
                    yield kind, sm, other


@lru_cache(maxsize=16384)
def molecule(smiles):
    return Chem.MolFromSmiles(smiles)


def assemblies(obs, anchors, fragments):
    """同じ構造を異なる部品から生成した経路も残す。"""
    if not 70 < obs.target < 1200:
        return
    for kind, a, b in candidate_pairs(obs, anchors, fragments):
        left, right = molecule(a), molecule(b)
        if left is None or right is None:
            continue
        if kind == "exchange":
            try:
                items = [(join_parts(left, right),)]
            except (ValueError, RuntimeError):
                continue
        else:
            items = ACYL.RunReactants((left, right), maxProducts=12)
        for (mol,) in items:
            try:
                Chem.SanitizeMol(mol)
                if Chem.GetFormalCharge(mol) or not obs.matches(MASS(mol)):
                    continue
                sm = Chem.MolToSmiles(mol, isomericSmiles=False)
                yield sm, mol, kind, left, right
            except (ValueError, RuntimeError):
                continue


def products(obs, anchors, fragments):
    result = {}
    for sm, mol, *_ in assemblies(obs, anchors, fragments):
        if sm not in result:
            result[sm] = rdMolDescriptors.CalcMolFormula(mol)
    return [{"smiles": sm, "formula": f} for sm, f in result.items()]
