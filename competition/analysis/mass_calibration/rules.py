"""評価対象自身を除き、同一付加イオンの近傍から質量誤差の中心を推定する。"""

import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

SHIFTS = {
    "[M+H]+": 1.00727647,
    "[M-H]-": -1.00727647,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013853,
    "[M-H2O-H]-": -19.017841,
}


@lru_cache(maxsize=50000)
def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None
    return CalcMolFormula(mol), CalcExactMolWt(mol)


def observed(frame):
    values = defaultdict(dict)
    reduced = frame.groupby(["molecule_id", "adduct"], observed=True).precursor_mz.median()
    for (mid, adduct), mz in reduced.items():
        if adduct in SHIFTS and math.isfinite(mz) and mz > SHIFTS[adduct]:
            values[mid][adduct] = mz - SHIFTS[adduct]
    return dict(values)


def anchors(rows):
    result = {}
    for mid, seq in rows.items():
        if len(seq) < 3:
            continue
        top = [describe(sm) for sm in seq[:3]]
        if None not in top and len({x[0] for x in top}) == 1:
            result[mid] = top[0][1]
    return result


def ppm(obs, mass):
    return (obs / mass - 1) * 1e6


def calibration(measurements, reference):
    """1分子・1付加イオンにつき1点。過疎な領域では判定を控える。"""
    pools = defaultdict(list)
    for m, mass in reference.items():
        for ion, obs in measurements.get(m, {}).items():
            pools[ion].append((obs, m, ppm(obs, mass)))
    result = {}
    for m, ions in measurements.items():
        result[m] = {}
        for ion, obs in ions.items():
            nearby = sorted((abs(x - obs), j, y) for x, j, y in pools[ion] if j != m)[:40]
            if len(nearby) < 10:
                continue
            y = np.array([v for _, _, v in nearby])
            center = float(np.median(y))
            spread = max(0.5, 1.4826 * float(np.median(np.abs(y - center))))
            result[m][ion] = (obs, center, spread)
    return result


def log_likelihood(mass, data, local):
    # Student t with three degrees of freedom. Shared scale across both controls.
    return np.array(
        [
            -2 * math.log1p(((ppm(obs, mass) - (center if local else 1.5)) / sd) ** 2 / 3)
            for obs, center, sd in data.values()
        ]
    )


def winner(seq, data, local=True):
    if not data or not seq:
        return 0
    leader = describe(seq[0])
    if leader is None:
        return 0
    baseline = log_likelihood(leader[1], data, local)
    seen = {leader[0]}
    best, index = math.log(3), 0
    for i, s in enumerate(seq[1:5], 1):
        item = describe(s)
        if not item or item[0] in seen:
            continue
        seen.add(item[0])
        delta = log_likelihood(item[1], data, local) - baseline
        gain = float(delta.sum()) - math.log(i + 1)
        if gain > best and delta.min() >= -math.log(3):
            best, index = gain, i
    return index


def rerank(rows, table, protected, local):
    result = {}
    for m, seq in rows.items():
        i = 0 if m in protected else winner(seq, table.get(m), local)
        result[m] = [seq[i], *seq[:i], *seq[i + 1 :]] if i else seq
    return result
