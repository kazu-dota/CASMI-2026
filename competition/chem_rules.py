"""化学の根拠を持つ、同じ分子式の候補を見分ける3つの得点(#71 / #72 / #73)。

- K1 (#71): 位置異性体の事前分布。既知の構造の原子環境(Morgan 半径 0〜2)の出現頻度。
- K2 (#72): 付加イオンの出方から官能基を推定。候補の官能基 → 付加イオンごとの観測確率。
- K3 (#73): 中性脱離・ラジカル脱離・診断イオンが要求する部分構造との整合。

どれも「同じ分子式の群の中」で候補の差を見るための得点で、絶対値に意味はない。
RDKit と numpy だけに依存する(Kaggle の最後のセルにそのまま埋め込める)。
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------------------------
# 共通: 付加イオン
# --------------------------------------------------------------------------------------------

PROTON = 1.007276
# 前駆イオンの m/z - 中性分子の質量(1価)
ADDUCT_SHIFT = {
    "[M+H]+": PROTON,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": PROTON - 18.010565,
    "[M-2H2O+H]+": PROTON - 2 * 18.010565,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - 18.010565,
    "[M+CH2O2-H]-": 46.005479 - PROTON,
    "[M+Cl]-": 34.969402,
}
ADDUCTS = list(ADDUCT_SHIFT)


def _mol(smiles: str):
    return Chem.MolFromSmiles(smiles) if smiles else None


# --------------------------------------------------------------------------------------------
# K2: 官能基の特徴(SMARTS)と、付加イオンごとのロジスティック回帰
# --------------------------------------------------------------------------------------------

# 名前 → SMARTS。数えるのは一致の数(原子の組の重複は除く)。
FG_SMARTS = {
    "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "phenol": "[OX2H1]c",
    "aliph_oh": "[OX2H1][CX4]",
    "tert_oh": "[OX2H1][CX4H0]([#6])([#6])[#6]",
    "benzylic_oh": "[OX2H1][CX4][c]",
    "allylic_oh": "[OX2H1][CX4]C=C",
    "sulfonic": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "phosphate": "P(=O)[OX2H1,OX1-]",
    "tetrazole": "c1nn[nH]n1",
    "acylsulfonamide": "C(=O)[NH]S(=O)(=O)",
    "basic_amine": (
        "[NX3;H2,H1,H0;$(N-[CX4]);!$(N-C=[O,S,N]);!$(N-a);!$(N-S(=O)=O);!$(N-[#7,#8]);!$(N-C#N)]"
    ),
    "amidine": "[NX3][CX3]=[NX2;!$(N-[O,N])]",
    "pyridine_n": "[nX2;r6]",
    "imidazole_n": "[nX2;r5]",
    "quat_n": "[N+;!$(N=O);!$(N-[O-]);!$([N+]=*)]",
    "ester": "[CX3](=O)[OX2][#6]",
    "amide": "[CX3](=O)[NX3]",
    "ketone": "[#6][CX3](=O)[#6]",
    "ether": "[OX2]([#6])[#6]",
    "methoxy_ar": "[CH3][OX2]c",
    "lactone": "[CX3;R](=O)[OX2;R]",
    "halogen": "[F,Cl,Br,I]",
}
FG_NAMES = list(FG_SMARTS)
_FG_PATTS = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}
for _k, _p in _FG_PATTS.items():
    assert _p is not None, _k


def functional_features(mol) -> np.ndarray:
    """官能基の数(上限 4)。最後の2列は、ヒドロキシ基の総数と、重原子数(log)。"""
    v = [min(len(mol.GetSubstructMatches(p)), 4) for p in _FG_PATTS.values()]
    n_oh = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[OX2H1]")))
    v.append(min(n_oh, 8))
    v.append(math.log(mol.GetNumHeavyAtoms() + 1))
    return np.array(v, dtype=np.float64)


K2_NAMES = FG_NAMES + ["n_oh", "log_heavy"]


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25):
    """L2 つきロジスティック回帰(IRLS)。X は標準化済みを想定。戻り値は (w, b)。"""
    n, d = X.shape
    A = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.eye(d + 1) * l2
    reg[-1, -1] = 0.0
    for _ in range(iters):
        z = A @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        s = np.clip(p * (1 - p), 1e-6, None)
        g = A.T @ (p - y) + reg @ w
        H = (A * s[:, None]).T @ A + reg
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-6:
            break
    return w[:-1], float(w[-1])


class AdductModel:
    """付加イオン a ごとの P(観測 | 官能基)。係数は probe の出力(JSON)から読む。"""

    def __init__(self, coefs: dict, mean: list, std: list):
        self.coefs = {a: (np.array(w), b) for a, (w, b) in coefs.items()}
        self.mean = np.array(mean)
        self.std = np.array(std)

    def prob(self, feats: np.ndarray) -> dict:
        x = (feats - self.mean) / self.std
        out = {}
        for a, (w, b) in self.coefs.items():
            z = float(x @ w + b)
            out[a] = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
        return out

    def score(self, observed: set, feats: np.ndarray, absent_weight: float = 0.5) -> float:
        """Σ_a [obs·log p + absent_weight·(1-obs)·log(1-p)]。未観測は、測っていないだけのことが
        あるので、重みを下げる。"""
        s = 0.0
        for a, p in self.prob(feats).items():
            p = min(max(p, 1e-4), 1 - 1e-4)
            s += math.log(p) if a in observed else absent_weight * math.log(1 - p)
        return s


# --------------------------------------------------------------------------------------------
# K1: 原子環境の出現頻度
# --------------------------------------------------------------------------------------------

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2)


def env_set(mol) -> frozenset:
    """Morgan 半径 0〜2 の環境(ハッシュ ID)の集合。"""
    return frozenset(_MORGAN.GetSparseCountFingerprint(mol).GetNonzeroElements())


def canon_key(mol) -> str:
    """立体を落とした正準 SMILES(DB の所属判定用)。"""
    return Chem.MolToSmiles(mol, isomericSmiles=False)


class EnvTable:
    """構造 DB での環境の出現頻度。候補が DB にあるときは、自分の寄与を引く(leave-one-out)。"""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.n: Counter = Counter()
        self.members: set = set()

    @property
    def total(self) -> int:
        return len(self.members)

    def add(self, mol) -> bool:
        key = canon_key(mol)
        if key in self.members:
            return False
        self.members.add(key)
        self.n.update(env_set(mol))
        return True

    def score(self, mol) -> float:
        key = canon_key(mol)
        own = 1 if key in self.members else 0
        denom = self.total + 1
        s = 0.0
        for e in env_set(mol):
            c = max(self.n.get(e, 0) - own, 0)
            s += math.log((c + self.alpha) / denom)
        return s


# --------------------------------------------------------------------------------------------
# K3: 中性脱離・診断イオン → 必要な部分構造
# --------------------------------------------------------------------------------------------

_HEXOSE = "[OX2][CX4]1O[CX4]([CX4][OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1[OX2]"
_DEOXYHEXOSE = "[OX2][CX4]1O[CX4]([CH3])[CX4]([OX2])[CX4]([OX2])[CX4]1[OX2]"
_PENTOSE = "[OX2][CX4]1[CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CH2][OX2]1"
_GLCA = "[OX2][CX4]1O[CX4]([CX3](=O)[OX2H1,OX1-])[CX4]([OX2])[CX4]([OX2])[CX4]1[OX2]"

# (名前, Δm, 極性('+','-','*'), 必要な部分構造の SMARTS のリスト(どれか1つ), 重み)
LOSS_RULES = [
    ("hexose", 162.0528, "*", [_HEXOSE], 1.0),
    ("deoxyhexose", 146.0579, "*", [_DEOXYHEXOSE], 1.0),
    ("pentose", 132.0423, "*", [_PENTOSE], 1.0),
    ("glucuronic", 176.0321, "*", [_GLCA], 1.0),
    ("ketene_acetyl", 42.0106, "*", ["[CH3]C(=O)[OX2,NX3]"], 0.7),
    ("acetic_acid", 60.0211, "*", ["[CH3]C(=O)[OX2][CX4]"], 0.7),
    ("co2", 43.9898, "-", ["[CX3](=O)[OX2H1,OX1-]", "[CX3;R](=O)[OX2;R]"], 0.7),
    ("so3", 79.9568, "*", ["[SX4](=O)(=O)[OX2]"], 1.0),
    ("so2", 63.9619, "+", ["[SX4](=O)(=O)"], 0.7),
    ("methyl_radical", 15.0235, "*", ["[CH3][OX2]c"], 0.7),
    ("methanol", 32.0262, "+", ["[CH3][OX2]"], 0.4),
    ("prenyl", 68.0626, "+", ["[CH2][CH]=C([CH3])[CH3]"], 0.7),
    ("ammonia", 17.0265, "+", ["[NX3;H2]", "[NX3;H1;!$(NC=O)]"], 0.4),
]

# (名前, m/z, 必要な部分構造のリスト, 重み)。正イオンのみ。
ION_RULES = [
    ("tropylium", 91.0542, ["[CH2]([#6,#7,#8])c"], 0.7),
    ("benzoyl", 105.0335, ["cC(=O)[#6,#7,#8]"], 0.7),
    ("phosphocholine", 184.0733, ["[N+](C)(C)(C)CCOP(=O)"], 1.0),
    ("hexose_oxonium", 163.0601, [_HEXOSE], 0.7),
]

_LOSS_PATTS = [
    (n, dm, pol, [Chem.MolFromSmarts(s) for s in ss], w) for n, dm, pol, ss, w in LOSS_RULES
]
_ION_PATTS = [(n, mz, [Chem.MolFromSmarts(s) for s in ss], w) for n, mz, ss, w in ION_RULES]
for _n, *_rest in _LOSS_PATTS:
    assert all(p is not None for p in _rest[2]), _n
for _n, *_rest in _ION_PATTS:
    assert all(p is not None for p in _rest[1]), _n

LOSS_TOL = 0.006
MIN_REL = 0.05


def observed_rules(spectra: list[dict]) -> dict:
    """分子の全スペクトルから、観測された規則を集める。

    spectra: [{'adduct', 'precursor_mz', 'mzs', 'ints'}]
    戻り値: {('loss', 名前): 最大の相対強度, ('ion', 名前): ...}
    """
    seen: dict = {}
    for sp in spectra:
        ad = sp.get("adduct")
        prec = float(sp["precursor_mz"])
        mzs = np.asarray(sp["mzs"], dtype=np.float64)
        ints = np.asarray(sp["ints"], dtype=np.float64)
        if len(mzs) == 0:
            continue
        ints = ints / max(ints.max(), 1e-12)
        pos = ad is not None and ad.endswith("+")
        keep = (ints >= MIN_REL) & (mzs < prec - 3.0)
        mz_k, in_k = mzs[keep], ints[keep]
        if len(mz_k) == 0:
            continue
        for name, dm, pol, _p, _w in _LOSS_PATTS:
            if (pol == "+" and not pos) or (pol == "-" and pos):
                continue
            if name == "methyl_radical" and ad not in ("[M+H]+", "[M-H]-"):
                continue
            hit = np.abs((prec - mz_k) - dm) <= LOSS_TOL
            if hit.any():
                k = ("loss", name)
                seen[k] = max(seen.get(k, 0.0), float(in_k[hit].max()))
        if pos:
            for name, mz, _p, _w in _ION_PATTS:
                hit = np.abs(mz_k - mz) <= LOSS_TOL
                if hit.any():
                    k = ("ion", name)
                    seen[k] = max(seen.get(k, 0.0), float(in_k[hit].max()))
    return seen


def rule_score(mol, seen: dict) -> tuple[float, list]:
    """観測された規則ごとに、候補が必要な部分構造を持てば +w、持たなければ -w。"""
    s, detail = 0.0, []
    for name, _dm, _pol, patts, w in _LOSS_PATTS:
        if ("loss", name) in seen:
            ok = any(mol.HasSubstructMatch(p) for p in patts)
            s += w if ok else -w
            detail.append((f"loss:{name}", ok))
    for name, _mz, patts, w in _ION_PATTS:
        if ("ion", name) in seen:
            ok = any(mol.HasSubstructMatch(p) for p in patts)
            s += w if ok else -w
            detail.append((f"ion:{name}", ok))
    return s, detail


# --------------------------------------------------------------------------------------------
# K4 (#75): 水脱離の梯子の段数と、候補の脱水可能な基の数
# --------------------------------------------------------------------------------------------

WATER = 18.010565
_WATER_ADDUCT_STEPS = {"[M-H2O+H]+": 1, "[M-H2O-H]-": 1, "[M-2H2O+H]+": 2}
_OH_ALIPH = Chem.MolFromSmarts("[OX2H1][CX4]")
_COOH = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


def water_ladder(spectra: list[dict]) -> int:
    """分子の全スペクトルでの、水の脱離の段数の最大値(付加イオン由来 + 前駆イオンからの梯子)。"""
    best = 0
    for sp in spectra:
        base = _WATER_ADDUCT_STEPS.get(sp.get("adduct"), 0)
        prec = float(sp["precursor_mz"])
        mzs = np.asarray(sp["mzs"], dtype=np.float64)
        ints = np.asarray(sp["ints"], dtype=np.float64)
        if len(mzs) == 0:
            best = max(best, base)
            continue
        ints = ints / max(ints.max(), 1e-12)
        keep = (ints >= MIN_REL) & (mzs < prec - 3.0)
        mz_k = mzs[keep]
        ladder = 0
        for k in range(1, 5):
            if len(mz_k) and (np.abs((prec - mz_k) - k * WATER) <= LOSS_TOL).any():
                ladder = k
        best = max(best, base + ladder)
    return best


def water_capacity(mol) -> int:
    """脱水できる基の数: 脂肪族 OH + カルボン酸(フェノール性 OH は数えない)。"""
    return len(mol.GetSubstructMatches(_OH_ALIPH)) + len(mol.GetSubstructMatches(_COOH))


def water_score(mol, k: int) -> float:
    """段数 k が容量を超えた分だけ下げる(矛盾があるときだけ)。k = 0 なら 0。"""
    return -float(max(0, k - water_capacity(mol))) if k > 0 else 0.0


# --------------------------------------------------------------------------------------------
# 評価: 正解 vs 同じ分子式の decoy
# --------------------------------------------------------------------------------------------


def group_eval(truth_score: float, decoy_scores: list[float], margin: float = 0.0) -> dict:
    """1 分子ぶん: 正解が decoy に勝つ数・引き分け・負け、(margin 以上の差での勝敗)。"""
    win = sum(truth_score > d for d in decoy_scores)
    tie = sum(truth_score == d for d in decoy_scores)
    lose = len(decoy_scores) - win - tie
    mwin = sum(truth_score - d >= margin for d in decoy_scores)
    mlose = sum(d - truth_score >= margin for d in decoy_scores)
    return dict(win=win, tie=tie, lose=lose, mwin=mwin, mlose=mlose, n=len(decoy_scores))
