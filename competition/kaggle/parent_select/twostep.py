"""One- and two-step derivatives of library structures (Issue #44; copied unchanged for Issue #51).

The 25 reaction SMARTS are the transform table of Issue #35 (site localisation). A path is one transform or an ordered
pair of transforms; its mass change is the sum of the single-step changes. Nothing here is learned.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

TRANSFORMS = [
    ("O_methyl", "[OX2H1;$(O[#6]):1]>>[O:1]C"),
    ("N_methyl", "[NX3;H1,H2;!$(N[C,S]=[O,S,N]);!$(N-a):1]>>[N:1]C"),
    ("O_demethyl", "[#6:2][OX2:1][CH3]>>[#6:2][O:1]"),
    ("N_demethyl", "[#7:1][CH3]>>[#7:1]"),
    ("ar_hydroxyl", "[cH:1]>>[c:1]O"),
    ("al_hydroxyl", "[CX4;!H0;!$(C[O,N,S]):1]>>[C:1]O"),
    ("dehydroxyl", "[#6:1][OX2H1]>>[#6:1]"),
    ("ar_methoxyl", "[cH:1]>>[c:1]OC"),
    ("O_hexose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(CO)C(O)C(O)C1O"),
    ("O_deoxyhexose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(C)C(O)C(O)C1O"),
    ("O_pentose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OCC(O)C(O)C1O"),
    ("O_glucuronide", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O"),
    ("O_acetyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(C)=O"),
    ("O_sulfate", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]S(=O)(=O)O"),
    ("O_prenyl", "[OX2H1;$(Oc):1]>>[O:1]CC=C(C)C"),
    ("C_prenyl", "[cH:1]>>[c:1]CC=C(C)C"),
    ("O_malonyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)CC(=O)O"),
    ("O_galloyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1"),
    ("O_coumaroyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1"),
    ("O_caffeoyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1"),
    ("hydrogenation", "[C:1]=[C:2]>>[C:1][C:2]"),
    ("dehydrogenation", "[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]"),
    ("alcohol_oxidation", "[CX4;H1,H2:1][OX2H1:2]>>[C:1]=[O:2]"),
    (
        "de_hexose",
        "[#6:1][OX2:2][CH1]1[OX2][CH1]([CH2][OX2H1])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]>>[#6:1][O:2]",
    ),
    (
        "de_deoxyhexose",
        "[#6:1][OX2:2][CH1]1[OX2][CH1]([CH3])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]>>[#6:1][O:2]",
    ),
]
RXN = {n: AllChem.ReactionFromSmarts(s) for n, s in TRANSFORMS}
PROBES = [
    "COc1cc(CC=CC(O)CO)ccc1O",
    "CNc1ccccc1CC(C)O",
    "CN(C)CCO",
    "CNCCO",
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
    "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
]
# a transform and its inverse cancel; such pairs are not two-step paths
INVERSE = {
    ("O_methyl", "O_demethyl"),
    ("N_methyl", "N_demethyl"),
    ("ar_hydroxyl", "dehydroxyl"),
    ("al_hydroxyl", "dehydroxyl"),
    ("O_hexose", "de_hexose"),
    ("O_deoxyhexose", "de_deoxyhexose"),
    ("hydrogenation", "dehydrogenation"),
}


def apply(smiles_or_mol, name: str, max_products: int = 200) -> dict[str, str]:
    """-> {standard InChIKey14: SMILES} of the products of one transform"""
    m = Chem.MolFromSmiles(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    if m is None:
        return {}
    try:
        prods = RXN[name].RunReactants((m,), maxProducts=max_products)
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for (p,) in prods:
        try:
            p = Chem.RWMol(p)
            Chem.SanitizeMol(p)
            smi = Chem.MolToSmiles(p)
            k = Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
        except Exception:  # noqa: BLE001
            continue
        if k:
            out.setdefault(k, smi)
    return out


def deltas() -> dict[str, float]:
    """Monoisotopic mass change of every transform, measured on probe molecules."""
    out = {}
    for s in PROBES:
        pm = Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
        for name in RXN:
            if name in out:
                continue
            for smi in apply(s, name).values():
                out[name] = round(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)) - pm, 5)
                break
    missing = [n for n in RXN if n not in out]
    assert not missing, missing
    return out


def paths(max_steps: int = 2) -> dict[tuple[str, ...], float]:
    """-> {path: mass change}; two-step paths skip a transform followed by its inverse"""
    d = deltas()
    out = {(a,): v for a, v in d.items()}
    if max_steps >= 2:
        for a, b in product(d, repeat=2):
            if (a, b) in INVERSE or (b, a) in INVERSE:
                continue
            out[(a, b)] = round(d[a] + d[b], 5)
    return out


def generate(smiles: str, path: tuple[str, ...], cap: int = 2000) -> dict[str, str]:
    """-> {standard InChIKey14: SMILES} of every product of the path applied to the structure (all sites)"""
    cur = {"": smiles}
    for name in path:
        nxt = {}
        for smi in cur.values():
            nxt.update(apply(smi, name))
            if len(nxt) >= cap:
                break
        cur = nxt
        if not cur:
            return {}
    return cur


def prep(mz, it, prec):
    """sqrt-intensity, unit-norm peaks below the precursor"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 0.5)
    mz, it = mz[ok], np.sqrt(it[ok])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    n = float(np.linalg.norm(it)) or 1.0
    return mz, it / n


def modcos(q, r, shift: float, tol: float = 0.015) -> tuple[float, int]:
    """greedy modified cosine: peaks match unshifted or shifted by `shift` (query - reference precursor)"""
    (m1, a), (m2, b) = q, r
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0
    cand = []
    for s in (0.0, shift) if abs(shift) > tol else (0.0,):
        lo = np.searchsorted(m2, m1 - s - tol)
        hi = np.searchsorted(m2, m1 - s + tol, "right")
        for i in range(len(m1)):
            for j in range(lo[i], hi[i]):
                cand.append((a[i] * b[j], i, j))
    cand.sort(reverse=True)
    ui, uj, tot, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        tot += v
        n += 1
    return tot, n
