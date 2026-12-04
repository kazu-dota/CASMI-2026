"""Issue #53: re-rank same-formula flavonoid candidates by their retro-Diels-Alder fragments.

Chemists place substituents on the A or B ring of a flavonoid from the 1,3-cleavage of the
C ring (retro-Diels-Alder, Ma et al. 1997): the 1,3A ion carries the A ring with O1 and C4,
the 1,3B ion carries C2, C3 and the B ring (B ring on C2: flavonoids; on C3: isoflavonoids).
Positional isomers with the same formula but a different A/B split of hydroxy, methoxy or
sugar groups predict different 1,3A / 1,3B masses, which the query spectra can confirm.

Pre-registered rule (nothing learned, nothing tuned on val_np):
- ions of a candidate: neutral masses of the 1,3A and 1,3B parts (atoms with their own
  hydrogens) of the molecule and of its aglycone (O-glycosidic sugars removed), as
  [part + H]+ / [part - H]- by polarity, each also with one hydrogen more or less;
- support of a candidate = mean over the molecule's query spectra of the summed relative
  intensity (base peak = 1) of the distinct peaks within TOL of one of its ions, peaks
  under NOISE of the base peak ignored;
- inside the top WINDOW of the base ranking, flavonoid candidates of one formula are
  re-ordered among their own positions by support (base order breaks ties); every other
  position is left as it is.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

TOL = 0.01  # Da
WINDOW = 5
NOISE = 0.05  # peaks below this share of the base peak are not evidence
PROTON = 1.007276
H = 1.007825
PT = Chem.GetPeriodicTable()

# O1 - C2 - C3 - C4 - C4a (aromatic A ring) ... C8a - O1
CORE = Chem.MolFromSmarts("[#8:1]1~[#6:2]~[#6:3]~[#6:4]~c2cccc[c:6]2~1")
# O-glycosidic bond: anomeric ring carbon (next to the ring oxygen) - exocyclic oxygen
GLYCOSIDE = [
    Chem.MolFromSmarts("[C;R:1]1(-[O;X2;!R:2])[O;R][C;R][C;R][C;R][C;R]1"),
    Chem.MolFromSmarts("[C;R:1]1(-[O;X2;!R:2])[O;R][C;R][C;R][C;R]1"),
]
DUMMY = re.compile(r"\[\d*\*\]")


def _mono(atom: Chem.Atom) -> float:
    return PT.GetMostCommonIsotopeMass(atom.GetAtomicNum()) + atom.GetTotalNumHs() * H


def _core(mol: Chem.Mol) -> tuple[int, int, int, int, int] | None:
    """(O1, C2, C3, C4, C4a) of a flavonoid / isoflavonoid core, else None"""
    for match in mol.GetSubstructMatches(CORE):
        o1, c2, c3, c4, c4a = match[0], match[1], match[2], match[3], match[4]
        core = set(match)
        for c in (c2, c3):  # the B ring hangs on C2 (flavonoid) or C3 (isoflavonoid)
            for nb in mol.GetAtomWithIdx(c).GetNeighbors():
                if (
                    nb.GetIdx() not in core
                    and nb.GetIsAromatic()
                    and nb.IsInRingSize(6)
                    and nb.GetSymbol() == "C"
                ):
                    return o1, c2, c3, c4, c4a
    return None


def _split_13(mol: Chem.Mol) -> tuple[float, float] | None:
    """neutral masses of the 1,3A and 1,3B parts, or None when there is no core"""
    core = _core(mol)
    if core is None:
        return None
    o1, c2, c3, c4, c4a = core
    bonds = [mol.GetBondBetweenAtoms(o1, c2), mol.GetBondBetweenAtoms(c3, c4)]
    if any(b is None for b in bonds):
        return None
    frag = Chem.FragmentOnBonds(mol, [b.GetIdx() for b in bonds], addDummies=False)
    parts = Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False)
    side = {a: i for i, p in enumerate(parts) for a in p}
    if side[c4a] == side[c2]:  # the C ring is fused into a bigger ring system
        return None
    a = sum(_mono(mol.GetAtomWithIdx(i)) for i in parts[side[c4a]])
    b = sum(_mono(mol.GetAtomWithIdx(i)) for i in parts[side[c2]])
    return a, b


def _aglycone(mol: Chem.Mol) -> Chem.Mol | None:
    """the molecule with every O-glycosidic sugar removed (the oxygen kept as OH)"""
    core = _core(mol)
    if core is None:
        return None
    cut = set()
    for patt in GLYCOSIDE:
        for match in mol.GetSubstructMatches(patt):
            c, o = match[0], match[1]
            cut.add(mol.GetBondBetweenAtoms(c, o).GetIdx())
    if not cut:
        return None
    for a in mol.GetAtoms():
        a.SetIntProp("orig", a.GetIdx())
    frag = Chem.FragmentOnBonds(mol, sorted(cut), addDummies=True)
    for piece in Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False):
        if any(a.HasProp("orig") and a.GetIntProp("orig") == core[4] for a in piece.GetAtoms()):
            smi = DUMMY.sub("[H]", Chem.MolToSmiles(piece))
            return Chem.MolFromSmiles(smi)
    return None


@lru_cache(maxsize=200_000)
def parts(smiles: str) -> tuple[float, ...] | None:
    """distinct neutral 1,3A / 1,3B part masses of a candidate (with and without sugars)"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    first = _split_13(mol)
    if first is None:
        return None
    out = set(first)
    agl = _aglycone(mol)
    if agl is not None:
        second = _split_13(agl)
        if second is not None:
            out.update(second)
    return tuple(sorted(round(x, 5) for x in out))


@lru_cache(maxsize=200_000)
def formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def ions(part_masses: tuple[float, ...], mode: str) -> np.ndarray:
    sign = 1.0 if str(mode).lower().startswith("pos") else -1.0
    return np.array(
        sorted({m + sign * PROTON + k * H for m in part_masses for k in (-1, 0, 1)}), dtype=float
    )


def support(part_masses: tuple[float, ...], spectra: list[tuple]) -> float:
    """mean over query spectra (mz, intensity, precursor_mz, mode) of matched relative intensity"""
    if not spectra:
        return 0.0
    tot = 0.0
    for mz, it, prec, mode in spectra:
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 0.5)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        it = it / it.max()
        keep = it >= NOISE
        mz, it = mz[keep], it[keep]
        hit = set()
        for x in ions(part_masses, mode):
            hit.update(np.flatnonzero(np.abs(mz - x) <= TOL).tolist())
        tot += float(it[sorted(hit)].sum()) if hit else 0.0
    return tot / len(spectra)


def rerank(cands: list[str], spectra: list[tuple], window: int = WINDOW) -> list[str]:
    """re-order same-formula flavonoid candidates inside the top `window` by RDA support"""
    head = list(cands[:window])
    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(head):
        if parts(smi) is not None:
            groups.setdefault(formula(smi), []).append(i)
    for pos in groups.values():
        if len(pos) < 2:
            continue
        sup = [support(parts(head[i]), spectra) for i in pos]
        if max(sup) <= 0:
            continue
        order = sorted(range(len(pos)), key=lambda j: (-sup[j], j))
        moved = [head[pos[j]] for j in order]
        for i, smi in zip(pos, moved, strict=True):
            head[i] = smi
    return head + list(cands[window:])
