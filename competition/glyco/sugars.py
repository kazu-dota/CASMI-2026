"""Sugar chemistry for Issue #8: recognise O-glycosides, strip them, and glycosylate.

Representatives (InChIKey14 ignores stereochemistry, so Glc/Gal/Man or Rha/Fuc collapse):
  Hex  : hexopyranose (furanose kept with low priority)
  dHex : 6-deoxyhexopyranose
  Pen  : xylopyranose, arabinofuranose, apiofuranose (different skeletons -> different keys)
  HexA : hexuronic acid (pyranose)
Disaccharides are built as outer sugar on the 6-O (primary) or 2-O of the inner sugar;
Rha(1->6)Glc (rutinoside) and Rha(1->2)Glc (neohesperidoside) come first.
The priority order is fixed before any evaluation (review condition) - do not tune it on val.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

# anhydro residue masses (sugar - H2O)
RESIDUE = {"Hex": 162.052824, "dHex": 146.057909, "Pen": 132.042259, "HexA": 176.032088}
ACYL = {"caffeoyl": 162.031694, "coumaroyl": 146.036779}  # look-alikes to exclude


@dataclass(frozen=True)
class SugarTemplate:
    name: str
    kind: str  # Hex / dHex / Pen / HexA
    smiles: str  # [*:1] = glycosidic attachment on the anomeric carbon
    # map numbers of oxygens where an outer sugar may be attached (inner sugar of a disaccharide)
    linkable: tuple[int, ...] = ()


# priority order inside each kind = list order
TEMPLATES: dict[str, list[SugarTemplate]] = {
    "Hex": [
        SugarTemplate("Glcp", "Hex", "[*:1]C1OC(C[OH:6])C(O)C(O)C1[OH:2]", (6, 2)),
        SugarTemplate("Glcf", "Hex", "[*:1]C1OC(C(O)CO)C(O)C1O"),
    ],
    "dHex": [SugarTemplate("Rhap", "dHex", "[*:1]C1OC(C)C(O)C(O)C1[OH:2]", (2,))],
    "Pen": [
        SugarTemplate("Xylp", "Pen", "[*:1]C1OCC(O)C(O)C1[OH:2]", (2,)),
        SugarTemplate("Araf", "Pen", "[*:1]C1OC(CO)C(O)C1O"),
        SugarTemplate("Apif", "Pen", "[*:1]C1OCC(O)(CO)C1O"),
    ],
    "HexA": [SugarTemplate("GlcAp", "HexA", "[*:1]C1OC(C(=O)O)C(O)C(O)C1[OH:2]", (2,))],
}


def _sugar_ring(mol: Chem.Mol, ring: tuple[int, ...]) -> bool:
    """5/6-membered ring with exactly one ring O, sp3 carbons, >= 2 exocyclic O on carbons."""
    if len(ring) not in (5, 6):
        return False
    atoms = [mol.GetAtomWithIdx(i) for i in ring]
    if sum(a.GetSymbol() == "O" for a in atoms) != 1:
        return False
    exo_o = 0
    for a in atoms:
        if a.GetSymbol() == "O":
            continue
        if a.GetSymbol() != "C" or a.GetHybridization() != Chem.HybridizationType.SP3:
            return False
        exo_o += sum(1 for n in a.GetNeighbors() if n.GetSymbol() == "O" and n.GetIdx() not in ring)
    return exo_o >= 2


def glycosidic_bonds(mol: Chem.Mol) -> tuple[list[tuple[int, int]], list[set[int]]]:
    """(anomeric C, exocyclic O) bonds of O-glycosides, and the sugar rings."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if _sugar_ring(mol, r)]
    bonds = []
    for ring in rings:
        for idx in ring:
            a = mol.GetAtomWithIdx(idx)
            if a.GetSymbol() != "C":
                continue
            if not any(n.GetSymbol() == "O" and n.GetIdx() in ring for n in a.GetNeighbors()):
                continue  # not adjacent to the ring oxygen -> not anomeric
            for n in a.GetNeighbors():
                if n.GetSymbol() != "O" or n.GetIdx() in ring:
                    continue
                others = [x for x in n.GetNeighbors() if x.GetIdx() != idx]
                if len(others) == 1 and others[0].GetSymbol() == "C":
                    bonds.append((idx, n.GetIdx()))
    return bonds, rings


@lru_cache(maxsize=100_000)
def aglycone_smiles(smiles: str) -> str | None:
    """Largest non-sugar fragment after cutting every O-glycosidic bond (O stays as OH).

    Returns None when the molecule is not an O-glycoside (no glycosidic bond, or nothing but
    sugars remains).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bonds, rings = glycosidic_bonds(mol)
    if not bonds:
        return None
    sugar_atoms = set().union(*rings)
    rw = Chem.RWMol(mol)
    for c, o in bonds:
        rw.RemoveBond(c, o)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    best = None
    for frag in Chem.GetMolFrags(m, asMols=False, sanitizeFrags=False):
        if sugar_atoms & set(frag):
            continue
        if best is None or len(frag) > len(best):
            best = frag
    if best is None or len(best) < 4:
        return None
    sub = Chem.MolFragmentToSmiles(m, atomsToUse=list(best), canonical=True)
    return sub if Chem.MolFromSmiles(sub) is not None else None


def is_o_glycoside(smiles: str) -> bool:
    return aglycone_smiles(smiles) is not None


def hydroxyl_sites(mol: Chem.Mol) -> list[int]:
    """OH oxygens on carbon, phenolic/enolic (sp2 carbon) first, then aliphatic - fixed rule."""
    arom, aliph = [], []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "O" or a.GetTotalNumHs() != 1 or a.GetDegree() != 1:
            continue
        c = a.GetNeighbors()[0]
        if c.GetSymbol() != "C":
            continue
        if any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c).GetSymbol() == "O"
            for b in c.GetBonds()
        ):
            continue  # carboxylic acid OH
        (
            arom
            if c.GetIsAromatic() or c.GetHybridization() == Chem.HybridizationType.SP2
            else aliph
        ).append(a.GetIdx())
    return arom + aliph


def _attach(mol: Chem.Mol, o_idx: int, frag: Chem.Mol) -> Chem.Mol | None:
    """Bond the oxygen `o_idx` of `mol` to the atom that carries [*:1] in `frag`."""
    dummy = next(a for a in frag.GetAtoms() if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == 1)
    anomeric = dummy.GetNeighbors()[0].GetIdx()
    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    off = mol.GetNumAtoms()
    combo.AddBond(o_idx, anomeric + off, Chem.BondType.SINGLE)
    combo.RemoveAtom(dummy.GetIdx() + off)
    out = combo.GetMol()
    for a in out.GetAtoms():
        a.SetAtomMapNum(0)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return out


@cache
def _frag(smiles: str) -> Chem.Mol:
    return Chem.MolFromSmiles(smiles)


def disaccharides(inner_kind: str, outer_kind: str) -> list[str]:
    """Fragment SMILES ([*:1] on the inner anomeric C) for outer->inner disaccharides."""
    out = []
    for inner in TEMPLATES[inner_kind]:
        im = _frag(inner.smiles)
        for link in inner.linkable:
            o_idx = next(a.GetIdx() for a in im.GetAtoms() if a.GetAtomMapNum() == link)
            for outer in TEMPLATES[outer_kind]:
                rw = Chem.RWMol(im)
                rw.GetAtomWithIdx(o_idx).SetAtomMapNum(0)
                prod = _attach_keep_dummy(rw.GetMol(), o_idx, _frag(outer.smiles))
                if prod:
                    out.append(prod)
    # rutinoside (1->6) and neohesperidoside (1->2) first: Hex inner + dHex outer already
    # come out in that order (link 6 before 2) - documented, not re-sorted.
    return out


def _attach_keep_dummy(inner: Chem.Mol, o_idx: int, outer: Chem.Mol) -> str | None:
    """Attach `outer` to oxygen `o_idx` of `inner` while keeping inner's own [*:1]."""
    od = next(a for a in outer.GetAtoms() if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == 1)
    anomeric = od.GetNeighbors()[0].GetIdx()
    combo = Chem.RWMol(Chem.CombineMols(inner, outer))
    off = inner.GetNumAtoms()
    combo.AddBond(o_idx, anomeric + off, Chem.BondType.SINGLE)
    combo.RemoveAtom(od.GetIdx() + off)
    m = combo.GetMol()
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0:
            a.SetAtomMapNum(0)
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def glycosylate(
    parent_smiles: str, kinds: tuple[str, ...], target_mass: float, ppm: float, cap: int
) -> list[str]:
    """Attach the sugars `kinds` (1-3 residues) to the parent's OH groups.

    Order (fixed): for 1 sugar, templates x sites; for 2 sugars, disaccharides on each site
    first, then the two sugars on two different sites; for 3 sugars, a disaccharide plus a
    monosaccharide on another site. Products outside `ppm` of `target_mass` are dropped.
    """
    mol = Chem.MolFromSmiles(parent_smiles)
    if mol is None:
        return []
    sites = hydroxyl_sites(mol)
    seen: set[str] = set()
    out: list[str] = []

    def add(m: Chem.Mol | None) -> bool:
        if m is None:
            return False
        smi = Chem.MolToSmiles(m)
        if smi in seen:
            return False
        if abs(ExactMolWt(m) - target_mass) > target_mass * ppm * 1e-6:
            return False
        seen.add(smi)
        out.append(smi)
        return len(out) >= cap

    def frags(kind: str) -> list[str]:
        return [t.smiles for t in TEMPLATES[kind]]

    if len(kinds) == 1:
        for f in frags(kinds[0]):
            for s in sites:
                if add(_attach(mol, s, _frag(f))):
                    return out
    elif len(kinds) == 2:
        a, b = kinds
        pairs = [(a, b)] if a == b else [(a, b), (b, a)]
        di = [d for inner, outer in pairs for d in disaccharides(inner, outer)]
        for d in di:
            for s in sites:
                if add(_attach(mol, s, _frag(d))):
                    return out
        for fa in frags(a)[:1]:
            for fb in frags(b)[:1]:
                for i, s1 in enumerate(sites):
                    m1 = _attach(mol, s1, _frag(fa))
                    if m1 is None:
                        continue
                    for s2 in sites[i + 1 :] if a == b else sites:
                        if s2 == s1:
                            continue
                        if add(_attach(m1, s2, _frag(fb))):
                            return out
    elif len(kinds) == 3:
        a, b, c = kinds
        for (x, y), z in (((a, b), c), ((a, c), b), ((b, c), a)):
            for d in disaccharides(x, y)[:2]:
                for s1 in sites:
                    m1 = _attach(mol, s1, _frag(d))
                    if m1 is None:
                        continue
                    for s2 in sites:
                        if s2 != s1 and add(_attach(m1, s2, _frag(frags(z)[0]))):
                            return out
    return out
