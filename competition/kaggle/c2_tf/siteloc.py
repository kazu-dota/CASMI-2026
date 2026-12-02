"""Modification-site localisation from a parent's library spectrum (Issue #35).

A one-step derivative C = t(P) of a library structure P differs from P by a mass delta at one site. Fragments of P
that contain the site appear shifted by delta in C's spectrum; fragments without it appear at the same m/z. So the
query spectrum, compared peak by peak with P's library spectrum, says which atoms of P carry the modification:
  1. annotate each peak of P's spectrum with the fragments of P (one or two bond cleavages) that explain its m/z;
  2. look up the query at m and at m + delta;
  3. a site S agrees with a peak when the query shows it shifted and the peak's fragments contain S, or shows it
     unshifted and they do not. Score(S) = sum over peaks of (query intensity) * agreement.
Nothing is learned. Positional isomers of the same (P, t) share mass and formula; this score is what tells them apart.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

H = 1.00782503207
E = 0.00054858
NA = 22.98976928

_SUGAR_OH = "[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]"
_ESTER = "[#6:1][OX2:2]C(=O)"
# Issue #49: removals of the conjugates the table adds, and other common natural-product steps.
EXTRA_TRANSFORMS = [
    ("de_pentose", "[#6:1][OX2:2][CH1]1[OX2][CH2]" + _SUGAR_OH + ">>[#6:1][O:2]", "removed"),
    ("de_glucuronide", "[#6:1][OX2:2][CH1]1[OX2][CH1](C(=O)[OX2H1])" + _SUGAR_OH + ">>[#6:1][O:2]", "removed"),
    ("de_acetyl", _ESTER + "[CH3]>>[#6:1][O:2]", "removed"),
    ("de_malonyl", _ESTER + "[CH2]C(=O)[OX2H1]>>[#6:1][O:2]", "removed"),
    ("de_galloyl", _ESTER + "c1cc([OX2H1])c([OX2H1])c([OX2H1])c1>>[#6:1][O:2]", "removed"),
    ("de_coumaroyl", _ESTER + "[CH]=[CH]c1ccc([OX2H1])cc1>>[#6:1][O:2]", "removed"),
    ("de_caffeoyl", _ESTER + "[CH]=[CH]c1ccc([OX2H1])c([OX2H1])c1>>[#6:1][O:2]", "removed"),
    ("de_feruloyl", _ESTER + "[CH]=[CH]c1ccc([OX2H1])c(O[CH3])c1>>[#6:1][O:2]", "removed"),
    ("O_feruloyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1", "map"),
    ("de_sulfate", "[#6:1][OX2:2]S(=O)(=O)[OX2H1,OX1-]>>[#6:1][O:2]", "removed"),
    ("de_O_prenyl", "[c:1][OX2:2][CH2][CH]=C([CH3])[CH3]>>[c:1][O:2]", "removed"),
    ("de_C_prenyl", "[c:1][CH2][CH]=C([CH3])[CH3]>>[c:1]", "removed"),
    ("de_ar_methoxyl", "[c:1][OX2][CH3]>>[c:1]", "removed"),
    ("C_hexose", "[cH:1]>>[c:1]C1OC(CO)C(O)C(O)C1O", "map"),
    ("de_C_hexose", "[c:1][CH1]1[OX2][CH1]([CH2][OX2H1])" + _SUGAR_OH + ">>[c:1]", "removed"),
    ("methylenedioxy", "[c:1]([OX2H1:3]):[c:2][OX2H1:4]>>[c:1]1:[c:2][O:4]C[O:3]1", "map"),
    ("de_methylenedioxy", "[c:1]1:[c:2][OX2:4][CH2][OX2:3]1>>[c:1]([O:3]):[c:2][O:4]", "map"),
    ("decarboxyl", "[#6:1]C(=O)[OX2H1]>>[#6:1]", "removed"),
    ("dehydration", "[CX4;!H0:1]-[CX4:2][OX2H1]>>[C:1]=[C:2]", "map"),
    ("hydration", "[C:1]=[C:2]>>[C:1][C:2]O", "map"),
    ("epoxidation", "[C:1]=[C:2]>>[C:1]1[C:2]O1", "map"),
    ("ketone_reduction", "[#6:3][CX3;!$(C[O,N,S]):1](=[OX1:2])[#6:4]>>[#6:3][C:1]([#6:4])[O:2]", "map"),
]

# (name, reaction SMARTS, site) - site "map" = the reactant atom(s) with map number 1/2, "removed" = the atoms the
# reaction deletes. Sugars are written once: InChIKey14 ignores stereochemistry.
TRANSFORMS = [
    ("O_methyl", "[OX2H1;$(O[#6]):1]>>[O:1]C", "map"),
    ("N_methyl", "[NX3;H1,H2;!$(N[C,S]=[O,S,N]);!$(N-a):1]>>[N:1]C", "map"),
    ("O_demethyl", "[#6:2][OX2:1][CH3]>>[#6:2][O:1]", "removed"),
    ("N_demethyl", "[#7:1][CH3]>>[#7:1]", "removed"),
    ("ar_hydroxyl", "[cH:1]>>[c:1]O", "map"),
    ("al_hydroxyl", "[CX4;!H0;!$(C[O,N,S]):1]>>[C:1]O", "map"),
    ("dehydroxyl", "[#6:1][OX2H1]>>[#6:1]", "removed"),
    ("ar_methoxyl", "[cH:1]>>[c:1]OC", "map"),
    ("O_hexose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(CO)C(O)C(O)C1O", "map"),
    ("O_deoxyhexose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(C)C(O)C(O)C1O", "map"),
    ("O_pentose", "[OX2H1;$(O[#6]):1]>>[O:1]C1OCC(O)C(O)C1O", "map"),
    ("O_glucuronide", "[OX2H1;$(O[#6]):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O", "map"),
    ("O_acetyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(C)=O", "map"),
    ("O_sulfate", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]S(=O)(=O)O", "map"),
    ("O_prenyl", "[OX2H1;$(Oc):1]>>[O:1]CC=C(C)C", "map"),
    ("C_prenyl", "[cH:1]>>[c:1]CC=C(C)C", "map"),
    ("O_malonyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)CC(=O)O", "map"),
    ("O_galloyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1", "map"),
    ("O_coumaroyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1", "map"),
    ("O_caffeoyl", "[OX2H1;$(O[#6]);!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1", "map"),
    ("hydrogenation", "[C:1]=[C:2]>>[C:1][C:2]", "map"),
    ("dehydrogenation", "[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]", "map"),
    ("alcohol_oxidation", "[CX4;H1,H2:1][OX2H1:2]>>[C:1]=[O:2]", "map"),
    (
        "de_hexose",
        "[#6:1][OX2:2][CH1]1[OX2][CH1]([CH2][OX2H1])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]>>[#6:1][O:2]",
        "removed",
    ),
    ("de_deoxyhexose", "[#6:1][OX2:2][CH1]1[OX2][CH1]([CH3])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]>>[#6:1][O:2]", "removed"),
] + EXTRA_TRANSFORMS
_RXN = [(n, AllChem.ReactionFromSmarts(s), site) for n, s, site in TRANSFORMS]


def mono_mass(smiles: str) -> float | None:
    m = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(m) if m is not None else None


def mol_formula(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""


def derivatives(parent: Chem.Mol, keyfn, max_products: int = 200, only: set | None = None) -> dict:
    """-> {transform: {key: {"smiles": str, "sites": [frozenset(parent atom idx)], "delta": float}}}"""
    out = {}
    pm = Descriptors.ExactMolWt(parent)
    n = parent.GetNumAtoms()
    for name, rxn, mode in _RXN:
        if only is not None and name not in only:
            continue
        try:
            prods = rxn.RunReactants((parent,), maxProducts=max_products)
        except Exception:  # noqa: BLE001
            continue
        grp = {}
        for (p,) in prods:
            kept, mapped = set(), set()
            for a in p.GetAtoms():
                if a.HasProp("react_atom_idx"):
                    kept.add(a.GetIntProp("react_atom_idx"))
                    if a.HasProp("old_mapno") and a.GetIntProp("old_mapno") in (1, 2):
                        mapped.add(a.GetIntProp("react_atom_idx"))
            site = frozenset(set(range(n)) - kept) if mode == "removed" else frozenset(mapped)
            if not site:
                continue
            try:
                p = Chem.RWMol(p)
                Chem.SanitizeMol(p)
                smi = Chem.MolToSmiles(p)
            except Exception:  # noqa: BLE001
                continue
            k = keyfn(smi)
            if not k:
                continue
            e = grp.setdefault(k, {"smiles": smi, "sites": [], "delta": None})
            if site not in e["sites"]:
                e["sites"].append(site)
            if e["delta"] is None:
                m = Chem.MolFromSmiles(smi)
                e["delta"] = Descriptors.ExactMolWt(m) - pm if m is not None else None
        if grp:
            out[name] = grp
    return out


PROBES = [
    "COc1cc(CC=CC(O)CO)ccc1O",
    "CNc1ccccc1CC(C)O",
    "CN(C)CCO",
    "CNCCO",
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
    "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
    # Issue #49
    "OC1COC(Oc2ccccc2)C(O)C1O",
    "OC(=O)C1OC(Oc2ccccc2)C(O)C(O)C1O",
    "CC(=O)OCC1CCCC1",
    "OC(=O)CC(=O)Oc1ccccc1",
    "Oc1cc(C(=O)OC2CCCCC2)cc(O)c1O",
    "Oc1ccc(C=CC(=O)OC2CCCCC2)cc1",
    "Oc1ccc(C=CC(=O)OC2CCCCC2)cc1O",
    "COc1cc(C=CC(=O)OC2CCCCC2)ccc1O",
    "OS(=O)(=O)Oc1ccccc1",
    "CC(C)=CCOc1ccccc1",
    "CC(C)=CCc1ccc(O)cc1",
    "OCC1OC(c2ccc(O)cc2)C(O)C(O)C1O",
    "Oc1ccccc1O",
    "c1ccc2OCOc2c1",
    "OC(=O)c1ccccc1",
    "CC(=O)CC",
]


def transform_deltas() -> dict[str, float]:
    """Monoisotopic mass change of every transform, measured on probe molecules."""
    out = {}
    for s in PROBES:
        for name, grp in derivatives(Chem.MolFromSmiles(s), lambda x: x).items():
            for e in grp.values():
                if e["delta"] is not None:
                    out.setdefault(name, round(e["delta"], 5))
    missing = [n for n, _, _ in TRANSFORMS if n not in out]
    assert not missing, missing
    return out


def fragments(parent: Chem.Mol, max_cuts: int = 2) -> list[tuple[frozenset, float, float]]:
    """Fragments from one or two heavy-atom bond cleavages -> [(atom set, neutral mass with original H, weight)]."""
    n = parent.GetNumAtoms()
    am = np.array([_iso(a) + a.GetTotalNumHs() * H for a in parent.GetAtoms()], dtype=np.float64)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in parent.GetBonds()]
    adj = [[] for _ in range(n)]
    for bi, (u, v) in enumerate(bonds):
        adj[u].append((v, bi))
        adj[v].append((u, bi))

    def comps(cut: set) -> list[frozenset]:
        seen = [False] * n
        res = []
        for s in range(n):
            if seen[s]:
                continue
            st, cur = [s], []
            seen[s] = True
            while st:
                x = st.pop()
                cur.append(x)
                for y, bi in adj[x]:
                    if bi not in cut and not seen[y]:
                        seen[y] = True
                        st.append(y)
            res.append(frozenset(cur))
        return res

    found = {}
    nb = len(bonds)
    for i in range(nb):
        for c in comps({i}):
            if len(c) < n:
                found.setdefault(c, 1.0)
    if max_cuts >= 2 and nb <= 90:
        for i in range(nb):
            for j in range(i + 1, nb):
                for c in comps({i, j}):
                    if len(c) < n and c not in found:
                        found[c] = 0.5
    return [(c, float(am[list(c)].sum()), w) for c, w in found.items() if len(c) >= 2]


_MONO = {}


def _iso(atom: Chem.Atom) -> float:
    s = atom.GetSymbol()
    if s not in _MONO:
        _MONO[s] = Chem.GetPeriodicTable().GetMostCommonIsotopeMass(s)
    return _MONO[s]


def ion_mzs(mass: float, mode: str, sodium: bool) -> list[float]:
    if mode.startswith("pos") or mode == "+":
        out = [mass + j * H - E for j in (-2, -1, 0, 1, 2)]
        if sodium:
            out += [mass + NA - E + j * H for j in (-2, -1, 0)]
        return out
    return [mass + j * H + E for j in (-3, -2, -1, 0, 1)]


def annotate(frags, peaks_mz, mode: str, sodium: bool, tol: float = 0.012) -> list[list[tuple[frozenset, float]]]:
    """-> per peak, the fragments whose ion m/z is within tol."""
    rows = []
    for c, m, w in frags:
        for z in ion_mzs(m, mode, sodium):
            rows.append((z, c, w))
    rows.sort(key=lambda r: r[0])
    zs = np.array([r[0] for r in rows]) if rows else np.zeros(0)
    out = []
    for mz in peaks_mz:
        a, b = np.searchsorted(zs, mz - tol), np.searchsorted(zs, mz + tol, "right")
        d = {}
        for k in range(a, b):
            c, w = rows[k][1], rows[k][2]
            d[c] = max(d.get(c, 0.0), w)
        out.append(list(d.items()))
    return out


def consensus(spectra, prec: float, bin_w: float = 0.01, top: int = 60):
    """spectra: [(mz[], intensity[])] -> (mz[], sqrt weight[] unit norm) of peaks below the precursor."""
    acc = {}
    for mz, it in spectra:
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 1.5)
        if not ok.any():
            continue
        mz, it = mz[ok], np.sqrt(it[ok] / it[ok].max())
        for b, v in zip(np.round(mz / bin_w).astype(np.int64), it, strict=True):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc))
    v = np.array([acc[x] for x in b])
    keep = np.sort(np.argsort(-v)[:top])
    b, v = b[keep], v[keep]
    return b * bin_w, v / np.linalg.norm(v)


def lookup(q, mz: float, tol: float) -> float:
    qm, qw = q
    a, b = np.searchsorted(qm, mz - tol), np.searchsorted(qm, mz + tol, "right")
    return float(qw[a:b].max()) if b > a else 0.0


def site_scores(parent_spec, query_spec, ann, delta: float, sites: list[frozenset], tol: float = 0.015):
    """-> (score per site, number of informative peaks). parent_spec / query_spec: consensus(); ann: annotate()."""
    pm, pw = parent_spec
    sc = np.zeros(len(sites))
    n_inf = 0
    for i, mz in enumerate(pm):
        if not ann[i]:
            continue
        u = lookup(query_spec, mz, tol)
        s = lookup(query_spec, mz + delta, tol)
        if u == 0.0 and s == 0.0:
            continue
        tot = sum(w for _, w in ann[i])
        ps = np.array([sum(w for c, w in ann[i] if c & st) / tot for st in sites])
        agree = (s * ps + u * (1.0 - ps)) / (s + u)
        sc += pw[i] * max(s, u) * agree
        if ps.max() - ps.min() > 1e-9:
            n_inf += 1
    return sc, n_inf
