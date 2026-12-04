"""Issue #61: modification rules mined from matched molecular pairs of the library.

A matched pair is two library molecules that share one side of a single acyclic bond cut
(the "key" fragment) and differ in the other side (the "variable" fragment, at most MAX_VAR
heavy atoms). A rule is a replacement of one variable fragment by another, `b -> b2`, and its
count is the number of distinct key fragments (contexts) in which the pair was seen, so one
scaffold with many analogues counts once. Nothing is learned beyond these counts, and the
threshold MIN_COUNT is fixed before the run.

    rules = mine(smiles_list)                      # {b: sorted [(delta_mass, b2, count)]}
    apply(parent_smiles, needed_delta, rules)      # {inchikey14: smiles} of products

The fragment SMILES carry the attachment point as [*:1]; Chem.molzip joins a key fragment
and a variable fragment through the matching map number.
"""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from multiprocessing import Pool

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMMPA

RDLogger.DisableLog("rdApp.*")

MAX_VAR = 15  # heavy atoms of the variable fragment
MIN_COUNT = 3  # distinct contexts a replacement has to be seen in
GROUP_CAP = 50  # variable fragments kept per key fragment
MASS_TOL = 0.003  # Da, product mass vs the query mass (as in the #43 / #49 channel)

_VAR_SIZE: dict[str, int] = {}


def _heavy(frag: str) -> int:
    n = _VAR_SIZE.get(frag)
    if n is None:
        m = Chem.MolFromSmiles(frag)
        n = 10**6 if m is None else sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
        _VAR_SIZE[frag] = n
    return n


def cuts(smiles: str, max_var: int = MAX_VAR) -> list[tuple[str, str]]:
    """(key, variable) fragment pairs of every single-cut of a molecule, both orientations"""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    out = []
    for _, chains in rdMMPA.FragmentMol(m, maxCuts=1, resultsAsMols=False):
        parts = (chains or "").split(".")
        if len(parts) != 2:
            continue
        for key, var in (parts, parts[::-1]):
            if _heavy(var) <= max_var:
                out.append((key, var))
    return out


def _cuts_chunk(chunk: list[str]) -> list[list[tuple[str, str]]]:
    return [cuts(s) for s in chunk]


def mine(smiles_list: list[str], workers: int = 1, min_count: int = MIN_COUNT) -> dict:
    """{variable fragment: sorted [(delta_mass, replacement, count)]} with count >= min_count"""
    groups: dict[str, set[str]] = defaultdict(set)
    chunks = [smiles_list[i : i + 500] for i in range(0, len(smiles_list), 500)]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.imap(_cuts_chunk, chunks, chunksize=4)
            for res in results:
                for pairs in res:
                    for key, var in pairs:
                        groups[key].add(var)
    else:
        for chunk in chunks:
            for pairs in _cuts_chunk(chunk):
                for key, var in pairs:
                    groups[key].add(var)
    counts: Counter = Counter()
    for vars_ in groups.values():
        if len(vars_) < 2:
            continue
        vs = sorted(vars_)[:GROUP_CAP]
        for a in vs:
            for b in vs:
                if a != b:
                    counts[(a, b)] += 1
    mass: dict[str, float] = {}

    def frag_mass(f: str) -> float:
        if f not in mass:
            mass[f] = Descriptors.ExactMolWt(Chem.MolFromSmiles(f))
        return mass[f]

    rules: dict[str, list] = defaultdict(list)
    for (a, b), n in counts.items():
        if n >= min_count:
            rules[a].append((round(frag_mass(b) - frag_mass(a), 5), b, n))
    return {a: sorted(v) for a, v in rules.items()}


def apply(parent: str, needed: float, rules: dict, tol: float = MASS_TOL) -> dict[str, str]:
    """products of `parent` whose mass change is `needed` (+- tol): {inchikey14: smiles}"""
    out: dict[str, str] = {}
    for key, var in cuts(parent):
        cand = rules.get(var)
        if not cand:
            continue
        deltas = [c[0] for c in cand]
        lo = bisect.bisect_left(deltas, needed - tol)
        hi = bisect.bisect_right(deltas, needed + tol)
        if lo == hi:
            continue
        key_mol = Chem.MolFromSmiles(key)
        for _, var2, _ in cand[lo:hi]:
            try:
                prod = Chem.molzip(key_mol, Chem.MolFromSmiles(var2))
                Chem.SanitizeMol(prod)
                smi = Chem.MolToSmiles(prod)
                ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
            except Exception:  # noqa: BLE001
                continue
            out.setdefault(ik, smi)
    return out
