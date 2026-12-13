"""#87 の部品検索で、追加採点を最大2候補に制限する診断。正解は読み込まない。"""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from math import fsum

import pandas as pd
from rdkit import Chem

from competition.chem import inchikey14
from competition.kaggle.generation.complements import assemblies, read_parts
from competition.kaggle.generation.parents import find_parents
from competition.kaggle.generation.propose import HYDROGEN, MASS, WATER, Observation


def canonical(sm):
    mol = Chem.MolFromSmiles(sm) if sm else None
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol else None


def source_order(raw, vt, mid):
    """#78 と同じ順に5経路から1個ずつ取り出す。"""
    sources = (
        raw["fusion_overflow"].get(mid) or [],
        (raw["engine2"].get(mid) or {}).get("smiles") or [],
        raw["base_tail"].get(mid) or [],
        (raw["pubchem"].get(mid) or {}).get("pc") or [],
        (vt.get(mid) or {}).get("smiles") or [],
    )
    return list(
        dict.fromkeys(s for row in zip_longest(*sources) for x in row if (s := canonical(x)))
    )


def supported_masses(obs, kind, mol):
    m = MASS(mol)
    ions = (m + HYDROGEN, m - HYDROGEN) if kind == "exchange" else (m, m - WATER)
    return {round(ion * 1000) for ion in ions if obs.hit(ion)}


def evidence(obs, anchors, fragments, pool):
    matches = defaultdict(set)
    for sm, _, kind, a, b in assemblies(obs, anchors, fragments):
        if sm in pool:
            matches[sm].update(supported_masses(obs, kind, a))
            matches[sm].update(supported_masses(obs, kind, b))
    return {sm: sorted(masses) for sm, masses in matches.items()}


def prioritize(matches, order):
    """一致する理論質量1つの重みを、それを説明できる候補数で割る。"""
    freq = Counter(m for ions in matches.values() for m in set(ions))
    rank = {s: i for i, s in enumerate(order)}

    def priority(sm):
        score = fsum(1 / freq[m] for m in set(matches[sm]))
        return -score, rank.get(sm, len(rank)), sm

    return sorted(matches, key=priority)


def distinct_two(pool, known):
    """既存25件と新規2件の互変異性体重複を避ける。"""
    seen = set(known)
    out = []
    for sm in pool:
        k = inchikey14(sm)
        if k and k not in seen:
            out.append(sm)
            seen.add(k)
            if len(out) == 2:
                break
    return out


def external_choices(row, existing, library_max):
    """全方式で同一の保護条件を適用する。"""
    order, matches = row["order"], row["matches"]
    common = {s: matches[s] for s in order if s in matches}
    eligible = len(existing) >= 3 and library_max < 0.80
    known = {inchikey14(s) for s in existing} if eligible else set()
    pools = {"internal": order, "intersection": list(common), "evidence": prioritize(common, order)}
    return {k: distinct_two(v, known) if eligible else [] for k, v in pools.items()}


def blind_choices(mid, matches):
    """元の25件と内部候補を区別せず、並び順の情報を消した構造選択の対照。"""
    order = sorted(matches, key=lambda s: hashlib.sha256(f"87/{mid}/{s}".encode()).digest())
    return {
        "hash": distinct_two(order, set()),
        "evidence": distinct_two(prioritize(matches, order), set()),
    }


def collect(folder, source, test, files):
    """保存済みの候補と再生成された構造の共通部分を列挙する。"""
    masked = folder / "masked.parquet"
    parents = find_parents(masked, test)
    library = set(pd.read_parquet(masked, columns=["normalized_smiles"]).normalized_smiles.dropna())
    names = {sm for seq in parents.values() for sm, _ in seq}
    fragments, local = read_parts(files, library, names)
    raw = json.loads((source / "e004_candidate_inputs.json").read_text())
    vt = json.loads((source / "vt_lists.json").read_text())
    final = pd.read_csv(source / "submission.csv", index_col="molecule_id")
    if not final.index.is_unique or set(final.index) != set(test.molecule_id):
        raise ValueError("query IDs differ")
    output = {}
    for mid, frame in test.groupby("molecule_id"):
        base = {canonical(s) for s in final.loc[mid, "smiles"].split(";")}
        order = [s for s in source_order(raw, vt, mid) if s not in base]
        anchors = {t: v for s, _ in parents.get(mid, []) for t, v in local.get(s, {}).items()}
        matches = evidence(Observation(frame), anchors, fragments, base.union(order))
        output[mid] = dict(order=order, matches=matches)
        if len(output) % 50 == 0:
            print(folder.name, len(output), flush=True)
    (folder / "budget_pool.json").write_text(json.dumps(output, sort_keys=True))
