"""#87 の生成失敗を、正解構造を使って事後に切り分ける。推論には使わない。"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolHash

from competition.chem import inchikey14
from competition.eval_impl import METRIC
from competition.kaggle.generation.audit import formula
from competition.kaggle.generation.complements import has_peak, products, read_parts
from competition.kaggle.generation.parents import find_parents
from competition.kaggle.generation.propose import (
    ACYL,
    HYDROLYZE,
    MASS,
    Observation,
    block_index,
    building_blocks,
    cuts,
    proposals,
)


def token(kind, mol, partner=0):
    return kind, Chem.MolToSmiles(mol, isomericSmiles=False), partner


def decompositions(mol):
    """正解を非環状単結合で二分。交換時は元の接続先元素も部品のキーに含める。"""
    pairs = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        parts = Chem.GetMolFrags(cut, asMols=True)
        if len(parts) != 2 or min(p.GetNumHeavyAtoms() for p in parts) < 2:
            continue
        ends = [
            next(x for x in p.GetAtoms() if not x.GetAtomicNum()).GetNeighbors()[0].GetAtomicNum()
            for p in parts
        ]
        a, b = (token("exchange", p, y) for p, y in zip(parts, ends[::-1], strict=True))
        pairs.add(tuple(sorted((a, b))))

    # 加水分解の逆反応で元の結合を再現できる組だけを使う。
    target = token("target", mol)
    for acid, nuc in HYDROLYZE.RunReactants((mol,), maxProducts=0):
        try:
            Chem.SanitizeMol(acid)
            Chem.SanitizeMol(nuc)
        except ValueError:
            continue
        if min(acid.GetNumHeavyAtoms(), nuc.GetNumHeavyAtoms()) < 2:
            continue
        for (product,) in ACYL.RunReactants((acid, nuc), maxProducts=12):
            try:
                Chem.SanitizeMol(product)
            except ValueError:
                continue
            if token("target", product) == target:
                pairs.add((token("acid", acid), token("nuc", nuc)))
                break
    return pairs


def parts_of(smiles):
    if not smiles or "." in smiles:
        return
    mol = Chem.MolFromSmiles(smiles)
    if not mol or Chem.GetFormalCharge(mol) or mol.GetNumHeavyAtoms() > 65:
        return
    for part, mass, atom, partner in cuts(mol):
        yield "exchange", Chem.MolToSmiles(part, isomericSmiles=False), partner, atom, mass
    acids, nucs = building_blocks([(mol, MASS(mol), 0)])
    for kind, parts in (("acid", acids), ("nuc", nucs)):
        for part, mass, _ in parts:
            yield kind, Chem.MolToSmiles(part, isomericSmiles=False), 0, 0, mass


def scan_batch(batch, path):
    rows = ((smi, *part) for smi in batch for part in parts_of(smi))
    parts = pd.DataFrame(rows, columns=["source", "kind", "smiles", "partner", "atom", "mass"])
    parts.to_parquet(path, index=False)
    return path


def catalog(folder, libraries, workers=4):
    """二つのマスク済み集合をまとめて分解し、照合時に集合を再び分ける。"""
    folder.mkdir(exist_ok=True)
    names = sorted(set.union(*libraries))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(scan_batch, names[i : i + 2000], folder / f"{i}.parquet")
            for i in range(0, len(names), 2000)
        ]
        paths = []
        for i, job in enumerate(jobs, 1):
            paths.append(job.result())
            if i % 10 == 0:
                print("catalog", i, "/", len(jobs), flush=True)
    return paths


def by_id(path, column="id"):
    frame = pd.read_csv(path, index_col=column)
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"invalid query IDs: {path}")
    return frame


def targets_and_libraries(base):
    targets, libs = {}, {}
    for label in ("ext", "val_np"):
        folder = base / label
        truth = by_id(folder / "truth.csv")
        targets[label] = {
            mid: decompositions(Chem.MolFromSmiles(sm)) for mid, sm in truth.answer.items()
        }
        frame = pd.read_parquet(folder / "masked.parquet", columns=["normalized_smiles"])
        libs[label] = set(frame.normalized_smiles.dropna())
    wanted = {t for rows in targets.values() for pairs in rows.values() for p in pairs for t in p}
    return targets, libs, wanted


class IgnorePeaks(Observation):
    """ピーク支持だけを外す。通常の親検索と前駆体質量の条件は維持する。"""

    def hit(self, m):
        return True


def skeleton(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)


def check_products(rows, target):
    # 大量の異性体を互変異性体の正規化に渡す前に、元素と結合のつながりで絞る。
    f, graph, key = formula(target), skeleton(target), inchikey14(target)
    if not key:
        raise ValueError("invalid reference")
    return any(
        r["formula"] == f and skeleton(r["smiles"]) == graph and inchikey14(r["smiles"]) == key
        for r in rows
    )


def without_peaks(folder, test):
    train = folder / "masked.parquet"
    parents = find_parents(train, test)
    blocks = block_index(train)
    truth = by_id(folder / "truth.csv").answer
    if set(truth.index) != set(test.molecule_id):
        raise ValueError("unexpected query IDs")
    result = {}
    for mid, frame in test.groupby("molecule_id"):
        local = parents.get(mid, [])
        obs = IgnorePeaks(frame)
        rows = proposals(obs, local, blocks=blocks)
        result[mid] = {
            "parents": [sm for sm, _ in local],
            "mass_ok": 70 < obs.target < 1200 and obs.matches(MASS(Chem.MolFromSmiles(truth[mid]))),
            "count": len(rows),
            "reached": check_products(rows, truth[mid]),
        }
        if len(result) % 50 == 0:
            print(folder.name, len(result), flush=True)
    (folder / "no_peaks.json").write_text(json.dumps(result))


def supported(part, obs):
    kind, sm, _ = part
    return has_peak(obs, kind, MASS(Chem.MolFromSmiles(sm)))


def availability(pairs, index, local, obs):
    """全分解のうち条件が最もよい組を選ぶ。親探索の制約を外した部品の有無のみ。"""
    if not pairs:
        return "no_cut"
    state = "missing_pair"
    for a, b in pairs:
        left, right = index.get(a, set()), index.get(b, set())
        if not left or not right:
            continue
        exchange = a[0] == "exchange"
        if exchange and len(left | right) < 2:
            continue
        x, y = left & local, right & local
        if x and y and (not exchange or len(x | y) > 1):
            return "local_pair"
        if x or y:
            hits = (supported(a, obs), supported(b, obs))
            # 交換は片側、近傍外の酸・求核剤を使う再構成は両側の支持を要求。
            peak_ok = any(hits) if exchange else all(hits)
            if peak_ok:
                state = "anchored_supported"
            elif state != "anchored_supported":
                state = "anchored_unsupported"
        elif state == "missing_pair":
            state = "remote_pair"
    return state


def control_misses(base):
    pred = pd.read_csv(base / "before.csv").sort_values("rank").groupby("id").candidate.agg(list)
    truth = by_id(base / "ext/truth.csv").answer
    if set(pred.index) != set(truth.index):
        raise ValueError("control and external query IDs differ")
    return {mid for mid, sm in truth.items() if not METRIC.rank_of_answer(pred[mid], sm)}


def internal_candidates(folder):
    """#78 の内部5リストの和集合から、既存25件を除く。順位や正解は使わない。"""
    raw = json.loads((folder / "e004_candidate_inputs.json").read_text())
    vt = json.loads((folder / "vt_lists.json").read_text())
    final = by_id(folder / "submission.csv", "molecule_id")

    def canonical(strings):
        return {
            Chem.MolToSmiles(mol, isomericSmiles=False)
            for sm in strings
            if sm and (mol := Chem.MolFromSmiles(sm)) is not None
        }

    out = {}
    for mid, existing in final.smiles.items():
        pool = [
            *(raw["fusion_overflow"].get(mid) or []),
            *(raw["base_tail"].get(mid) or []),
            *((raw["engine2"].get(mid) or {}).get("smiles") or []),
            *((raw["pubchem"].get(mid) or {}).get("pc") or []),
            *((vt.get(mid) or {}).get("smiles") or []),
        ]
        out[mid] = canonical(pool) - canonical(existing.split(";"))
    return out


def reverse_index(files, library, wanted):
    index = defaultdict(set)
    for path in files:
        frame = pd.read_parquet(path, columns=["source", "kind", "smiles", "partner"])
        for src, kind, sm, y in frame.itertuples(index=False, name=None):
            if src in library and (kind, sm, y) in wanted:
                index[kind, sm, y].add(src)
    return index


def diagnose(folder, test, targets, library, files, wanted, internal=None):
    reach = by_id(folder / "reach.csv")
    truth = by_id(folder / "truth.csv").answer
    relaxed = json.loads((folder / "no_peaks.json").read_text())
    if not (set(reach.index) == targets.keys() == relaxed.keys() == set(test.molecule_id)):
        raise ValueError("diagnosis inputs differ")
    if internal is not None and internal.keys() != targets.keys():
        raise ValueError("internal candidate IDs differ")
    index = reverse_index(files, library, wanted)
    parents = {s for row in relaxed.values() for s in row["parents"]}
    fragments, by_source = read_parts(files, library, parents)
    records = []
    for mid, frame in test.groupby("molecule_id"):
        row = relaxed[mid]
        actual = reach.loc[mid]
        obs = Observation(frame)
        anchors = {t: v for s in row["parents"] for t, v in by_source.get(s, {}).items()}
        generated = products(obs, anchors, fragments)
        if row["count"] < actual.n or (actual["any"] and not row["reached"]):
            raise ValueError(f"peak ablation lost original products for {mid}")
        if actual["any"]:
            stage = "generated"
        elif not row["mass_ok"]:
            stage = "mass"
        elif row["reached"]:
            stage = "peak_filter"
        else:
            stage = availability(targets[mid], index, set(row["parents"]), obs)
        records.append(
            dict(
                id=mid,
                stage=stage,
                old=actual.old,
                n=actual.n,
                relaxed=row["count"],
                complement_n=len(generated),
                complement=check_products(generated, truth[mid]),
            )
        )
        if internal is not None:
            common = [r for r in generated if r["smiles"] in internal[mid]]
            records[-1].update(common_n=len(common), common=check_products(common, truth[mid]))
        if len(records) % 50 == 0:
            print(folder.name, "complements", len(records), flush=True)
    result = pd.DataFrame(records).set_index("id")
    result.to_csv(folder / "stages.csv")
    return result


def summarize(frame):
    hits = frame.loc[frame.complement]
    result = {
        "queries": len(frame),
        "products": int(frame.n.sum()),
        "products_without_peak_filter": int(frame.relaxed.sum()),
        "stages": dict(sorted(Counter(frame.stage).items())),
        "complement_products": int(frame.complement_n.sum()),
        "complement_median": float(frame.complement_n.median()),
        "complement_max": int(frame.complement_n.max()),
        "complement_reached": int(frame.complement.sum()),
        "complement_only_vs_87": int((frame.complement & (frame.stage != "generated")).sum()),
        "complement_by_stage": dict(sorted(Counter(hits.stage).items())),
    }
    if len(hits):
        result.update(
            hit_candidates_min=int(hits.complement_n.min()),
            hit_candidates_median=float(hits.complement_n.median()),
            hit_candidates_max=int(hits.complement_n.max()),
        )
    if "common" in frame:
        result.update(
            common_products=int(frame.common_n.sum()),
            common_nonempty=int((frame.common_n > 0).sum()),
            common_max=int(frame.common_n.max()),
            common_reached=int(frame.common.sum()),
            common_hit_candidates=sorted(frame.loc[frame.common, "common_n"].tolist()),
        )
    return result


def write_summary(base, misses):
    ext = by_id(base / "ext/stages.csv")
    val = by_id(base / "val_np/stages.csv")
    report = {
        "ext": summarize(ext),
        "ext_control_misses": summarize(ext.loc[sorted(misses)]),
        "val_np": summarize(val),
        "val_np_both_miss": summarize(val[~val.old & (val.stage != "generated")]),
    }
    (base.parent / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")


def main(base, ext, val):
    tests = {
        "ext": pd.read_parquet(ext / "cv_test.parquet"),
        "val_np": pd.read_parquet(val / "test.parquet"),
    }
    targets, libs, wanted = targets_and_libraries(base)
    files = catalog(base / "catalog", list(libs.values()))
    for label, test in tests.items():
        without_peaks(base / label, test)
    for label, test in tests.items():
        folder = base / label
        internal = internal_candidates(ext) if label == "ext" else None
        diagnose(folder, test, targets[label], libs[label], files, wanted, internal)
    write_summary(base, control_misses(base))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
