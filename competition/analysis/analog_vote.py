"""#89 類縁体の実測スペクトルによる同一分子式の上位2構造の比較。"""

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from competition.eval_impl import METRIC
from competition.kaggle.generation.parents import find_parents
from competition.kaggle.guarded_fusion.guard import read_candidates
from harness.eval.run import load_predictions, load_truth, write_metrics
from harness.eval.run import main as evaluate

EXP = "89-analog-vote"
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=20000)
def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return None
    return FP.GetFingerprint(mol), rdMolDescriptors.CalcMolFormula(mol)


def decisions(items, parents, library_max):
    """対照と本案の順で交換可否を返す。参照の代表は両候補に対して共通。"""
    if len(items) < 2 or not library_max < 0.8:
        return False, False
    first, second = map(describe, items[:2])
    if not first or not second or first[1] != second[1]:
        return False, False
    groups = {}
    for sm, similarity in parents:
        ref = describe(sm)
        if not ref or ref[1] == first[1]:
            continue
        x = DataStructs.TanimotoSimilarity(first[0], ref[0])
        y = DataStructs.TanimotoSimilarity(second[0], ref[0])
        if max(x, y) < 0.4:
            continue
        scores = (similarity * x, similarity * y)
        if ref[1] not in groups or max(scores) > max(groups[ref[1]]):
            groups[ref[1]] = scores
    if len(groups) < 2:
        return False, False
    left, right = zip(*groups.values(), strict=True)
    return max(right) > max(left), sorted(right)[-2] > max(left)


def swap(items, active):
    return [items[1], items[0], *items[2:]] if active else items


def paired(before, after, changed, seed=89):
    delta = np.array([1 / (after[m] or np.inf) - 1 / (r or np.inf) for m, r in before.items()])
    means = np.random.default_rng(seed).choice(delta, (10000, len(delta))).mean(axis=1)
    return dict(
        changed=changed,
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta=float(delta.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def run_group(label, queries, masked, evidence, base, truth_file, dest):
    raw = pd.read_parquet(evidence, columns=["molecule_id", "library_max"])
    shield = raw.groupby("molecule_id").library_max.max().to_dict()
    if not (set(queries.molecule_id) == base.keys() == shield.keys()):
        raise ValueError("unexpected candidate or evidence IDs")
    parents = find_parents(masked, queries)
    flags = {m: decisions(v, parents.get(m, []), shield[m]) for m, v in base.items()}
    return evaluate_flags(label, base, flags, truth_file, dest)


def evaluate_flags(label, base, flags, truth_file, dest):
    if base.keys() != flags.keys():
        raise ValueError("unexpected decision IDs")
    print(label, "single, double", np.sum(list(flags.values()), axis=0), flush=True)
    truth = load_truth(truth_file)
    if truth.keys() != base.keys():
        raise ValueError("unexpected truth IDs")
    scores, comparisons = {}, {}
    for idx, mode in enumerate(("base", "single", "double")):
        rows = {m: swap(v, idx > 0 and flags[m][idx - 1]) for m, v in base.items()}
        path = dest / "artifacts" / label / mode
        path.mkdir(parents=True, exist_ok=True)
        pred = path / "pred.csv"
        with pred.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "rank", "candidate"])
            for m, seq in rows.items():
                writer.writerows((m, i, s) for i, s in enumerate(seq, 1))
        evaluate(
            [
                "--pred",
                str(pred),
                "--truth",
                str(truth_file),
                "--exp-id",
                f"{dest.name}/artifacts/{label}/{mode}",
                "--note",
                dest.name + " " + label,
            ]
        )
        result = json.loads((path / "metrics.json").read_text())["scores"]
        scores.update({f"{label}/{mode}/{k}": v for k, v in result.items()})
        ranks = {m: METRIC.rank_of_answer(rows[m], sm) for m, sm in truth.items()}
        if not idx:
            original = ranks
        else:
            comparisons[mode] = paired(
                original, ranks, sum(rows[m] != base[m] for m in rows), int(dest.name.split("-")[0])
            )
    return scores, comparisons


def main(art, ext, val):
    dest = Path("experiments") / EXP
    scores, report = {}, {}
    for name, source, test in (("ext", ext, "cv_test.parquet"), ("val_np", val, "test.parquet")):
        base = (
            load_predictions(art / "before.csv")
            if name == "ext"
            else read_candidates((source / "submission.csv").read_bytes())
        )
        result, report[name] = run_group(
            name,
            pd.read_parquet(source / test),
            art / name / "masked.parquet",
            source / "frozen_candidate_evidence.parquet",
            base,
            art / name / "truth.csv",
            dest,
        )
        scores.update(result)
    scores[METRIC.name] = scores["ext/double/" + METRIC.name]
    write_metrics(
        EXP,
        METRIC,
        scores[METRIC.name],
        scores,
        "External 186 #80 replay. val_np uses #29, not an independent test.",
    )
    (dest / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
