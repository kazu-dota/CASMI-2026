"""#87 最大2件の追加候補と、25位だけを交換した場合の損益を測る。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from competition.chem import inchikey14, inchikey14_many
from competition.eval_impl import METRIC
from competition.kaggle.generation.audit import EXP
from competition.kaggle.generation.budget import blind_choices, collect, external_choices
from competition.kaggle.generation.compare import combine_scores
from competition.kaggle.generation.diagnose import catalog
from harness.eval.run import load_predictions, load_truth
from harness.eval.run import main as evaluate


def replace_tail(existing, extra):
    """追加採点前のストレステスト。先頭24件を固定し、最初の新規構造を入れる。"""
    return existing[:24] + extra[:1] if extra else existing


def measure(subset, truth):
    ranks = {mid: METRIC.rank_of_answer(subset[mid], target) for mid, target in truth.items()}
    return {
        "nonempty": sum(bool(seq) for seq in subset.values()),
        "proposals": sum(map(len, subset.values())),
        "first": sum(r == 1 for r in ranks.values()),
        "second": sum(r == 2 for r in ranks.values()),
    }


def external(base, evidence):
    folder = base / "ext"
    records = json.loads((folder / "budget_pool.json").read_text())
    existing = load_predictions(base / "before.csv")
    info = pd.read_parquet(evidence, columns=["molecule_id", "library_max"])
    shield = info.groupby("molecule_id").library_max.max().to_dict()
    if not (existing.keys() == records.keys() == shield.keys()):
        raise ValueError("candidate and library IDs differ")
    choices = {
        mid: external_choices(row, existing[mid], shield[mid]) for mid, row in records.items()
    }
    (folder / "budget_choices.json").write_text(json.dumps(choices))
    truth = load_truth(folder / "truth.csv")
    if existing.keys() != truth.keys():
        raise ValueError("validation IDs differ")
    before = {m: METRIC.rank_of_answer(existing[m], s) for m, s in truth.items()}
    (folder / "budget_misses.json").write_text(
        json.dumps([m for m, rank in before.items() if not rank])
    )
    report = {}
    for name in ("internal", "intersection", "evidence"):
        extra = {m: row[name] for m, row in choices.items()}
        final = {m: replace_tail(existing[m], extra[m]) for m in truth}
        pred = folder / f"budget_{name}.csv"
        with pred.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "rank", "candidate"])
            for m, seq in final.items():
                w.writerows((m, i, sm) for i, sm in enumerate(seq, 1))
        evaluate(
            [
                "--pred",
                str(pred),
                "--truth",
                str(folder / "truth.csv"),
                "--exp-id",
                f"{EXP}/artifacts/ext/budget_{name}",
                "--note",
                f"External 186 fixed first 24, no model rescore, {name}",
            ]
        )
        after = {m: METRIC.rank_of_answer(final[m], s) for m, s in truth.items()}
        if any(before[m] and before[m] < 25 and before[m] != after[m] for m in truth):
            raise ValueError("protected ranks changed")
        stats = measure(extra, truth)
        stats.update(
            recovered=sum(not before[m] and bool(after[m]) for m in truth),
            displaced=sum(bool(before[m]) and not after[m] for m in truth),
        )
        report[name] = stats
    (folder / "budget_results.json").write_text(json.dumps(report, indent=2))
    return report


def blind(folder):
    records = json.loads((folder / "budget_pool.json").read_text())
    choices = {mid: blind_choices(mid, row["matches"]) for mid, row in records.items()}
    truth = load_truth(folder / "truth.csv")
    if truth.keys() != records.keys():
        raise ValueError("validation IDs differ")
    rows = {
        name: measure({m: row[name] for m, row in choices.items()}, truth)
        for name in ("hash", "evidence")
    }
    # ハッシュの一例だけに依存せず、構造キーから均等に2件選ぶときの期待値も求める。
    smiles = sorted({sm for row in records.values() for sm in row["matches"]})
    keys = dict(zip(smiles, inchikey14_many(smiles, workers=4), strict=True))
    stats = []
    for mid, target in truth.items():
        available = {keys[sm] for sm in records[mid]["matches"]} - {None}
        possible = inchikey14(target) in available
        expected = min(1, 2 / len(available)) if possible else 0.0
        actual = bool(METRIC.rank_of_answer(choices[mid]["evidence"], target))
        stats.append((mid, possible, expected, actual))
    counts = pd.DataFrame(stats, columns=["id", "possible", "expected", "actual"]).set_index("id")
    rows["all"] = selection_detail(counts)
    if folder.name == "val_np":
        stage = pd.read_csv(folder / "reach.csv", index_col="id")
        if not stage.index.is_unique or set(stage.index) != set(counts.index):
            raise ValueError("reach and selection IDs differ")
        subset = stage[~stage.old & ~stage["any"]]
        rows["both_miss"] = selection_detail(counts.loc[subset.index])
    (folder / "budget_blind.json").write_text(json.dumps(rows))
    return rows


def selection_detail(counts):
    """分子単位の再標本化で、一様抽出の期待値に対する到達数の差を測る。"""
    diff = counts.actual.astype(float) - counts.expected
    samples = np.random.default_rng(87).choice(diff.to_numpy(), (10000, len(diff))).sum(axis=1)
    return dict(
        queries=len(counts),
        reachable=int(counts.possible.sum()),
        selected=int(counts.actual.sum()),
        expected_uniform=float(counts.expected.sum()),
        gain_ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def write_report(base):
    choices = json.loads((base / "ext/budget_choices.json").read_text())
    missing = set(json.loads((base / "ext/budget_misses.json").read_text()))
    truth = load_truth(base / "ext/truth.csv")
    recovered = {
        name: {m for m in missing if METRIC.rank_of_answer(choices[m][name], truth[m])}
        for name in ("intersection", "evidence")
    }
    report = {
        "external_slots": json.loads((base / "ext/budget_results.json").read_text()),
        "external_comparison": {
            "changed_sets": sum(
                set(item["intersection"]) != set(item["evidence"]) for item in choices.values()
            ),
            "misses": len(missing),
            "reached_by_both": len(recovered["intersection"] & recovered["evidence"]),
            "reached_by_either": len(recovered["intersection"] | recovered["evidence"]),
        },
        "blind": {
            label: json.loads((base / label / "budget_blind.json").read_text())
            for label in ("ext", "val_np")
        },
    }
    (base.parent / "budget.json").write_text(json.dumps(report, indent=2) + "\n")
    combine_scores(base, budget=True)


def main(base, ext, val):
    """audit と compare で作成したマスク済み参照、#80 の予測を使用する。"""
    sets = {"ext": (ext, "cv_test.parquet"), "val_np": (val, "test.parquet")}
    libraries = [
        set(
            pd.read_parquet(
                base / label / "masked.parquet", columns=["normalized_smiles"]
            ).normalized_smiles.dropna()
        )
        for label in sets
    ]
    files = catalog(base / "catalog", libraries)
    for label, (source, name) in sets.items():
        collect(base / label, source, pd.read_parquet(source / name), files)
        blind(base / label)
    external(base, ext / "frozen_candidate_evidence.parquet")
    write_report(base)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
