"""外部186分子で #80 と #87 を分子単位で照合する。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from competition.eval_impl import METRIC
from competition.kaggle.generation.audit import EXP
from competition.kaggle.guarded_fusion.guard import read_candidates
from harness.eval.run import main as evaluate
from harness.eval.run import write_metrics


def compare(cv, control, trial):
    dest = Path("experiments") / EXP
    out = dest / "artifacts"
    out.mkdir(exist_ok=True, parents=True)
    with (cv / "cv_out/truth.csv").open(encoding="utf8") as f:
        truth = {r["molecule_id"]: r["normalized_smiles"] for r in csv.DictReader(f)}
    with (out / "truth.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows(truth.items())
    original = read_candidates((cv / "submission.csv").read_bytes())
    before = read_candidates((control / "submission.csv").read_bytes())
    after = read_candidates((trial / "submission.csv").read_bytes())
    inserted = set(json.loads((trial / "insert87.json").read_text()))
    logs = json.loads((trial / "generation87.json").read_text())
    if not (len(truth) == 186 and truth.keys() == before.keys() == after.keys() == original.keys()):
        raise ValueError("unexpected molecule IDs")
    for mid in truth:
        if original[mid][0] != before[mid][0] or before[mid][0] != after[mid][0]:
            raise ValueError("rank 1 changed")
        extra = set(after[mid]) - set(before[mid])
        if len(extra) != int(mid in inserted) or not extra.issubset(
            logs.get(mid, {}).get("proposed", [])
        ):
            raise ValueError(f"unexpected candidate set {mid}")
    ranks = []
    for label, rows in [("before", before), ("after", after)]:
        pred = out / f"{label}.csv"
        with pred.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "rank", "candidate"])
            for mid, items in rows.items():
                w.writerows((mid, i, s) for i, s in enumerate(items, 1))
        evaluate(
            [
                "--pred",
                str(pred),
                "--truth",
                str(out / "truth.csv"),
                "--exp-id",
                EXP + "/artifacts/" + label,
                "--note",
                f"#78 external replay {label}, n=186, not standard CV; training overlap unknown",
            ]
        )
        ranks.append({m: METRIC.rank_of_answer(rows[m], t) for m, t in truth.items()})
    left, right = ranks
    delta = np.array(
        [(1 / right[m] if right[m] else 0) - (1 / left[m] if left[m] else 0) for m in truth]
    )
    means = np.random.default_rng(87).choice(delta, (10000, len(delta))).mean(axis=1)
    report = dict(
        queries=len(logs),
        errors=sum("error" in x for x in logs.values()),
        generated=sum(x.get("generated", 0) for x in logs.values()),
        proposed=sum(bool(x.get("proposed")) for x in logs.values()),
        inserted=len(inserted),
        changed=sum(before[m] != after[m] for m in truth),
        outside_insertions_changed=sum(before[m] != after[m] for m in truth if m not in inserted),
        recovered=sum(not left[m] and bool(right[m]) for m in truth),
        displaced=sum(bool(left[m]) and not right[m] for m in truth),
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
        ties=int(sum(delta == 0)),
        delta=delta.mean(),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )
    combine_scores(out)
    print(report)
    (dest / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def combine_scores(out, *, budget=False):
    """外部186分子の統合評価だけを主指標にする。"""
    scores = {}
    for label in ("after", "before", "ext", "val_np"):
        raw = json.loads((out / label / "metrics.json").read_text())
        prefix = {"after": "", "before": "control/", "ext": "gen_ext/", "val_np": "gen_val_np/"}[
            label
        ]
        scores.update({prefix + k: v for k, v in raw["scores"].items()})
    note = "External 186 replay, not standard CV. control=#80. gen_* are masked generation only."
    if budget:
        for name in ("internal", "intersection", "evidence"):
            label = "budget_" + name
            raw = json.loads((out / "ext" / label / "metrics.json").read_text())
            if raw["scores"]["n"] != scores["control/n"]:
                raise ValueError("budget control size differs")
            scores.update({label + "/" + k: v for k, v in raw["scores"].items()})
        note += " budget_* replace only the last slot of #80 without neural rescoring."
    write_metrics(EXP, METRIC, scores[METRIC.name], scores, note)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
