"""#78 の正解と予測を照合し、前後の評価と分子単位の差を出す。"""

import csv
import sys
from pathlib import Path

import numpy as np

from competition.eval_impl import METRIC
from competition.kaggle.guarded_fusion.guard import check_fusion, read_candidates
from harness.eval.run import main as evaluate


def compare(base, result, reference=None):
    exp_id = "83-dual-support" if reference is not None else "80-guarded-fusion"
    before = (reference if reference is not None else base / "submission.csv").read_bytes()
    after = result.read_bytes()
    with (base / "cv_out/truth.csv").open(encoding="utf8") as f:
        truth = {r["molecule_id"]: r["normalized_smiles"] for r in csv.DictReader(f)}
    output = Path("experiments") / exp_id / "artifacts"
    output.mkdir(parents=True, exist_ok=True)
    copy = output / "checked.csv"
    copy.write_bytes(after)
    check_fusion(before, copy, False)
    if len(truth) != 186 or truth.keys() != read_candidates(before).keys():
        raise ValueError("unexpected evaluation IDs")
    with (output / "truth.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows(truth.items())

    scores = []
    for label, data in [("before", before), ("after", after)]:
        rows = read_candidates(data)
        pred = output / f"{label}.csv"
        with pred.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "rank", "candidate"])
            for mid, smiles in rows.items():
                writer.writerows((mid, i, s) for i, s in enumerate(smiles, 1))
        evaluate(
            [
                "--pred",
                str(pred),
                "--truth",
                str(output / "truth.csv"),
                "--exp-id",
                exp_id if label == "after" else f"{exp_id}/before",
                "--note",
                f"#78 external 186 paired replay {label}, training overlap unknown",
            ]
        )
        ranks = [METRIC.rank_of_answer(rows[mid], answer) for mid, answer in truth.items()]
        scores.append(np.array([1 / r if r else 0 for r in ranks]))
    delta = scores[1] - scores[0]
    samples = np.random.default_rng(80).choice(delta, (10000, len(delta))).mean(axis=1)
    print("wins/losses/ties", (delta > 0).sum(), (delta < 0).sum(), (delta == 0).sum())
    print("delta, paired bootstrap 95% CI", delta.mean(), np.quantile(samples, [0.025, 0.975]))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
