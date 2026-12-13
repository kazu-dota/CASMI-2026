"""#91 順方向に再構成できた2位を、一致した断片の理論質量の数で判別する。"""

import json
import sys
from pathlib import Path

import pandas as pd

from competition.analysis.analog_vote import evaluate_flags
from competition.eval_impl import METRIC
from competition.kaggle.generation.budget import canonical
from competition.kaggle.guarded_fusion.guard import read_candidates
from harness.eval.run import load_predictions, write_metrics

EXP = "91-rebuild-vote"


def flags_for(items, matches, library_max):
    if len(items) < 2 or not library_max < 0.8:
        return False, False
    first, second = map(canonical, items[:2])
    if not first or not second or matches.get(first):
        return False, False
    n = len(set(matches.get(second, [])))
    return n >= 1, n >= 2


def main(art, ext, val):
    dest = Path("experiments") / EXP
    scores, report = {}, {}
    for label, source in (("ext", ext), ("val_np", val)):
        folder = art / label
        data = json.loads((folder / "budget_pool.json").read_text())
        raw = pd.read_parquet(
            source / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"]
        )
        shield = raw.groupby("molecule_id").library_max.max().to_dict()
        base = (
            load_predictions(art / "before.csv")
            if label == "ext"
            else read_candidates((source / "submission.csv").read_bytes())
        )
        if not (data.keys() == shield.keys() == base.keys()):
            raise ValueError("input IDs differ")
        flags = {m: flags_for(v, data[m]["matches"], shield[m]) for m, v in base.items()}
        result, report[label] = evaluate_flags(label, base, flags, folder / "truth.csv", dest)
        scores.update(result)
    scores[METRIC.name] = scores["ext/double/" + METRIC.name]
    write_metrics(
        EXP,
        METRIC,
        scores[METRIC.name],
        scores,
        "Reconstruction vote on #80 external 186 and #29 val_np, reused validation data.",
    )
    (dest / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
