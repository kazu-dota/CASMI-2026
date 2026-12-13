"""履歴のみ、直接一致を保護した首位復元を同じ標本で比較する。"""

import json
import sys
from pathlib import Path

import pandas as pd

from competition.analysis.analog_vote import evaluate_flags
from competition.analysis.replay_promotions import DEST, EXP
from competition.chem import inchikey14
from competition.eval_impl import METRIC
from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.promotion.rules import decisions
from harness.eval.run import load_predictions, load_truth, write_metrics


def restored(label, source, truth_file):
    """照合直後の順位だけで、後続処理が元首位を2位に残した場合を調べる。"""
    folder = DEST / "artifacts" / (label + "_restored")
    trace = json.loads((folder / "trace.json").read_bytes())
    post = folder / "submission.csv"
    base = read_candidates(post.read_bytes())
    flags = decisions(source, base, trace, post.read_bytes())
    truth = load_truth(truth_file)
    correct = {m for m in trace if inchikey14(base[m][0]) == inchikey14(truth[m])}
    return dict(
        promotions=len(trace),
        correct=len(correct),
        history_demotes_correct=sum(flags[m][0] for m in correct),
        protected_demotes_correct=sum(flags[m][1] for m in correct),
        protected_recovers=sum(
            flags[m][1] and inchikey14(base[m][1]) == inchikey14(truth[m]) for m in trace
        ),
    )


def main(art, ext, val):
    scores, report = {}, {}
    for label, source in (("ext", ext), ("val_np", val)):
        folder = DEST / "artifacts" / label
        trace = json.loads((folder / "trace.json").read_bytes())
        replayed = read_candidates((folder / "submission.csv").read_bytes())
        recorded = read_candidates((source / "submission_pre_uniq.csv").read_bytes())
        if replayed.keys() != recorded.keys() or any(
            seq[0] != recorded[m][0] for m, seq in replayed.items()
        ):
            raise ValueError("replayed external promotions differ from recorded rankings")
        base = (
            load_predictions(art / "before.csv")
            if label == "ext"
            else read_candidates((source / "submission.csv").read_bytes())
        )
        truth = art / label / "truth.csv"
        flags = decisions(source, base, trace, (folder / "submission.csv").read_bytes())
        result, comparison = evaluate_flags(label, base, flags, truth, DEST)
        scores.update(result)
        report[label] = dict(history=comparison["single"], protected=comparison["double"])
        if label == "ext":
            origins = pd.read_csv(source / "truth.csv").set_index("molecule_id").source_library
            mask = origins.str.startswith("MULTIPLEX")
            for name, subset in [("multiplex", mask), ("other", ~mask)]:
                ids = origins.index[subset]
                report[label][name] = dict(n=len(ids), swaps=sum(flags[m][1] for m in ids))
        print(label, report[label], flush=True)
    scores[METRIC.name] = scores["ext/double/" + METRIC.name]
    write_metrics(
        EXP,
        METRIC,
        scores[METRIC.name],
        scores,
        "Reused #78 external and #29 NP. single=history, double=protected promotion audit.",
    )
    for label, source in (("ext", ext), ("val_np", val)):
        report[label]["restored"] = restored(label, source, art / label / "truth.csv")
    (DEST / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
