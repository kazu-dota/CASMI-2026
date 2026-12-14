"""#99 前駆体の局所校正と固定中心を同一の候補順位に適用して比較する。"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from competition.analysis.mass_calibration.holdout import pairs
from competition.analysis.mass_calibration.rules import (
    anchors,
    calibration,
    describe,
    observed,
    ppm,
    rerank,
)
from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.isomer.evaluate import assess, finish, stage
from harness.eval.run import load_predictions, load_truth

DEST = Path("experiments/99-mass-calibration")


def errors(table, truth):
    residuals = defaultdict(list)
    for m, sm in truth.items():
        if not (item := describe(sm)):
            continue
        for ion, (obs, center, _) in table.get(m, {}).items():
            err = ppm(obs, item[1])
            residuals[ion].append([abs(err - 1.5), abs(err - center)])
    return {
        ion: dict(
            n=len(v),
            fixed_median_ppm=float(np.median(v, axis=0)[0]),
            local_median_ppm=float(np.median(v, axis=0)[1]),
        )
        for ion, v in residuals.items()
    }


def independent(art, excluded):
    truth, rows, results, table = {}, {}, defaultdict(dict), {}
    for subset, batch, answers, clean, noisy in pairs(art / "train.parquet", excluded):
        measured = observed(subset)
        for label, ref in [("clean", clean), ("noisy", noisy)]:
            assert not ref.keys() & batch.keys()
            calib = calibration(measured, ref)
            for mode in ("fixed", "local"):
                results[f"{label}_{mode}"].update(rerank(batch, calib, set(), mode == "local"))
            if label == "clean":
                table.update(calib)
        truth.update(answers)
        rows.update(batch)
    path = DEST / "artifacts/pairs/truth.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(truth.items()), columns=["id", "answer"]).to_csv(path, index=False)
    scores, report = assess(DEST, "pairs", path, rows, results)
    report["residuals"] = errors(table, truth)
    return scores, report


def main(art, ext, val, source97):
    other = read_candidates(source97.read_bytes())
    scores, report, excluded = {}, {}, set()
    for label, source in (("ext", ext), ("val_np", val)):
        test_path = "cv_test.parquet" if label == "ext" else "test.parquet"
        queries = pd.read_parquet(source / test_path)
        rows = (
            load_predictions(art / "before.csv")
            if label == "ext"
            else read_candidates((source / "submission.csv").read_bytes())
        )
        ev, promoted = stage(source)
        lib = ev.groupby("molecule_id").library_max.max()
        if set(queries.molecule_id) != rows.keys() or set(lib.index) != rows.keys():
            raise ValueError("inconsistent stage IDs")
        protected = promoted | set(lib[~(lib < 0.8)].index)
        ref = anchors(rows)
        table = calibration(observed(queries), ref)
        predictions = {
            name: rerank(rows, table, protected, name == "local") for name in ("fixed", "local")
        }
        # Use #97 only for a post-hoc breakdown, never to fit the mass calibration.
        if any(sorted(other[m]) != sorted(seq) for m, seq in rows.items()):
            raise ValueError("different candidate lists in #97")
        changed = {m for m in rows if rows[m] != other[m]}
        local = predictions["local"]
        predictions["unchanged_by_97"] = {
            m: (seq if m in changed else local[m]) for m, seq in rows.items()
        }
        truth_path = art / label / "truth.csv"
        truth = load_truth(truth_path)
        excluded.update(describe(sm)[0] for sm in truth.values() if describe(sm))
        result, report[label] = assess(DEST, label, truth_path, rows, predictions)
        report[label]["anchors"] = len(ref)
        report[label]["same_move_as_97"] = sum(local[m] == other[m] for m in changed)
        report[label]["other_move_than_97"] = sum(
            local[m] != rows[m] and local[m] != other[m] for m in changed
        )
        report[label]["residuals"] = errors(table, truth)
        scores.update(result)
    extra, report["pairs"] = independent(art, excluded)
    scores.update(extra)
    finish(DEST, scores, report, "local", "Leave-one-out precursor calibration, #80 and #29.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
