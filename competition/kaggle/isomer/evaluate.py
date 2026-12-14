"""順位変更の有無を同一分子で比較し、共通ハーネスの出力を集約する。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from competition.eval_impl import METRIC
from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.isomer.prepare import CACHE, DEST
from harness.eval.run import load_truth, write_metrics
from harness.eval.run import main as evaluate


def assess(dest, label, truth_path, rows, choices):
    truth = load_truth(truth_path)
    if rows.keys() != truth.keys():
        raise ValueError("inconsistent sample IDs")
    summary, scores = {}, {}
    original = None
    for key, predictions in {"base": rows, **choices}.items():
        if predictions.keys() != rows.keys():
            raise ValueError("inconsistent prediction IDs")
        folder = dest / "artifacts" / label / key
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "pred.csv").open("w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["id", "rank", "candidate"])
            for m, items in predictions.items():
                if sorted(items) != sorted(rows[m]):
                    raise ValueError("candidate set changed")
                w.writerows((m, i, sm) for i, sm in enumerate(items, 1))
        evaluate(
            [
                "--pred",
                str(folder / "pred.csv"),
                "--truth",
                str(truth_path),
                "--exp-id",
                folder.relative_to("experiments").as_posix(),
            ]
        )
        result = json.loads((folder / "metrics.json").read_bytes())["scores"]
        scores.update({f"{label}/{key}/{k}": v for k, v in result.items()})
        rr = np.array(
            [1 / (METRIC.rank_of_answer(predictions[m], truth[m]) or np.inf) for m in rows]
        )
        if original is None:
            original = rr
            continue
        delta = rr - original
        rng = np.random.default_rng(int(dest.name.split("-")[0]))
        means = rng.choice(delta, (10000, len(delta))).mean(axis=1)
        summary[key] = dict(
            swaps=sum(rows[m] != predictions[m] for m in rows),
            wins=int(sum(delta > 0)),
            losses=int(sum(delta < 0)),
            delta=float(delta.mean()),
            ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        )
    return scores, summary


def stage(source):
    pre, post = [
        read_candidates((source / f"submission_pre_{name}.csv").read_bytes())
        for name in ("apex_extlib", "uniq")
    ]
    promoted = {m for m, seq in pre.items() if seq[0] != post[m][0]}
    ev = pd.read_parquet(source / "frozen_candidate_evidence.parquet")
    return ev, promoted


def score_delta(evidence):
    x = np.array(list(evidence.values()))
    z = (x - x.mean(axis=2, keepdims=True)) / np.maximum(x.std(axis=2, keepdims=True), 1e-6)
    return (z[:, :, 1] - z[:, :, 0]).mean(axis=0)


def finish(dest, scores, report, name, note):
    scores[METRIC.name] = scores["ext/" + name + "/" + METRIC.name]
    write_metrics(dest.name, METRIC, scores[METRIC.name], scores, note)
    (dest / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def main(art, ext, val):
    scores, report = {}, {}
    base = json.loads((CACHE / "candidates.json").read_bytes())
    for label, source in (("ext", ext), ("val_np", val), ("held", None)):
        held = source is None
        truth = (CACHE if held else art / label) / "truth.csv"
        rows = {m: base[m] for m in load_truth(truth)}
        signals = json.loads((CACHE / ("held.json" if held else "main.json")).read_bytes())
        if not held:
            ev, promoted = stage(source)
            lib = ev.groupby("molecule_id").library_max.max()
        choices = {name: rows.copy() for name in ["raw", "contrast"]}
        for m, seq in rows.items():
            if m not in signals or len(seq) < 2:
                continue
            if not held:
                if m in promoted or not lib[m] < 0.8 or len(seq) < 3:
                    continue
                if len({CalcMolFormula(Chem.MolFromSmiles(s)) for s in seq[:2]}) != 1:
                    continue
            for name, value in zip(choices, score_delta(signals[m]), strict=True):
                if value > (0 if held else 1.5):
                    choices[name][m] = [seq[1], seq[0], *seq[2:]]
        result, report[label] = assess(DEST, label, truth, rows, choices)
        scores.update(result)
    finish(DEST, scores, report, "contrast", "Isomer contrasts. Reused 186/250 and held formulas.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
