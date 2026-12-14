"""二つの信号を別々に評価し、併用時の勝敗と入れ替え数を集計する。"""

import json
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from competition.kaggle.isomer.evaluate import assess, finish, stage
from competition.kaggle.isomer.prepare import CACHE
from competition.kaggle.source_contrast.rules import choose, eligible, reorder
from harness.eval.run import load_truth

DEST = Path("experiments/97-source-contrast")


def main(art, ext, val):
    scores, report = {}, {}
    base = json.loads((CACHE / "candidates.json").read_bytes())
    signals = json.loads((CACHE / "main.json").read_bytes())
    for label, source in (("ext", ext), ("val_np", val)):
        truth = art / label / "truth.csv"
        rows = {m: base[m] for m in load_truth(truth)}
        ev, promoted = stage(source)
        pairs = eligible(rows, ev, promoted)
        choices = {
            mode: reorder(rows, choose(pairs, signals, mode))
            for mode in ("agreement", "spectra", "combined")
        }
        same_only = {
            m: (
                agree,
                near and len({CalcMolFormula(Chem.MolFromSmiles(s)) for s in rows[m][:2]}) == 1,
            )
            for m, (agree, near) in pairs.items()
        }
        choices["same_only"] = reorder(rows, choose(same_only, signals))
        result, report[label] = assess(DEST, label, truth, rows, choices)
        report[label]["eligible"] = len(pairs)
        scores.update(result)
    extra, report["isobars"] = json.loads((DEST / "artifacts/isobars/report.json").read_bytes())
    scores.update(extra)
    finish(DEST, scores, report, "combined", "Exploratory source conflict on #80 and #29.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
