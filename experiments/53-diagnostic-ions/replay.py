"""Score the RDA re-ranking (Issue #53) on the local CV by replaying the Issue #21 predictions.

    uv run python experiments/53-diagnostic-ions/replay.py --cv <data/cv> --base <21 artifacts>
        [--window 5] [--noise 0.05] [--exp-id 53-diagnostic-ions] [--dry-run]

The re-ranking is a per-molecule re-ordering of the Issue #21 ranker's top-25 list, so
applying competition.flavonoid_rda.rerank to the saved Issue #21 lists
(pred_<set>_<scenario>.csv, e.g. from kernel kazu02/casmi26-cv-suite) gives the same
predictions without re-running the neighbour search. Scores are computed and written
exactly as competition.cv_suite does (same metric, same primary score, write_metrics).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from competition import flavonoid_rda  # noqa: E402
from competition.cv_suite import PRIMARY_SET, SCENARIOS, SETS, save_predictions  # noqa: E402
from competition.eval_impl import METRIC  # noqa: E402
from harness.eval.run import load_predictions, load_truth, write_metrics  # noqa: E402

COLS = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True, help="Issue #21 artifacts dir")
    p.add_argument("--exp-id", default="53-diagnostic-ions")
    p.add_argument("--window", type=int, default=flavonoid_rda.WINDOW)
    p.add_argument("--noise", type=float, default=flavonoid_rda.NOISE)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    flavonoid_rda.NOISE = args.noise

    art = ROOT / "experiments" / args.exp_id / "artifacts"
    scores: dict[str, float] = {}
    for name in SETS:
        q = pd.read_parquet(args.cv / "sets" / f"{name}_queries.parquet", columns=COLS)
        spectra = {
            mol: [
                (r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.ionization_mode)
                for r in g.itertuples(index=False)
            ]
            for mol, g in q.groupby("molecule_id")
        }
        truth = load_truth(args.cv / "sets" / f"{name}_truth.csv")
        for sc in SCENARIOS:
            base = load_predictions(args.base / f"pred_{name}_{sc}.csv")
            preds = {
                mol: flavonoid_rda.rerank(c, spectra.get(mol, []), args.window)
                for mol, c in base.items()
            }
            if not args.dry_run:
                save_predictions(art / f"pred_{name}_{sc}.csv", preds)
            for k, v in METRIC(preds, truth).items():
                scores[f"{name}/{sc}/{k}"] = v
            print(f"{name} {sc}: mrr@25={scores[f'{name}/{sc}/{METRIC.name}']:.4f}", flush=True)

    cv = float(np.mean([scores[f"{PRIMARY_SET}/{sc}/{METRIC.name}"] for sc in SCENARIOS]))
    print(f"cv={cv:.4f}")
    if not args.dry_run:
        note = (
            "Issue #21 lists (kernel kazu02/casmi26-cv-suite) re-ranked by flavonoid RDA support "
            f"(window={args.window}, noise={args.noise})"
        )
        write_metrics(args.exp_id, METRIC, cv, scores, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
