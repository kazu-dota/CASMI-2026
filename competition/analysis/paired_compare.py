"""Paired comparison of two experiments on the local CV (per-molecule reciprocal ranks).

Reads experiments/<id>/artifacts/pred_<set>_<scenario>.csv of both experiments (any paths
via --a/--b), scores each molecule with the competition metric, and reports the mean
difference with a paired bootstrap 95% interval plus rank-1 gained / lost counts.

Usage:
  python -m competition.analysis.paired_compare --cv data/cv \
      --a experiments/3-local-cv-baseline/artifacts --b experiments/21-x/artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from competition.cv_suite import PRIMARY_SET, SCENARIOS, SETS
from competition.eval_impl import METRIC
from harness.eval.run import load_predictions, load_truth


def per_molecule_rr(pred_csv: Path, truth: dict[str, str]) -> dict[str, float]:
    preds = load_predictions(pred_csv)
    out = {}
    for mol, ans in truth.items():
        r = METRIC.rank_of_answer(preds.get(mol, []), ans)
        out[mol] = 1.0 / r if r else 0.0
    return out


def bootstrap(d: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float(m.std())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, default=Path("data/cv"))
    p.add_argument("--a", type=Path, required=True, help="baseline artifacts dir")
    p.add_argument("--b", type=Path, required=True, help="candidate artifacts dir")
    args = p.parse_args(argv)

    lines = [
        "| セット | シナリオ | n | A | B | Δ (B−A) | 95%区間 | 1位を得た / 失った |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    primary = []
    for name in SETS:
        truth = load_truth(args.cv / "sets" / f"{name}_truth.csv")
        for sc in SCENARIOS:
            fa, fb = args.a / f"pred_{name}_{sc}.csv", args.b / f"pred_{name}_{sc}.csv"
            if not (fa.exists() and fb.exists()):
                continue
            ra, rb = per_molecule_rr(fa, truth), per_molecule_rr(fb, truth)
            mols = sorted(truth)
            a = np.array([ra[m] for m in mols])
            b = np.array([rb[m] for m in mols])
            d = b - a
            lo, hi, sd = bootstrap(d)
            gained = int(((b == 1.0) & (a < 1.0)).sum())
            lost = int(((a == 1.0) & (b < 1.0)).sum())
            lines.append(
                f"| {name} | {sc} | {len(mols)} | {a.mean():.4f} | {b.mean():.4f} | "
                f"{d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {gained} / {lost} |"
            )
            if name == PRIMARY_SET:
                primary.append(d)
    if len(primary) == len(SCENARIOS):
        d = np.mean(primary, axis=0)
        lo, hi, sd = bootstrap(d)
        lines.append(
            f"\n**主指標 cv の差**: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}](bootstrap σ = {sd:.4f})"
        )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
