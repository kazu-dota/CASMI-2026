"""Run a ranker on every local CV set x scenario and write experiments/<id>/metrics.json.

PROTECTED FILE: changes require the human-only label `approved:eval-change`.

Primary score (`cv`) = mean MRR@25 of val_big over the two scenarios. val_np is reported
as a test-likeness check. A ranker is any class `Ranker(cv_dir)` with

    rank(queries: DataFrame, scenarios: list[str], policy: ExclusionPolicy)
        -> {scenario: {molecule_id: [smiles, ...]}}

and it must hide the rows returned by `policy.rows_to_mask(...)` from its reference
library for the matching scenario. Candidate structures are NOT masked: in both scenarios
the structure is assumed to exist in a database.

Usage:
  python -m competition.cv_suite --cv data/cv --exp-id 3-local-cv-baseline \
      --ranker competition.local_baseline:AnalogRanker [--limit 200]
"""

from __future__ import annotations

import argparse
import csv
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from competition.eval_impl import METRIC
from harness.eval.run import ROOT, load_truth, write_metrics

SETS = ("val_np", "val_big")
SCENARIOS = ("lib-present", "lib-absent")
PRIMARY_SET = "val_big"
QUERY_COLUMNS = [
    "molecule_id",
    "row_id",
    "inchikey14",
    "query_lib",
    "adduct",
    "ionization_mode",
    "precursor_mz",
]


class ExclusionPolicy:
    """Which reference rows a query may not see, per scenario."""

    def __init__(self, meta: pd.DataFrame):
        self._rows = meta.groupby("inchikey14").indices
        self._lib = meta.ingest_lib.values

    def rows_to_mask(self, key14: str, query_lib: str, scenario: str) -> np.ndarray:
        rows = self._rows.get(key14, np.empty(0, dtype=np.int64))
        if scenario == "lib-absent":
            return rows
        if scenario == "lib-present":
            return rows[self._lib[rows] == query_lib]
        raise ValueError(scenario)


def load_queries(cv_dir: Path, name: str, limit: int | None) -> pd.DataFrame:
    q = pd.read_parquet(cv_dir / "sets" / f"{name}_queries.parquet", columns=QUERY_COLUMNS)
    if limit:
        keep = q.molecule_id.drop_duplicates().iloc[:limit]
        q = q[q.molecule_id.isin(keep)]
    return q.reset_index(drop=True)


def save_predictions(path: Path, preds: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rank", "candidate"])
        for qid, cands in preds.items():
            for r, smi in enumerate(cands, 1):
                w.writerow([qid, r, smi])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, default=Path("data/cv"))
    p.add_argument("--exp-id", required=True)
    p.add_argument("--ranker", default="competition.local_baseline:AnalogRanker")
    p.add_argument("--sets", default=",".join(SETS))
    p.add_argument("--limit", type=int, default=None, help="debug: first N molecules per set")
    p.add_argument("--note", default="")
    args = p.parse_args(argv)

    module, attr = args.ranker.split(":")
    t0 = time.time()
    ranker = getattr(importlib.import_module(module), attr)(args.cv)
    policy = ExclusionPolicy(ranker.meta)
    print(f"[cv_suite] ranker loaded in {time.time() - t0:.0f}s", flush=True)

    art = ROOT / "experiments" / args.exp_id / "artifacts"
    scores: dict[str, float] = {}
    for name in args.sets.split(","):
        queries = load_queries(args.cv, name, args.limit)
        truth = load_truth(args.cv / "sets" / f"{name}_truth.csv")
        truth = {k: v for k, v in truth.items() if k in set(queries.molecule_id)}
        t1 = time.time()
        by_scenario = ranker.rank(queries, list(SCENARIOS), policy)
        print(f"[cv_suite] {name}: ranked {len(truth)} molecules in {time.time() - t1:.0f}s")
        for sc in SCENARIOS:
            save_predictions(art / f"pred_{name}_{sc}.csv", by_scenario[sc])
            for k, v in METRIC(by_scenario[sc], truth).items():
                scores[f"{name}/{sc}/{k}"] = v
            print(f"[cv_suite]   {sc}: mrr@25={scores[f'{name}/{sc}/{METRIC.name}']:.4f}")

    primary = [scores.get(f"{PRIMARY_SET}/{sc}/{METRIC.name}") for sc in SCENARIOS]
    primary = [x for x in primary if x is not None]
    cv = float(np.mean(primary)) if primary else float("nan")
    note = args.note + (f" (limit={args.limit})" if args.limit else "")
    write_metrics(args.exp_id, METRIC, cv, scores, note.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
