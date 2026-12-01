"""Run a ranker on every local CV set x scenario and write experiments/<id>/metrics.json.

PROTECTED FILE: changes require the human-only label `approved:eval-change`.

Primary score (`cv`) = mean MRR@25 of val_big over the two scenarios. val_np is reported
as a test-likeness check, and `val_np/lib-absent` is a secondary gate: a change is not
adopted if it lowers that score beyond noise even when `cv` improves.

Ranker contract. A ranker is any class `Ranker(cv_dir)` with

    rank(queries: DataFrame, scenarios: list[str], policy: ExclusionPolicy)
        -> {scenario: {molecule_id: [smiles, ...]}}

1. It must hide the rows returned by `policy.rows_to_mask(mkey, query_lib, scenario)` (row
   positions of cv_dir/meta.parquet) from its reference library for that scenario.
2. Candidates come from cv_dir/pool.parquet (it may add generated structures), minus
   `policy.pool_keys_to_drop(mkey, scenario)`. That set is empty for lib-present /
   lib-absent (the structure exists in a database) and holds every pool key14 that is a
   tautomer alias of the answer for pool-absent (the structure is in no database, so only
   generated candidates can score). A generator must not read the answer's structure.
3. It must not use *where a structure comes from* as a signal: membership in train /
   meta.parquet, in a particular library or external DB. Every CV answer is a train
   structure, so such priors inflate the CV without helping on the hidden test
   (competition.probes.TrainPriorRanker measures how much: see experiments/3-*).
4. Anything learned (weights, thresholds, priors) must exclude every molecule returned by
   `heldout_keys(cv_dir)` from its training data.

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
SCENARIOS = ("lib-present", "lib-absent")  # primary cv uses these
EXTRA_SCENARIOS = ("pool-absent",)  # recall experiments (#8); run with --scenarios
PRIMARY_SET = "val_big"
QUERY_COLUMNS = [
    "molecule_id",
    "row_id",
    "inchikey14",
    "mkey",
    "query_lib",
    "adduct",
    "ionization_mode",
    "precursor_mz",
]


class ExclusionPolicy:
    """Which reference rows (positions in cv_dir/meta.parquet) a query may not see.

    `meta` must have `mkey` (metric key) and `ingest_lib` in meta.parquet row order.
    """

    def __init__(self, meta: pd.DataFrame, pool_mkeys: pd.DataFrame | None = None):
        self._rows = meta.reset_index(drop=True).groupby("mkey").indices
        self._lib = meta.ingest_lib.values
        self._pool = (
            pool_mkeys.groupby("mkey").key14.apply(frozenset).to_dict()
            if pool_mkeys is not None
            else {}
        )

    @classmethod
    def from_cv_dir(cls, cv_dir: Path) -> ExclusionPolicy:
        from competition.cv_data import metric_keys

        meta = pd.read_parquet(cv_dir / "meta.parquet", columns=["inchikey14", "ingest_lib"])
        meta["mkey"] = metric_keys(meta, cv_dir)
        pm = cv_dir / "pool_mkeys.parquet"
        return cls(meta, pd.read_parquet(pm) if pm.exists() else None)

    def rows_to_mask(self, mkey: str, query_lib: str, scenario: str) -> np.ndarray:
        rows = self._rows.get(mkey, np.empty(0, dtype=np.int64))
        if scenario in ("lib-absent", "pool-absent"):
            return rows
        if scenario == "lib-present":
            return rows[self._lib[rows] == query_lib]
        raise ValueError(scenario)

    def pool_keys_to_drop(self, mkey: str, scenario: str) -> frozenset[str]:
        """Pool key14s a ranker must not propose (every alias of the answer in pool-absent)."""
        if scenario != "pool-absent":
            return frozenset()
        if not self._pool:
            raise RuntimeError("pool-absent needs cv_dir/pool_mkeys.parquet (run cv_data)")
        return self._pool.get(mkey, frozenset({mkey}))


def heldout_keys(cv_dir: Path) -> set[str]:
    """Metric keys of every CV molecule; learned components must not train on them."""
    keys: set[str] = set()
    for name in SETS:
        q = pd.read_parquet(cv_dir / "sets" / f"{name}_queries.parquet", columns=["mkey"])
        keys |= set(q.mkey)
    return keys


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
    p.add_argument("--dry-run", action="store_true", help="print scores, write nothing")
    p.add_argument("--scenarios", default=",".join(SCENARIOS), help="e.g. add pool-absent")
    args = p.parse_args(argv)

    module, attr = args.ranker.split(":")
    t0 = time.time()
    ranker = getattr(importlib.import_module(module), attr)(args.cv)
    policy = ExclusionPolicy.from_cv_dir(args.cv)
    print(f"[cv_suite] ranker loaded in {time.time() - t0:.0f}s", flush=True)

    art = ROOT / "experiments" / args.exp_id / "artifacts"
    scores: dict[str, float] = {}
    for name in args.sets.split(","):
        queries = load_queries(args.cv, name, args.limit)
        truth = load_truth(args.cv / "sets" / f"{name}_truth.csv")
        truth = {k: v for k, v in truth.items() if k in set(queries.molecule_id)}
        t1 = time.time()
        scenarios = args.scenarios.split(",")
        by_scenario = ranker.rank(queries, scenarios, policy)
        print(f"[cv_suite] {name}: ranked {len(truth)} molecules in {time.time() - t1:.0f}s")
        for sc in scenarios:
            if not args.dry_run:
                save_predictions(art / f"pred_{name}_{sc}.csv", by_scenario[sc])
            for k, v in METRIC(by_scenario[sc], truth).items():
                scores[f"{name}/{sc}/{k}"] = v
            print(f"[cv_suite]   {sc}: mrr@25={scores[f'{name}/{sc}/{METRIC.name}']:.4f}")

    primary = [scores.get(f"{PRIMARY_SET}/{sc}/{METRIC.name}") for sc in SCENARIOS]
    primary = [x for x in primary if x is not None]
    cv = float(np.mean(primary)) if primary else float("nan")
    note = args.note + (f" (limit={args.limit})" if args.limit else "")
    if args.dry_run:
        print(f"[cv_suite] dry run: cv={cv:.4f} (nothing written)")
        return 0
    write_metrics(args.exp_id, METRIC, cv, scores, note.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
