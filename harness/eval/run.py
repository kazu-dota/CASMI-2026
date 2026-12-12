"""Score predictions with the competition metric and write experiments/<id>/metrics.json.

Prediction CSV (long format): id, rank, candidate   (rank starts at 1)
Truth CSV:                     id, answer

Usage:
    python -m harness.eval.run --pred pred.csv --truth truth.csv --exp-id 12-baseline
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_predictions(path: Path) -> dict[str, list[str]]:
    rows: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["id"]].append((int(row["rank"]), row["candidate"]))
    return {k: [c for _, c in sorted(v)] for k, v in rows.items()}


def load_truth(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["id"]: row["answer"] for row in csv.DictReader(f)}


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--metric", default="competition.eval_impl:METRIC")
    p.add_argument("--note", default="")
    args = p.parse_args(argv)

    module_name, attr = args.metric.split(":")
    metric = getattr(importlib.import_module(module_name), attr)

    scores = metric(load_predictions(args.pred), load_truth(args.truth))
    write_metrics(args.exp_id, metric, scores[metric.name], scores, args.note)
    return 0


def write_metrics(exp_id: str, metric, cv: float, scores: dict[str, float], note: str = "") -> dict:
    """Write experiments/<exp_id>/metrics.json. `cv` is the primary score for comparisons.

    Suites that evaluate several sets (e.g. competition.cv_suite) call this directly with
    the suite's primary score and the per-set scores flattened into `scores`.
    """
    result = {
        "exp_id": exp_id,
        "metric": metric.name,
        "higher_is_better": metric.higher_is_better,
        "cv": cv,
        "scores": scores,
        "git_sha": git_sha(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": note,
    }
    out_dir = ROOT / "experiments" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
