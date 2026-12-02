"""Summarise the two-step reachability run (Issue #44).

    uv run python experiments/44-two-step-derivatives/analyze.py <kernel output dir>

Reads two_step_records.json (kernel kazu02/casmi26-two-step) and writes reach_table.json here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INF = 10**9
KS = (1, 3, 5, 8, 20, 50)
QS = ("p25", "p50", "p75", "p90")


def table(records: dict, scenario: str = "ext") -> dict:
    e = [r[scenario] for r in records.values()]
    r1 = [x["best_rank1"] for x in e if x["best_rank1"]]
    cos1 = [x["cos_rank1"] for x in e if x["best_rank1"]]
    out = {
        "molecules": len(e),
        "reach1": sum(x["reach1"] for x in e),
        "reach2_only": sum(x["reach2"] and not x["reach1"] for x in e),
        "reach2_only_ranks": sorted(x["best_rank2"] for x in e if x["reach2"] and not x["reach1"]),
        "median_candidate_parents": float(np.median([x["n_parents"] for x in e])),
        "best_one_step_parent_rank_quantiles": dict(
            zip(QS, np.percentile(r1, [25, 50, 75, 90]).round(1).tolist(), strict=True)
        ),
        "best_one_step_parent_cos_median": round(float(np.median(cos1)), 3),
        "best_one_step_parent_cos_below_0.5": sum(c < 0.5 for c in cos1),
        "parent_in_top_k": {},
        "generator_products_median": {},
    }
    for k in KS:
        one = sum((x["best_rank1"] or INF) <= k for x in e)
        both = sum(min(x["best_rank1"] or INF, x["best_rank2"] or INF) <= k for x in e)
        out["parent_in_top_k"][str(k)] = {"one_step": one, "one_or_two_step": both}
    for k in ("1", "3", "5", "8"):
        g = [x["gen"][k] for x in e if x["gen"][k]["n1"] + x["gen"][k]["n2"]]
        out["generator_products_median"][k] = {
            "labelled_one_step": float(np.median([x["n1"] for x in g])),
            "labelled_two_step": float(np.median([x["n2"] for x in g])),
            "all": float(np.median([x["n1"] + x["n2"] for x in g])),
        }
    return out


def main() -> int:
    src = Path(sys.argv[1])
    records = json.loads((src / "two_step_records.json").read_text(encoding="utf-8"))
    res = {sc: table(records, sc) for sc in ("ext", "ext+np")}
    res["np_adds_parents"] = sum(
        r["ext"]["n_parents"] != r["ext+np"]["n_parents"] for r in records.values()
    )
    (HERE / "reach_table.json").write_text(
        json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(res["ext"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
