"""Offline analysis of the promotion-veto kernel output (Issue #33).

    python experiments/33-promotion-veto/analyze.py <kernel_output_dir>

Inputs: match.json (overlay matches, closed / open) and fwd_scores.json (ICEBERG / GLACIER on the
promoted structure and its same-formula alternatives). For each veto margin tau it counts, per
scenario, how many promotions the veto stops and whether the forward models' best alternative is
the answer. Writes veto_table.json and veto_rows.json into the same directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def formula(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""


def zmap(sc: dict | None) -> dict[str, float]:
    if not isinstance(sc, dict):
        return {}
    sc = {s: float(v) for s, v in sc.items() if v is not None and np.isfinite(float(v))}
    if len(sc) < 2:
        return {}
    v = np.array(list(sc.values()))
    sd = v.std(ddof=1) or 1.0
    return {s: (x - v.mean()) / sd for s, x in sc.items()}


def fused(f: dict, form: str) -> dict[str, float]:
    """Mean ICE/GL z-score within the promoted structure's formula group, keyed by InChIKey14."""
    members = [(s, k) for s, k in zip(f["cands"], f["keys"], strict=True) if formula(s) == form]
    keep = {s for s, _ in members}
    zi = zmap({s: v for s, v in (f.get("ice") or {}).items() if s in keep})
    zg = zmap({s: v for s, v in (f.get("gl") or {}).items() if s in keep})
    return {
        (k or s): 0.5 * zi.get(s, 0.0) + 0.5 * zg.get(s, 0.0)
        for s, k in members
        if s in zi or s in zg
    }


def rows_of(match: dict, fwd: dict) -> list[dict]:
    rows = []
    for mid, m in match.items():
        f = fwd.get(mid)
        for sc in ("closed", "open"):
            if not m[sc]:
                continue
            top = m[sc][0]
            p = top["key"]
            fz = fused(f, top["formula"]) if f else {}
            alts = {k: v for k, v in fz.items() if k != p}
            best = max(alts, key=alts.get) if alts else None
            rows.append(
                dict(
                    mid=mid,
                    sc=sc,
                    cos=top["cos"],
                    right=p == m["truth"],
                    p_scored=p in fz,
                    margin=(alts[best] - fz[p]) if (p in fz and alts) else None,
                    best_alt_is_truth=best == m["truth"],
                    truth_in_alts=m["truth"] in alts,
                )
            )
    return rows


def table_of(rows: list[dict], n: int) -> dict:
    table = {"n_molecules": n, "thresholds": {}}
    for th in (0.80, 0.72):
        res = {}
        for tau in TAUS:
            r = {}
            for sc in ("closed", "open"):
                prom = [x for x in rows if x["sc"] == sc and x["cos"] >= th]
                veto = [x for x in prom if x["margin"] is not None and x["margin"] > tau]
                wrong = [x for x in veto if not x["right"]]
                r[sc] = dict(
                    promoted=len(prom),
                    promoted_right=sum(x["right"] for x in prom),
                    scored=sum(x["p_scored"] for x in prom),
                    vetoed=len(veto),
                    vetoed_right=sum(x["right"] for x in veto),
                    vetoed_wrong=len(wrong),
                    vetoed_wrong_alt_is_truth=sum(x["best_alt_is_truth"] for x in wrong),
                )
            res[str(tau)] = r
        table["thresholds"][str(th)] = res
    return table


if __name__ == "__main__":
    d = Path(sys.argv[1])
    match = json.loads((d / "match.json").read_text(encoding="utf-8"))
    fwd = json.loads((d / "fwd_scores.json").read_text(encoding="utf-8"))
    rows = rows_of(match, fwd)
    out = table_of(rows, len(match))
    (d / "veto_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (d / "veto_table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
