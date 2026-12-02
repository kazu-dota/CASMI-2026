"""Offline analysis of the site-localisation kernel output (Issue #35).

    python experiments/35-site-localization/analyze.py <kernel_output_dir> [<artifacts_dir>]

Inputs: loc.json (positional-isomer groups t(P) that contain the answer, with the
localisation score of each isomer) and fwd_scores.json (ICEBERG / GLACIER on the same
isomers). Within each group it ranks the answer by
  uniform (expected reciprocal rank of a random order), loc, fwd (mean ICE/GL z),
  and fused (z(loc) + z(fwd)),
averages the reciprocal ranks over a molecule's groups, and bootstraps paired differences
over molecules. Writes loc_table.json next to the inputs and, if an artifacts dir is given,
harness CSVs (one group per molecule).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)


def rr(scores: np.ndarray, t: int) -> float:
    """Expected reciprocal rank of index t under random tie-breaking."""
    better = int((scores > scores[t] + 1e-12).sum())
    ties = int((np.abs(scores - scores[t]) <= 1e-12).sum())
    return float(np.mean([1.0 / (better + j) for j in range(1, ties + 1)]))


def z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def fwd_of(f: dict | None, smiles: list[str]) -> np.ndarray | None:
    """Mean of within-group z(ICE) and z(GL); None unless every member has both scores."""
    if not f:
        return None
    parts = []
    for name in ("ice", "gl"):
        d = f.get(name) or {}
        v = [d.get(s) for s in smiles]
        if any(x is None or not np.isfinite(float(x)) for x in v):
            return None
        parts.append(z(np.asarray(v, dtype=np.float64)))
    return 0.5 * (parts[0] + parts[1])


def group_rows(loc: dict, fwd: dict) -> list[dict]:
    rows = []
    for mid, m in loc.items():
        for g in m["groups"]:
            n = len(g["keys"])
            if n < 2 or not g["modes"] or m["truth"] not in g["keys"]:
                continue
            t = g["keys"].index(m["truth"])
            ls = np.asarray(g["loc"], dtype=np.float64)
            fs = fwd_of(fwd.get(mid), g["smiles"])
            r = dict(
                mid=mid,
                transform=g["transform"],
                n=n,
                n_inf=g["n_inf"],
                uniform=float(np.mean(1.0 / np.arange(1, n + 1))),
                loc=rr(ls, t),
                loc_flat=bool(np.ptp(ls) < 1e-12),
            )
            if fs is not None:
                r["fwd"] = rr(fs, t)
                r["fused"] = rr(z(ls) + fs, t)
            rows.append(r)
    return rows


def per_molecule(rows: list[dict], arms: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        if not all(a in r for a in arms):
            continue
        d = out.setdefault(r["mid"], {a: [] for a in arms})
        for a in arms:
            d[a].append(r[a])
    return {mid: {a: float(np.mean(v)) for a, v in d.items()} for mid, d in out.items()}


def paired(mol: dict, a: str, b: str, n_boot: int = 5000) -> dict:
    d = np.array([v[a] - v[b] for v in mol.values()])
    if len(d) == 0:
        return {}
    bs = RNG.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(n=len(d), diff=float(d.mean()), lo=float(lo), hi=float(hi))


def summary(rows: list[dict], arms: tuple[str, ...]) -> dict:
    mol = per_molecule(rows, arms)
    res = {"molecules": len(mol), "groups": sum(all(a in r for a in arms) for r in rows)}
    for a in arms:
        res[a] = float(np.mean([v[a] for v in mol.values()])) if mol else None
    return res, mol


def table(rows: list[dict]) -> dict:
    out = {}
    s, mol = summary(rows, ("uniform", "loc"))
    s["loc_minus_uniform"] = paired(mol, "loc", "uniform")
    s["flat_groups"] = sum(r["loc_flat"] for r in rows)
    out["all"] = s
    s, mol = summary(rows, ("uniform", "loc", "fwd", "fused"))
    s["loc_minus_uniform"] = paired(mol, "loc", "uniform")
    s["fwd_minus_uniform"] = paired(mol, "fwd", "uniform")
    s["fused_minus_fwd"] = paired(mol, "fused", "fwd")
    s["loc_minus_fwd"] = paired(mol, "loc", "fwd")
    out["fwd_covered"] = s
    inf = [r for r in rows if not r["loc_flat"]]
    s, mol = summary(inf, ("uniform", "loc", "fwd", "fused"))
    s["loc_minus_uniform"] = paired(mol, "loc", "uniform")
    s["fused_minus_fwd"] = paired(mol, "fused", "fwd")
    out["fwd_covered_informative"] = s
    by_tf = {}
    for r in rows:
        d = by_tf.setdefault(r["transform"], {"groups": 0, "uniform": [], "loc": []})
        d["groups"] += 1
        d["uniform"].append(r["uniform"])
        d["loc"].append(r["loc"])
    out["by_transform"] = {
        k: {
            "groups": v["groups"],
            "uniform": float(np.mean(v["uniform"])),
            "loc": float(np.mean(v["loc"])),
        }
        for k, v in sorted(by_tf.items(), key=lambda kv: -kv[1]["groups"])
    }
    return out


def write_harness(loc: dict, fwd: dict, art: Path) -> None:
    """One group per molecule (most informative peaks): ranked isomers for loc / fwd / fused."""
    art.mkdir(parents=True, exist_ok=True)
    preds = {"loc": [], "fwd": [], "fused": []}
    truth = []
    for mid, m in loc.items():
        gs = [g for g in m["groups"] if len(g["keys"]) >= 2 and g["modes"]]
        gs = [g for g in gs if m["truth"] in g["keys"]]
        gs = [g for g in gs if fwd_of(fwd.get(mid), g["smiles"]) is not None]
        if not gs:
            continue
        g = max(gs, key=lambda x: (x["n_inf"], len(x["keys"])))
        truth.append((mid, g["smiles"][g["keys"].index(m["truth"])]))
        ls = np.asarray(g["loc"], dtype=np.float64)
        fs = fwd_of(fwd.get(mid), g["smiles"])
        for arm, sc in (("loc", ls), ("fwd", fs), ("fused", z(ls) + fs)):
            order = np.argsort(-sc, kind="stable")
            preds[arm] += [(mid, i + 1, g["smiles"][j]) for i, j in enumerate(order[:25])]
    with (art / "truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows(truth)
    for arm, rows in preds.items():
        with (art / f"pred_{arm}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "rank", "candidate"])
            w.writerows(rows)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    loc = json.loads((d / "loc.json").read_text(encoding="utf-8"))
    fp = d / "fwd_scores.json"
    fwd = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    rows = group_rows(loc, fwd)
    out = table(rows)
    (d / "loc_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (d / "loc_table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if len(sys.argv) > 2:
        write_harness(loc, fwd, Path(sys.argv[2]))
    print(json.dumps(out, indent=1))
