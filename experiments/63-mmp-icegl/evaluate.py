"""Issue #63, step 2: rank the #49 + #61 rule candidates with ICEBERG / GLACIER scores.

    uv run --with rdkit --with pandas --with numpy python experiments/63-mmp-icegl/evaluate.py \
        --union union.json --fwd-old fwd_scores.json --fwd-new fwd_new.json --truth cv_out/truth.csv

Arms (fixed in the Issue before the run). Ranking = ps_fwd of #49: z(parent cosine) + mean
z(ICE, GL) over the scored candidates, the unscored ones after them in parent-cosine order;
ties by expectation:
  base   the #49 candidates, the first 30 scored (the #49 result, recomputed here)
  A      union of the #49 and the rule candidates, the first 30 of the union scored (same budget)
  B      the same union; the first 30 of #49 and the first 15 rule candidates scored (up to 45)
  ps_union  union, no ICE/GL (the #61 measurement, for reference)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from competition.eval_impl import METRIC  # noqa: E402
from harness.eval.run import write_metrics  # noqa: E402

RNG = np.random.default_rng(0)
K_A, K_B_BASE, K_B_NEW = 30, 30, 15


def z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def rr_at(s: np.ndarray, t: int, k: int = 25) -> float:
    better = int((s > s[t] + 1e-9).sum())
    ties = int((np.abs(s - s[t]) <= 1e-9).sum())
    return float(
        np.mean([1.0 / (better + j) if better + j <= k else 0.0 for j in range(1, ties + 1)])
    )


def hit_at(s: np.ndarray, t: int, k: int) -> float:
    better = int((s > s[t] + 1e-9).sum())
    ties = int((np.abs(s - s[t]) <= 1e-9).sum())
    return float(np.mean([better + j <= k for j in range(1, ties + 1)]))


def fwd_z(scores: dict, smiles: list[str]) -> np.ndarray | None:
    parts = []
    for name in ("ice", "gl"):
        d = scores.get(name) or {}
        v = np.array([float(d[s]) if d.get(s) is not None else np.nan for s in smiles])
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        out = np.full(len(v), -3.0)
        out[ok] = z(v[ok])
        parts.append(out)
    return np.mean(parts, axis=0) if parts else None


def arm_scores(items: list[dict], scored: list[int], scores: dict) -> np.ndarray:
    """items are in parent-cosine order; `scored` are indices into items"""
    ps = np.array([x["ps"] for x in items])
    if len(scored) < 2:
        return ps
    fz = fwd_z(scores, [items[i]["smiles"] for i in scored])
    if fz is None:
        return ps
    out = np.full(len(items), 0.0)
    rest = [i for i in range(len(items)) if i not in set(scored)]
    for j, i in enumerate(scored):
        out[i] = z(ps[scored])[j] + fz[j]
    for r, i in enumerate(rest):
        out[i] = -1e3 - r
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--union", type=Path, required=True)
    p.add_argument("--fwd-old", type=Path, required=True)
    p.add_argument("--fwd-new", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--exp-id", default="63-mmp-icegl")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    union = json.loads(args.union.read_text(encoding="utf-8"))
    old = json.loads(args.fwd_old.read_text(encoding="utf-8"))
    new = json.loads(args.fwd_new.read_text(encoding="utf-8"))
    tr = pd.read_csv(args.truth, dtype=str)
    truth_smiles = dict(zip(tr.molecule_id, tr.normalized_smiles, strict=True))
    mkey = dict(zip(tr.molecule_id, tr.mkey, strict=True))

    def scores_of(mid: str) -> dict:
        out = {"ice": {}, "gl": {}}
        for src in (old.get(mid), new.get(mid)):
            for name in out:
                out[name].update((src or {}).get(name) or {})
        return out

    arms = ("base", "A", "B", "ps_union")
    rows, preds = [], {a: {} for a in arms}
    n_scored = {a: [] for a in ("base", "A", "B")}
    for mid in tr.molecule_id:
        r = dict(mid=mid, in_base=False, in_union=False)
        for a in arms:
            r[a] = 0.0
            r[a + "_h1"] = 0.0
        u = union.get(mid)
        if u is None:
            rows.append(r)
            continue
        sc = scores_of(mid)
        base, merged = u["base"], u["union"]
        idx_of = {x["smiles"]: i for i, x in enumerate(merged)}
        lists = {
            "base": (base, list(range(min(K_A, len(base))))),
            "A": (merged, list(range(min(K_A, len(merged))))),
            "ps_union": (merged, []),
        }
        b_idx = [idx_of[x["smiles"]] for x in base[:K_B_BASE]] + [
            idx_of[x["smiles"]] for x in u["new"][:K_B_NEW]
        ]
        lists["B"] = (merged, sorted(set(b_idx)))
        r["in_base"] = any(x["key"] == mkey[mid] for x in base)
        r["in_union"] = any(x["key"] == mkey[mid] for x in merged)
        r["n_new"] = len(u["new"])
        for a, (items, scored) in lists.items():
            s = arm_scores(items, scored, sc)
            order = [int(i) for i in np.argsort(-s, kind="stable")]
            preds[a][mid] = [items[i]["smiles"] for i in order[:25]]
            if a in n_scored:
                n_scored[a].append(len(scored))
            keys = [x["key"] for x in items]
            if mkey[mid] in keys:
                t = keys.index(mkey[mid])
                r[a] = rr_at(s, t)
                r[a + "_h1"] = hit_at(s, t, 1)
        rows.append(r)
    df = pd.DataFrame(rows)

    def paired(a: str, b: str, n_boot: int = 5000) -> dict:
        d = (df[a] - df[b]).to_numpy()
        bs = d[RNG.integers(0, len(d), (n_boot, len(d)))].mean(1)
        return dict(
            diff=float(d.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975))
        )

    res = dict(
        n=len(df),
        recall_base=float(df.in_base.mean()),
        recall_union=float(df.in_union.mean()),
        mrr={a: float(df[a].mean()) for a in arms},
        hit1={a: float(df[a + "_h1"].mean()) for a in arms},
        scored_mean={a: float(np.mean(v)) for a, v in n_scored.items()},
        diff_A_vs_base=paired("A", "base"),
        diff_B_vs_base=paired("B", "base"),
        molecules_better_A=int((df.A > df.base + 1e-9).sum()),
        molecules_worse_A=int((df.A < df.base - 1e-9).sum()),
        molecules_better_B=int((df.B > df.base + 1e-9).sum()),
        molecules_worse_B=int((df.B < df.base - 1e-9).sum()),
    )
    print(json.dumps(res, indent=1))
    if not args.dry_run:
        out = ROOT / "experiments" / args.exp_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        m = METRIC(preds["A"], truth_smiles)
        write_metrics(
            args.exp_id,
            METRIC,
            float(m["mrr@25"]),
            {k: float(v) for k, v in m.items()},
            "arm A: union of #49 + #61 candidates, first 30 scored with ICE/GL",
        )
        df.to_csv(out / "rows.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
