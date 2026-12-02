"""Offline analysis of the own virtual natural-product channel (Issue #43), open scenario on val_np.

    uv run --with rdkit python experiments/43-icegl-vt-channel/analyze.py KDIR CV_OUT [ART]

Inputs: c2.json (candidates = one-step derivatives of library parents, ordered by the parent's
modified cosine), fwd_scores.json (ICEBERG / GLACIER on the first KFWD candidates),
cv_out/truth.csv and cv_out/submission.csv (the public pipeline's lists on val_np; its scorers
saw val_np, so they are optimistic).

Arms (rankings of the channel's written candidates, nothing learned, weights fixed before the run):
  ps      parent-spectrum evidence: modified cosine of the parent, then number of parents
  fwd     mean of z(ICEBERG) and z(GLACIER) over the scored candidates, the rest after them
          in ps order
  ps_fwd  z(ps cosine) + mean z(ICE, GL) over the scored candidates, the rest after them
Ties are broken by expectation. Merge probes insert the channel's first candidate into the
pipeline list.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
RNG = np.random.default_rng(0)
ARMS = ("ps", "fwd", "ps_fwd")


def std_key(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def rr_at(scores: np.ndarray, t: int, k: int = 25) -> float:
    """expected reciprocal rank (0 beyond rank k) of index t under random tie-breaking"""
    better = int((scores > scores[t] + 1e-9).sum())
    ties = int((np.abs(scores - scores[t]) <= 1e-9).sum())
    return float(
        np.mean([1.0 / (better + j) if better + j <= k else 0.0 for j in range(1, ties + 1)])
    )


def hit_at(scores: np.ndarray, t: int, k: int) -> float:
    """probability that index t is within the first k under random tie-breaking"""
    better = int((scores > scores[t] + 1e-9).sum())
    ties = int((np.abs(scores - scores[t]) <= 1e-9).sum())
    return float(np.mean([better + j <= k for j in range(1, ties + 1)]))


def fwd_z(f: dict | None, smiles: list[str]) -> np.ndarray | None:
    """mean of z(ICE) and z(GL) over the candidates that have the score; missing -> -3"""
    if not f:
        return None
    parts = []
    for name in ("ice", "gl"):
        d = f.get(name) or {}
        v = np.array([float(d[s]) if d.get(s) is not None else np.nan for s in smiles])
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        out = np.full(len(v), -3.0)
        out[ok] = z(v[ok])
        parts.append(out)
    return np.mean(parts, axis=0) if parts else None


def arm_scores(m: dict, f: dict | None) -> dict[str, np.ndarray]:
    c = m["cands"]
    n = len(c)
    ps = np.array([x["cos"] for x in c]) + 1e-3 * np.log1p([x["n_par"] for x in c])
    out = {"ps": ps}
    k = len(f["cands"]) if f else 0
    fz = fwd_z(f, [x["smiles"] for x in c[:k]]) if k else None
    if fz is None:
        out["fwd"] = out["ps_fwd"] = ps
        return out
    tail = -1e3 - np.arange(n - k, dtype=float)  # unscored: ps order, after
    out["fwd"] = np.concatenate([fz + 1e-6 * ps[:k], tail])
    out["ps_fwd"] = np.concatenate([z(ps[:k]) + fz, tail])
    return out


def order(scores: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")]


def evaluate(c2: dict, fwd: dict, truth: dict) -> tuple[pd.DataFrame, dict]:
    rows, firsts = [], {}
    for mid, (mkey, ik) in truth.items():
        m = c2.get(mid)
        r = dict(mid=mid, in_all=False, in_written=False, in_fwd=False, n_cands=0, n_parents=0)
        for a in ARMS:
            r[a] = 0.0
            r[a + "_h1"] = 0.0
            r[a + "_h3"] = 0.0
        if m is None or not m["cands"]:
            rows.append(r)
            continue
        r.update(n_cands=m["n_cands"], n_parents=m["n_parents"], in_all=ik in set(m["cand_iks"]))
        keys = [x["key"] for x in m["cands"]]
        f = fwd.get(mid)
        sc = arm_scores(m, f)
        firsts[mid] = {a: [m["cands"][i] for i in order(s)[:3]] for a, s in sc.items()}
        if mkey in keys:
            t = keys.index(mkey)
            r["in_written"] = True
            r["in_fwd"] = bool(f) and t < len(f["cands"])
            r["cos_answer"] = m["cands"][t]["cos"]
            r["parent_rank"] = m["cands"][t]["parent_rank"]
            for a, s in sc.items():
                r[a] = rr_at(s, t)
                r[a + "_h1"] = hit_at(s, t, 1)
                r[a + "_h3"] = hit_at(s, t, 3)
        rows.append(r)
    return pd.DataFrame(rows), firsts


def paired(df: pd.DataFrame, a: str, b: str, n_boot: int = 5000) -> dict:
    d = (df[a] - df[b]).to_numpy()
    idx = RNG.integers(0, len(d), (n_boot, len(d)))
    bs = d[idx].mean(1)
    return dict(
        diff=float(d.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975))
    )


def mrr_list(lst: list[str], mkey: str, keyfn) -> float:
    for i, s in enumerate(lst[:25]):
        if keyfn(s) == mkey:
            return 1.0 / (i + 1)
    return 0.0


def merge_probe(firsts: dict, pipe: dict, truth: dict, keyfn, arm: str) -> list[dict]:
    """insert the channel's first candidate at rank r (if the pipeline does not hold it above r)
    when its parent cosine >= tau; report MRR change against the pipeline list (optimistic
    pipeline: see module doc)"""
    out = []
    base = np.array([mrr_list(pipe.get(mid, []), truth[mid][0], keyfn) for mid in truth])
    for r in (1, 2, 3):
        for tau in (0.0, 0.5, 0.7, 0.8):
            vals, n_ins, n_new_hit = [], 0, 0
            for mid, (mkey, _) in truth.items():
                lst = list(pipe.get(mid, []))
                c = firsts.get(mid, {}).get(arm)
                if c and c[0]["cos"] >= tau:
                    ks = [keyfn(s) for s in lst]
                    k0 = c[0]["key"]
                    if k0 not in ks[: r - 1]:
                        if k0 in ks:
                            del lst[ks.index(k0)]
                        lst.insert(r - 1, c[0]["smiles"])
                        n_ins += 1
                        n_new_hit += k0 == mkey and mkey not in ks[:r]
                vals.append(mrr_list(lst, mkey, keyfn))
            vals = np.array(vals)
            d = vals - base
            idx = RNG.integers(0, len(d), (2000, len(d)))
            bs = d[idx].mean(1)
            out.append(
                dict(
                    rank=r,
                    tau=tau,
                    inserted=n_ins,
                    new_hits=int(n_new_hit),
                    mrr=float(vals.mean()),
                    diff=float(d.mean()),
                    lo=float(np.quantile(bs, 0.025)),
                    hi=float(np.quantile(bs, 0.975)),
                )
            )
    out.insert(0, dict(rank=0, tau=None, mrr=float(base.mean())))
    return out


def write_harness(
    firsts_all: dict, c2: dict, fwd: dict, truth: dict, smiles: dict, art: Path
) -> None:
    art.mkdir(parents=True, exist_ok=True)
    with (art / "truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows((mid, smiles[mid]) for mid in truth)
    for arm in ARMS:
        rows = []
        for mid in truth:
            m = c2.get(mid)
            lst = ["[Ne]"]
            if m and m["cands"]:
                sc = arm_scores(m, fwd.get(mid))[arm]
                lst = [m["cands"][i]["smiles"] for i in order(sc)]
            rows += [(mid, i + 1, x) for i, x in enumerate(lst[:25])]
        with (art / f"pred_{arm}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "rank", "candidate"])
            w.writerows(rows)


def main(kdir: Path, cv: Path, art: Path | None) -> dict:
    c2 = json.loads((kdir / "c2.json").read_text(encoding="utf-8"))
    fp = kdir / "fwd_scores.json"
    fwd = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    tr = pd.read_csv(cv / "truth.csv", dtype=str)
    truth = {
        r.molecule_id: (r.mkey, std_key(r.normalized_smiles)) for r in tr.itertuples(index=False)
    }
    smiles = dict(zip(tr.molecule_id, tr.normalized_smiles, strict=True))
    df, firsts = evaluate(c2, fwd, truth)
    res = dict(
        n=len(df),
        recall_all=float(df.in_all.mean()),
        recall_written=float(df.in_written.mean()),
        recall_fwd=float(df.in_fwd.mean()),
        median_candidates=float(df.n_cands.median()),
        median_parents=float(df.n_parents.median()),
        fwd_molecules=len(fwd),
        arms={
            a: dict(
                mrr=float(df[a].mean()),
                hit1=float(df[a + "_h1"].mean()),
                hit3=float(df[a + "_h3"].mean()),
            )
            for a in ARMS
        },
        diff_ps_fwd_vs_ps=paired(df, "ps_fwd", "ps"),
        diff_fwd_vs_ps=paired(df, "fwd", "ps"),
        within_fwd=dict(
            n=int(df.in_fwd.sum()),
            **{a: float(df.loc[df.in_fwd, a].mean()) for a in ARMS},
        ),
    )
    sub = pd.read_csv(cv / "submission.csv", dtype=str)
    pipe = {r.molecule_id: r.smiles.split(";") for r in sub.itertuples(index=False)}
    _k: dict = {}

    def keyfn(s: str) -> str | None:
        if s not in _k:
            from rdkit.Chem.MolStandardize import rdMolStandardize

            m = Chem.MolFromSmiles(s)
            try:
                _k[s] = (
                    Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
                    if m
                    else None
                )
            except Exception:  # noqa: BLE001
                _k[s] = None
        return _k[s]

    res["merge_probe_ps_fwd"] = merge_probe(firsts, pipe, truth, keyfn, "ps_fwd")
    if art:
        write_harness(firsts, c2, fwd, truth, smiles, art)
    df.to_csv(kdir / "c2_rows.csv", index=False)
    return res


if __name__ == "__main__":
    d = Path(sys.argv[1])
    res = main(d, Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    (d / "c2_table.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
