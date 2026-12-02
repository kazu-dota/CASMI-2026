"""Compare ways of choosing the parent of a one-step derivative (Issue #51).

    uv run python experiments/51-parent-selection/analyze.py <kernel output dir>

Reads parents.json (kernel kazu02/casmi26-parent-select). For every target the candidate
parents are library structures whose mass fits a one-step transform; the label of a parent is
"reaches the answer". Each rule orders the candidates; we count targets whose best reaching
parent is in the top K. Rules with fitted parts are fitted on the pseudo targets (library
structures) only and applied unchanged to val_np. Writes reach_by_rule.json here and, for the
harness, pred_mc.csv / pred_best.csv (top-5 parents' one-step products, by parent rank) into the
kernel output dir.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "competition" / "kaggle" / "parent_select"))
import twostep as ts  # noqa: E402

RDLogger.DisableLog("rdApp.*")
KS = (1, 3, 5, 10)
H = 1.007825
PROTON = 1.007276
FRAG_TOL = 0.01
DECOY_SHIFTS = (-5.0, -3.0, 3.0, 5.0)
DELTA = ts.deltas()
_MFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------- structure-only features ----------
@cache
def fragments(smiles: str) -> np.ndarray:
    """neutral 'core' masses (heavy atoms + their H) of the pieces left by cutting one acyclic
    bond, two acyclic bonds, or two bonds of the same ring (MetFrag-like, depth 2)"""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return np.zeros(0)
    pt = Chem.GetPeriodicTable()  # monoisotopic, not Atom.GetMass() (average weight)
    am = [
        pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in m.GetAtoms()
    ]
    n = m.GetNumAtoms()
    adj = [[] for _ in range(n)]
    bonds = []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append((j, b.GetIdx()))
        adj[j].append((i, b.GetIdx()))
        bonds.append(b)
    acyc = [
        b.GetIdx() for b in bonds if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    cuts = [(x,) for x in acyc]
    if len(acyc) <= 40:
        cuts += [(x, y) for k, x in enumerate(acyc) for y in acyc[k + 1 :]]
    for ring in m.GetRingInfo().BondRings():
        cuts += [(x, y) for k, x in enumerate(ring) for y in ring[k + 1 :]]
    out = set()
    for cut in cuts:
        cs = set(cut)
        seen = [False] * n
        for s in range(n):
            if seen[s]:
                continue
            stack, tot = [s], 0.0
            seen[s] = True
            while stack:
                u = stack.pop()
                tot += am[u]
                for v, bi in adj[u]:
                    if bi not in cs and not seen[v]:
                        seen[v] = True
                        stack.append(v)
            out.add(round(tot, 4))
    return np.array(sorted(out))


def explained(queries, frag: np.ndarray, delta: float, shift: float = 0.0) -> float:
    """mean over query spectra of the intensity fraction whose peaks are fragment ions
    (+-H rearrangement), with or without the transform's mass change"""
    if not queries or len(frag) == 0:
        return 0.0
    vals = []
    for mode, _prec, mz, it in queries:
        mz = np.asarray(mz) + shift
        w = np.asarray(it) ** 2
        ion = -PROTON if mode.lower().startswith("neg") or mode == "-" else PROTON
        base = np.concatenate([frag, frag + delta])
        cand = np.sort(np.concatenate([base + ion + k * H for k in (-2, -1, 0, 1, 2)]))
        idx = np.clip(np.searchsorted(cand, mz), 1, len(cand) - 1)
        d = np.minimum(np.abs(cand[idx] - mz), np.abs(cand[idx - 1] - mz))
        vals.append(float(w[d <= FRAG_TOL].sum() / max(w.sum(), 1e-12)))
    return float(np.mean(vals))


@cache
def fp(smiles: str):
    m = Chem.MolFromSmiles(smiles)
    return _MFP.GetFingerprint(m) if m is not None else None


# ---------- table ----------
def build(src: Path) -> pd.DataFrame:
    raw = json.loads((src / "parents.json").read_text(encoding="utf-8"))
    cols = raw["cols"]
    rows = []
    for tid, rec in raw["records"].items():
        P = [dict(zip(cols, p, strict=True)) for p in rec["parents"]]
        if not P:
            continue
        q = rec["queries"]
        # consensus: similarity to the top-10 parents by modified cosine, weighted by their cosine
        topc = sorted(P, key=lambda p: (-p["mc"], p["ik"]))[:10]
        topc = [p for p in topc if p["mc"] > 0]
        tfps = [(fp(p["smiles"]), p["mc"], p["ik"]) for p in topc]
        for p in P:
            f = fragments(p["smiles"]) if isinstance(p["smiles"], str) else np.zeros(0)
            d = max(p["paths"], key=lambda n: abs(DELTA[n]))
            fr = explained(q, f, DELTA[d])
            dec = np.mean([explained(q, f, DELTA[d], s) for s in DECOY_SHIFTS])
            me = fp(p["smiles"]) if isinstance(p["smiles"], str) else None
            num = den = 0.0
            for g, w, ik in tfps:
                if ik == p["ik"] or g is None or me is None:
                    continue
                num += w * DataStructs.TanimotoSimilarity(me, g)
                den += w
            rows.append(
                dict(
                    tid=tid,
                    set=rec["set"],
                    ik=p["ik"],
                    smiles=p["smiles"],
                    mc=p["mc"],
                    mc_n=p["mc_n"],
                    mc_shift_n=p["mc_shift_n"],
                    cos0=p["cos0"],
                    frag=fr,
                    frag_adj=fr - dec,
                    cons=num / den if den else 0.0,
                    paths=tuple(p["paths"]),
                    reach=bool(p["reach"]),
                    n_rows=p["n_rows"],
                    has_spec=p["has_spec"],
                    n_par=len(P),
                )
            )
    return pd.DataFrame(rows)


# ---------- rules ----------
def path_prior(df: pd.DataFrame) -> dict[str, float]:
    """log lift of each transform among reaching parents vs all candidates (pseudo targets only)"""
    allc, hit = Counter(), Counter()
    for paths, r in zip(df.paths, df.reach, strict=True):
        for p in paths:
            allc[p] += 1
            hit[p] += r
    base = sum(hit.values()) / max(sum(allc.values()), 1)
    return {p: float(np.log((hit[p] + base * 20) / (allc[p] * base + base * 20))) for p in DELTA}


def add_prior(df: pd.DataFrame, prior: dict[str, float]) -> pd.DataFrame:
    df = df.copy()
    df["prior"] = [max(prior.get(p, 0.0) for p in ps) for ps in df.paths]
    return df


FEATS = ["mc", "mc_n", "mc_shift_n", "cos0", "frag", "frag_adj", "cons", "prior", "has_spec"]


def within(df: pd.DataFrame) -> np.ndarray:
    """features as within-target percentiles (scale-free across targets) plus the raw cosine"""
    g = df.groupby("tid")
    X = [g[c].rank(pct=True).to_numpy() for c in FEATS] + [df.mc.to_numpy(), df.frag_adj.to_numpy()]
    return np.column_stack(X).astype(float)


def fit_lr(df: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([within(df), np.ones(len(df))])
    y = df.reach.to_numpy().astype(float)
    pw = (1 - y.mean()) / max(y.mean(), 1e-9)
    wt = np.where(y > 0, pw, 1.0)

    def loss(b):
        z = X @ b
        return float(np.sum(wt * (np.logaddexp(0, z) - y * z)) / len(y) + 1e-3 * b[:-1] @ b[:-1])

    return minimize(loss, np.zeros(X.shape[1]), method="L-BFGS-B").x


def score_lr(df: pd.DataFrame, b: np.ndarray) -> np.ndarray:
    return np.column_stack([within(df), np.ones(len(df))]) @ b


def rank_avg(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    g = df.groupby("tid")
    return sum(g[c].rank(pct=True).to_numpy() for c in cols) / len(cols)


def evaluate(df: pd.DataFrame, score: np.ndarray) -> dict:
    d = df.assign(s=score).sort_values(["tid", "s", "ik"], ascending=[True, False, True])
    d["r"] = d.groupby("tid").cumcount() + 1
    best = d[d.reach].groupby("tid").r.min()
    out = {f"top{k}": int((best <= k).sum()) for k in KS}
    out["reachable"] = int(len(best))
    out["mrr_reachable"] = round(float((1 / best).mean()), 4) if len(best) else 0.0
    out["median_rank"] = float(best.median()) if len(best) else None
    return out


def rules(df: pd.DataFrame, b: np.ndarray | None) -> dict[str, np.ndarray]:
    R = {
        "mc (baseline)": df.mc.to_numpy() + 1e-6 * df.mc_n.to_numpy(),
        "cos0": df.cos0.to_numpy(),
        "frag": df.frag.to_numpy(),
        "frag_adj": df.frag_adj.to_numpy(),
        "cons": df.cons.to_numpy(),
        "prior": df.prior.to_numpy(),
        "mc+frag_adj": rank_avg(df, ["mc", "frag_adj"]),
        "mc+cons": rank_avg(df, ["mc", "cons"]),
        "mc+prior": rank_avg(df, ["mc", "prior"]),
        "mc+frag_adj+cons": rank_avg(df, ["mc", "frag_adj", "cons"]),
        "mc+frag_adj+cons+prior": rank_avg(df, ["mc", "frag_adj", "cons", "prior"]),
    }
    if b is not None:
        R["lr (fit on pseudo)"] = score_lr(df, b)
    return R


def products(smiles: str, paths: tuple[str, ...]) -> list[str]:
    out = {}
    for p in sorted(paths):
        out.update(ts.generate(smiles, (p,)))
    return list(out.values())


def write_pred(df: pd.DataFrame, score: np.ndarray, path: Path, k: int = 5) -> None:
    d = df.assign(s=score).sort_values(["tid", "s", "ik"], ascending=[True, False, True])
    rows = []
    for tid, g in d.groupby("tid", sort=False):
        seen, j = set(), 0
        for r in g.head(k).itertuples(index=False):
            for smi in products(r.smiles, r.paths):
                key = Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
                if key in seen or j >= 25:
                    continue
                seen.add(key)
                j += 1
                rows.append((tid, j, smi))
    pd.DataFrame(rows, columns=["id", "rank", "candidate"]).to_csv(path, index=False)


def main() -> int:
    src = Path(sys.argv[1])
    cache = src / "features.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        df["paths"] = df.paths.map(tuple)
    else:
        df = build(src)
        df.to_parquet(cache)
    ps, nps = df[df.set == "pseudo"], df[df.set == "np"]
    res = {
        "candidates_median": {
            s: float(df[df.set == s].groupby("tid").size().median()) for s in ("np", "pseudo")
        }
    }
    # val_np: everything fitted on all pseudo targets
    prior = path_prior(ps)
    ps_full, np_full = add_prior(ps, prior), add_prior(nps, prior)
    b = fit_lr(ps_full)
    res["np"] = {k: evaluate(np_full, v) for k, v in rules(np_full, b).items()}
    # pseudo: two folds by target, fitted on the other fold
    tids = sorted(ps.tid.unique())
    fold = {t: i % 2 for i, t in enumerate(tids)}
    parts = defaultdict(list)
    for f in (0, 1):
        tr = ps[ps.tid.map(fold) != f]
        te = add_prior(ps[ps.tid.map(fold) == f], path_prior(tr))
        bb = fit_lr(add_prior(tr, path_prior(tr)))
        for k, v in rules(te, bb).items():
            parts[k].append((te, v))
    res["pseudo_2fold"] = {
        k: evaluate(pd.concat([t for t, _ in v]), np.concatenate([s for _, s in v]))
        for k, v in parts.items()
    }
    res["lr_coef"] = dict(
        zip([*FEATS, "mc_raw", "frag_adj_raw", "bias"], np.round(b, 3).tolist(), strict=True)
    )
    res["prior_top"] = dict(sorted(prior.items(), key=lambda kv: -kv[1])[:8])
    (HERE / "reach_by_rule.json").write_text(
        json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    # the rule for the harness run is chosen on the pseudo targets, not on val_np
    best = max(
        (k for k in res["pseudo_2fold"] if k != "mc (baseline)"),
        key=lambda k: res["pseudo_2fold"][k]["top5"],
    )
    R = rules(np_full, b)
    write_pred(np_full, R["mc (baseline)"], src / "pred_mc.csv")
    write_pred(np_full, R[best], src / "pred_best.csv")
    for s in ("np", "pseudo_2fold"):
        print(s)
        for k, v in res[s].items():
            print(f"  {k:26s} {v}")
    print("chosen on pseudo:", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
