"""Issue #9: a gate that swaps rank 1 and rank 2 only when fragment evidence is strong.

Pre-registered plan (review conditions carried over):
  1. Pseudo-val = fold 1 molecules built like val_big, minus heldout_keys (contract 4).
     All learning / version choice / thresholds use it only.
  2. Minimal check (no learning): AUC of "intensity explained only by rank 2 minus only by
     rank 1" separating {rank 2 right} from {rank 1 right and rank 2 same formula}.
     Version (raw vs chance-normalised) is chosen on the pseudo-val, then checked once on
     val_big lib-absent. Withdraw if AUC < 0.65.
  3. Gate: gradient boosting on ~10 ranker-independent pair features (no provenance, no
     ranker score). Probabilities are prior-corrected for the public pipeline (odds x 0.53,
     rank2/rank1 ratio 0.15 vs 0.28 locally). Swap when corrected p > threshold, abstain when
     Tanimoto(rank1, rank2) >= boundary, at most 5 % of molecules, never when rank 1 has a
     strong library match (its own structure is the top neighbour with similarity >= 0.8).
     Threshold and boundary are chosen on out-of-fold pseudo-val predictions.
  4. Evaluate on val_big / val_np (lib-present, lib-absent): paired MRR differences and the
     precision rank2/(rank1+rank2) of the swaps (break-even after correction: 0.654).

Usage: python -m competition.analysis.rank12_gate --cv data/cv --exp-id 9-rank12-gate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.Descriptors import ExactMolWt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from competition.chem import formula_mass, neutral_mass
from competition.cv_data import BIG_ADDUCTS, EXCLUDED_BIG_LIBS, MAX_PPM, TEST_COLUMNS, metric_keys
from competition.cv_split import fold_of_key
from competition.cv_suite import SCENARIOS, ExclusionPolicy, heldout_keys
from competition.eval_impl import METRIC
from competition.gate.fragments import pair_features, prepare_peaks
from competition.local_baseline import AnalogRanker
from competition.spectra import take_rows
from harness.eval.run import ROOT, load_truth, write_metrics

SEED = 20261209
N_PSEUDO = 3000
PRIOR_RATIO = 0.15 / 0.28  # public pipeline rank2/rank1 vs local -> odds multiplier ~0.53
MAX_SWAP_SHARE = 0.05
LIB_PROTECT = 0.8
FEATURES = [
    "only",
    "expl_diff",
    "chance_diff",
    "expl1",
    "expl2",
    "log_nfrag_ratio",
    "tanimoto",
    "heavy_diff",
    "mode_pos",
]


# --- data -----------------------------------------------------------------------------------


def build_pseudo_val(cv: Path, train: Path) -> pd.DataFrame:
    meta = pd.read_parquet(cv / "meta.parquet")
    meta["mkey"] = metric_keys(meta, cv)
    held = heldout_keys(cv)
    fm = meta.molecular_formula.map(formula_mass).astype(float).values
    nm = np.array(
        [
            neutral_mass(mz, a) or np.nan
            for mz, a in zip(meta.precursor_mz, meta.adduct, strict=True)
        ]
    )
    pool = meta[
        ~meta.ingest_lib.isin(EXCLUDED_BIG_LIBS)
        & meta.adduct.isin(BIG_ADDUCTS)
        & meta.mkey.notna()
        & ~meta.mkey.isin(held)
        & (np.abs(nm - fm) / fm * 1e6 <= MAX_PPM)
    ]
    keys = pd.Series(pool.mkey.unique())
    keys = keys[keys.map(fold_of_key) == 1]
    rng = np.random.default_rng(SEED)
    chosen = set(
        rng.choice(keys.sort_values().values, size=min(N_PSEUDO, len(keys)), replace=False)
    )
    pool = pool[pool.mkey.isin(chosen)]
    rows = []
    for key, grp in pool.groupby("mkey", sort=True):
        libs = sorted(grp.ingest_lib.unique())
        lib = libs[rng.integers(len(libs))]
        g = grp[grp.ingest_lib == lib]
        for adduct in BIG_ADDUCTS:
            cand = g.index[g.adduct == adduct]
            if len(cand):
                rows.append((int(cand[rng.integers(len(cand))]), key, lib))
    info = pd.DataFrame(rows, columns=["row_id", "mkey", "query_lib"])
    q = take_rows(train, info.row_id.values, TEST_COLUMNS)
    q["molecule_id"] = "ps_" + info.mkey.values
    q["mkey"] = info.mkey.values
    q["query_lib"] = info.query_lib.values
    q["inchikey14"] = meta.loc[info.row_id.values, "inchikey14"].values
    q["answer"] = meta.loc[info.row_id.values, "normalized_smiles"].values
    return q


def load_set(cv: Path, name: str) -> pd.DataFrame:
    q = pd.read_parquet(cv / "sets" / f"{name}_queries.parquet")
    truth = load_truth(cv / "sets" / f"{name}_truth.csv")
    q["answer"] = q.molecule_id.map(truth)
    return q


# --- per-molecule pairs -------------------------------------------------------------------------


def pairs_for(ranker: AnalogRanker, policy, q: pd.DataFrame, scenario: str) -> pd.DataFrame:
    neigh: dict[str, dict[str, float]] = {}
    qq = q.reset_index(drop=True)
    for _, qi, keys, sims in ranker.neighbours(qq, [scenario], policy):
        best = neigh.setdefault(qq.molecule_id[qi], {})
        for k, s in zip(keys, sims, strict=True):
            if k is not None and s > best.get(k, 0.0):
                best[k] = float(s)
    out = []
    gen = ranker._gen
    key_of = getattr(ranker, "_key_of", None)
    if key_of is None:
        key_of = ranker._key_of = {v: k for k, v in ranker.smiles_of.items()}
    for mol, grp in qq.groupby("molecule_id", sort=True):
        ms = [neutral_mass(a, b) for a, b in zip(grp.precursor_mz, grp.adduct, strict=True)]
        ms = [x for x in ms if x]
        nb = neigh.get(mol, {})
        lst = ranker._score(float(np.median(ms)) if ms else None, nb)
        ans = grp.answer.iloc[0]
        rank = METRIC.rank_of_answer(lst, ans) if lst else None
        rec = {"molecule_id": mol, "list": lst, "rank": rank, "answer": ans}
        if len(lst) >= 2:
            spectra = []
            for mz, it, p, md in zip(
                grp.ms2_mzs,
                grp.ms2_normalized_intensities,
                grp.precursor_mz,
                grp.ionization_mode,
                strict=True,
            ):
                pmz, pit = prepare_peaks(mz, it, float(p))
                spectra.append((pmz, pit, md))
            f = pair_features(spectra, lst[0], lst[1])
            m1, m2 = Chem.MolFromSmiles(lst[0]), Chem.MolFromSmiles(lst[1])
            tan = (
                DataStructs.TanimotoSimilarity(gen.GetFingerprint(m1), gen.GetFingerprint(m2))
                if m1 and m2
                else 1.0
            )
            k1 = key_of.get(lst[0])
            top = max(nb.items(), key=lambda kv: kv[1]) if nb else (None, 0.0)
            rec.update(
                {
                    "only": f["only_diff"],
                    "only_norm": f["only_diff_norm"],
                    "expl_diff": f["expl_diff"],
                    "expl_diff_norm": f["expl_diff_norm"],
                    "chance_diff": f["chance_diff"],
                    "expl1": f["expl1"],
                    "expl2": f["expl2"],
                    "log_nfrag_ratio": f["log_nfrag_ratio"],
                    "tanimoto": tan,
                    "heavy_diff": float(m2.GetNumHeavyAtoms() - m1.GetNumHeavyAtoms())
                    if m1 and m2
                    else 0.0,
                    "mode_pos": float(grp.ionization_mode.iloc[0] == "positive"),
                    "same_formula": abs(ExactMolWt(m1) - ExactMolWt(m2)) < 1e-4
                    if m1 and m2
                    else False,
                    "lib_protected": bool(top[0] == k1 and top[1] >= LIB_PROTECT),
                }
            )
        out.append(rec)
    df = pd.DataFrame(out)
    df["r1"] = df["rank"] == 1
    df["r2"] = df["rank"] == 2
    return df


# --- gate ---------------------------------------------------------------------------------------


def corrected(p: np.ndarray) -> np.ndarray:
    odds = PRIOR_RATIO * p / np.clip(1 - p, 1e-9, None)
    return odds / (1 + odds)


def apply_gate(df: pd.DataFrame, p_corr: np.ndarray, thr: float, bound: float) -> np.ndarray:
    ok = (
        df.tanimoto.notna().values
        & (p_corr > thr)
        & (df.tanimoto.values < bound)
        & ~df.lib_protected.fillna(True).values.astype(bool)
    )
    cap = int(MAX_SWAP_SHARE * len(df))
    if ok.sum() > cap:
        idx = np.flatnonzero(ok)
        keep = idx[np.argsort(-p_corr[idx])[:cap]]
        ok = np.zeros(len(df), dtype=bool)
        ok[keep] = True
    return ok


def gain(df: pd.DataFrame, swap: np.ndarray, prior: float = 1.0) -> float:
    """Net change in MRR count units; prior scales the value of r2 hits (deployment view)."""
    return float(0.5 * (prior * (df.r2.values & swap).sum() - (df.r1.values & swap).sum()))


def fit_gate(ps: pd.DataFrame, feats: list[str]):
    d = ps[(ps.r1 | ps.r2) & ps.tanimoto.notna()].copy()
    X, y, g = d[feats].values, d.r2.values.astype(int), d.molecule_id.values
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05, random_state=0
        )
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    full = ps.copy()
    full["p_oof"] = np.nan
    full.loc[d.index, "p_oof"] = oof
    p = corrected(full.p_oof.fillna(0).values)
    best = (-1e9, None, None)
    for thr in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        for bound in (0.6, 0.7, 0.8, 0.9, 1.01):
            sw = apply_gate(full, p, thr, bound)
            g_ = gain(full, sw, PRIOR_RATIO)
            if g_ > best[0]:
                best = (g_, thr, bound)
    model = HistGradientBoostingClassifier(
        max_depth=3, max_iter=200, learning_rate=0.05, random_state=0
    ).fit(X, y)
    return model, best[1], best[2], float(roc_auc_score(y, oof)), best[0]


def swapped_rr(df: pd.DataFrame, swap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def rr(r):
        return 1.0 / r if r and r <= 25 else 0.0

    base = np.array([rr(r) for r in df["rank"]])
    new = base.copy()
    for i in np.flatnonzero(swap):
        r = df["rank"].iloc[i]
        new[i] = 1.0 if r == 2 else (0.5 if r == 1 else base[i])
    return base, new


def bootstrap(d: np.ndarray, n: int = 5000):
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float(m.std())


def auc_min_check(df: pd.DataFrame, col: str) -> tuple[float, int, int]:
    pos = df[df.r2 & ~df.r1]
    neg = df[df.r1 & df.same_formula.fillna(False).astype(bool)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), len(pos), len(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos[col].values, neg[col].values]
    return float(roc_auc_score(y, s)), len(pos), len(neg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, default=Path("data/cv"))
    ap.add_argument("--exp-id", default="9-rank12-gate")
    args = ap.parse_args(argv)
    cv, train = args.cv, args.cv.parent / "train.parquet"
    out = ROOT / "experiments" / args.exp_id
    (out / "artifacts").mkdir(parents=True, exist_ok=True)

    ranker = AnalogRanker(cv)
    policy = ExclusionPolicy.from_cv_dir(cv)
    L: list[str] = []
    scores: dict[str, float] = {}

    print("[gate] pseudo-val ...", flush=True)
    ps = pairs_for(ranker, policy, build_pseudo_val(cv, train), "lib-absent")
    ps.drop(columns=["list"]).to_parquet(out / "artifacts" / "pseudo_pairs.parquet")

    # step 2: minimal check, version choice on pseudo-val
    auc_raw, npos, nneg = auc_min_check(ps, "only")
    auc_norm, _, _ = auc_min_check(ps, "only_norm")
    version = "only_norm" if auc_norm > auc_raw else "only"
    L += [
        "## 1. 最小確認(学習なし、片方だけが説明する強度の差の AUC)\n",
        f"疑似 val(fold 1、lib-absent): 正例 {npos} / 負例 {nneg}。"
        f"AUC 生 = {auc_raw:.3f}、偶然補正 = {auc_norm:.3f} → **採る版: {version}**\n",
    ]
    scores.update({"pseudo/auc_raw": auc_raw, "pseudo/auc_norm": auc_norm})

    print("[gate] val sets ...", flush=True)
    evals = {}
    for name in ("val_big", "val_np"):
        q = load_set(cv, name)
        for sc in SCENARIOS:
            evals[(name, sc)] = pairs_for(ranker, policy, q, sc)
    auc_vb, vpos, vneg = auc_min_check(evals[("val_big", "lib-absent")], version)
    L.append(
        f"val_big lib-absent で1回だけ確認({version}): 正例 {vpos} / 負例 {vneg}、"
        f"**AUC = {auc_vb:.3f}**(撤退基準 < 0.65)\n"
    )
    scores["val_big/lib-absent/auc_min_check"] = auc_vb
    withdrawn = not (auc_vb >= 0.65)

    feats = [version if f == "only" else f for f in FEATURES]
    model, thr, bound, oof_auc, ps_gain = fit_gate(ps, feats)
    L += [
        "\n## 2. ゲート(疑似 val で学習・閾値決定)\n",
        f"特徴量: {', '.join(feats)}。OOF AUC = {oof_auc:.3f}。選んだ閾値(補正後 p)= {thr}、"
        f"Tanimoto 境界 = {bound}、疑似 val での補正後の利得 = {ps_gain:+.1f}(分子単位)\n",
    ]
    scores.update(
        {
            "gate/oof_auc": oof_auc,
            "gate/threshold": float(thr or 0),
            "gate/tanimoto_bound": float(bound or 0),
        }
    )

    L += [
        "\n## 3. 評価(val は評価だけに使用)\n",
        "| セット | シナリオ | n | 入れ替え | rank2 正解 | rank1 正解 | 精度 r2/(r1+r2) | "
        "精度 r2/入れ替え | ΔMRR [95%区間] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    deltas = {}
    for (name, sc), df in evals.items():
        X = df[feats].astype(float).fillna(0).values
        p = corrected(model.predict_proba(X)[:, 1])
        p[df.tanimoto.isna().values] = 0
        sw = apply_gate(df, p, thr, bound)
        b, n = swapped_rr(df, sw)
        lo, hi, sd = bootstrap(n - b)
        n2, n1 = int((df.r2.values & sw).sum()), int((df.r1.values & sw).sum())
        prec = n2 / (n1 + n2) if (n1 + n2) else float("nan")
        prec_sw = n2 / sw.sum() if sw.sum() else float("nan")
        deltas[(name, sc)] = (n - b).mean()
        L.append(
            f"| {name} | {sc} | {len(df)} | {int(sw.sum())} | {n2} | {n1} | {prec:.3f} | "
            f"{prec_sw:.3f} | {(n - b).mean():+.4f} [{lo:+.4f}, {hi:+.4f}] |"
        )
        scores.update(
            {
                f"{name}/{sc}/swaps": float(sw.sum()),
                f"{name}/{sc}/precision": prec,
                f"{name}/{sc}/delta_mrr": float((n - b).mean()),
                f"{name}/{sc}/delta_sigma": sd,
            }
        )
    cv_delta = float(np.mean([deltas[("val_big", sc)] for sc in SCENARIOS]))
    L.append(f"\n**cv の差**: {cv_delta:+.4f}。撤退(最小確認): {'該当' if withdrawn else '非該当'}")
    text = "\n".join(L)
    (out / "results.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    base_cv = json.loads(
        (ROOT / "experiments/3-local-cv-baseline/metrics.json").read_text("utf-8")
    )["cv"]
    write_metrics(
        args.exp_id,
        METRIC,
        base_cv + cv_delta,
        scores,
        "cv = PR #16 baseline cv + gate delta (val_big mean of scenarios)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
