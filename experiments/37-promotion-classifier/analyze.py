"""Promotion classifier: train on enveda-180 matches, evaluate on val_np (Issue #37).

    python experiments/37-promotion-classifier/analyze.py <kernel_output_dir> [<artifacts_dir>]

One sample per (molecule, scenario) whose best library structure has cosine >= MIN_COS; label =
the best structure is the answer. closed keeps the library as is, open drops the answer's rows,
so open samples are the Class 2 case (answer has no library spectrum). Hyperparameters are
chosen by grouped CV on the training split only. Writes clf_table.json next to the inputs and,
if an artifacts dir is given, harness CSVs for the closed scenario.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

MIN_COS = 0.5
RULE = 0.80
FEATURES = [
    "cos",
    "matched",
    "log_rows",
    "gap2",
    "gap_same_formula",
    "n_same_formula",
    "n_near",
    "log_structures",
    "orbitrap",
    "q_hit_frac",
    "q_mean",
    "abs_ppm",
    "cos2_matched",
]


def features(m: dict, rows: list[dict]) -> list[float]:
    t, alts = rows[0], rows[1:]
    same = [a["cos"] for a in alts if a["formula"] == t["formula"]]
    inst = str(t["instrument"]).lower()
    return [
        t["cos"],
        t["matched"],
        np.log1p(t["n_rows"]),
        t["cos"] - (alts[0]["cos"] if alts else 0.0),
        t["cos"] - (max(same) if same else 0.0),
        len(same),
        sum(a["cos"] >= t["cos"] - 0.05 for a in alts),
        np.log1p(m["n_structures"]),
        float("qft" in inst or "orbi" in inst or "ft" in inst),
        t["q_hit"] / max(m["n_query"], 1),
        t["q_mean"],
        abs(t["ppm"]),
        alts[0]["matched"] if alts else 0,
    ]


def samples(match: dict) -> dict:
    X, y, g, sc, mid_ = [], [], [], [], []
    for mid, m in match.items():
        for s in ("closed", "open"):
            rows = m[s]
            if not rows or rows[0]["cos"] < MIN_COS:
                continue
            X.append(features(m, rows))
            y.append(rows[0]["key"] == m["truth"])
            g.append(mid)
            sc.append(s)
            mid_.append(mid)
    return dict(X=np.array(X, float), y=np.array(y), g=np.array(g), sc=np.array(sc), mid=mid_)


def make(kind: str, p: dict):
    if kind == "logreg":
        return LogisticRegression(max_iter=5000, C=p["C"])
    return HistGradientBoostingClassifier(
        max_depth=p["depth"], max_iter=p["iter"], learning_rate=0.05, random_state=0
    )


GRID = {
    "logreg": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "gbm": [{"depth": d, "iter": n} for d in (2, 3, 4) for n in (100, 300)],
}


def fit_predict(kind, p, Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = make(kind, p).fit((Xtr - mu) / sd, ytr)
    return clf.predict_proba((Xte - mu) / sd)[:, 1]


def choose(kind: str, tr: dict) -> dict:
    best, best_auc = None, -1.0
    for p in GRID[kind]:
        pr = np.zeros(len(tr["y"]))
        for a, b in GroupKFold(5).split(tr["X"], tr["y"], tr["g"]):
            pr[b] = fit_predict(kind, p, tr["X"][a], tr["y"][a], tr["X"][b])
        auc = roc_auc_score(tr["y"], pr)
        if auc > best_auc:
            best, best_auc = p, auc
    return dict(params=best, cv_auc=best_auc)


def ops(ev: dict, score: np.ndarray, thr: float) -> dict:
    pro = score >= thr
    cl, op = ev["sc"] == "closed", ev["sc"] == "open"
    return dict(
        closed_right=int((pro & cl & ev["y"]).sum()),
        closed_wrong=int((pro & cl & ~ev["y"]).sum()),
        open_false=int((pro & op).sum()),
        promotions=int(pro.sum()),
    )


def at_count(ev: dict, score: np.ndarray, k: int) -> dict:
    thr = np.sort(score)[::-1][k - 1] if k > 0 else np.inf
    return ops(ev, score, thr)


def thr_matching_rule(tr: dict, score: np.ndarray) -> float:
    """Threshold whose open false-promotion count on the training split equals the rule's."""
    op = tr["sc"] == "open"
    k = int((tr["X"][op, 0] >= RULE).sum())
    s = np.sort(score[op])[::-1]
    return float(s[k - 1]) if k > 0 else float("inf")


def size(x: dict) -> dict:
    return dict(samples=len(x["y"]), positives=int(x["y"].sum()), molecules=len(set(x["g"])))


def main(d: Path, art: Path | None) -> dict:
    tr = samples(json.loads((d / "match_train.json").read_text(encoding="utf-8")))
    match_ev = json.loads((d / "match_eval.json").read_text(encoding="utf-8"))
    ev = samples(match_ev)
    out = {
        "train": size(tr),
        "eval": size(ev),
        "auc_cos_only": {
            "train": float(roc_auc_score(tr["y"], tr["X"][:, 0])),
            "eval": float(roc_auc_score(ev["y"], ev["X"][:, 0])),
        },
        "rule_080_eval": ops(ev, ev["X"][:, 0], RULE),
        "models": {},
    }
    k_rule = out["rule_080_eval"]["promotions"]
    scores = {}
    for kind in ("logreg", "gbm"):
        ch = choose(kind, tr)
        tr_pred = np.zeros(len(tr["y"]))
        for a, b in GroupKFold(5).split(tr["X"], tr["y"], tr["g"]):
            tr_pred[b] = fit_predict(kind, ch["params"], tr["X"][a], tr["y"][a], tr["X"][b])
        thr = thr_matching_rule(tr, tr_pred)
        s = fit_predict(kind, ch["params"], tr["X"], tr["y"], ev["X"])
        scores[kind] = s
        boot = []
        rng = np.random.default_rng(0)
        mids = np.array(sorted(set(ev["g"])))
        for _ in range(2000):  # molecule-level bootstrap of the AUC gain over cosine alone
            cnt = {m: 0 for m in mids}
            for m in rng.choice(mids, size=len(mids), replace=True):
                cnt[m] += 1
            w = np.array([cnt[m] for m in ev["g"]], float)
            if len(set(ev["y"][w > 0])) < 2:
                continue
            boot.append(
                roc_auc_score(ev["y"], s, sample_weight=w)
                - roc_auc_score(ev["y"], ev["X"][:, 0], sample_weight=w)
            )
        out["models"][kind] = dict(
            choice=ch,
            auc_eval=float(roc_auc_score(ev["y"], s)),
            auc_gain_vs_cos=dict(
                mean=float(np.mean(boot)),
                lo=float(np.quantile(boot, 0.025)),
                hi=float(np.quantile(boot, 0.975)),
            ),
            at_rule_count=at_count(ev, s, k_rule),
            at_train_matched_threshold=dict(threshold=thr, **ops(ev, s, thr)),
        )
    if art is not None:
        write_harness(match_ev, ev, scores["gbm"], art, out["models"]["gbm"])
    return out


def write_harness(match_ev: dict, ev: dict, s: np.ndarray, art: Path, res: dict) -> None:
    """Closed scenario: library ranking; a non-promoted best structure goes to rank 2 behind a
    placeholder (the pipeline's own rank 1 is not available leak-free). Rule and model."""
    art.mkdir(parents=True, exist_ok=True)
    thr = res["at_train_matched_threshold"]["threshold"]
    trip = zip(ev["mid"], s, ev["sc"], strict=True)
    prom_model = {m: v >= thr for m, v, c in trip if c == "closed"}
    truth, preds = [], {"rule": [], "model": []}
    for mid, m in match_ev.items():
        rows = m["closed"]
        ans = next((r["smiles"] for r in rows if r["key"] == m["truth"]), None)
        truth.append((mid, ans or "[He]"))
        lib = [r["smiles"] for r in rows]
        for arm, ok in (
            ("rule", bool(rows) and rows[0]["cos"] >= RULE),
            ("model", prom_model.get(mid, False)),
        ):
            lst = lib if ok else ["[Ne]"] + lib
            preds[arm] += [(mid, i + 1, x) for i, x in enumerate(lst[:25])]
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
    res = main(d, Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    (d / "clf_table.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
