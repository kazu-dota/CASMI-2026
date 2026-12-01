"""Offline replay of the public pipeline's last stages on a pipeline-CV run (Issue #29).

A pipeline-CV run (competition/kaggle/pipeline-cv) leaves, in its cv_out directory, the truth, the
final and intermediate answer files, the virtual-tier records (vt_lists.json) and the evidence
table. With them, any post-processing that only re-orders or extends those lists can be measured
on the CPU without a Kaggle run.

`vt_merge` is the merge rule of the public virtual natural-product tier (ishankarnick, "CASMI26 |
LB 0.512 | Parent-spectrum evidence", Apache 2.0), copied without behavioural change so that rule
variants can be replayed (tests/test_pipeline_replay.py checks it against the embedded original).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from competition.chem import inchikey14

PUBLIC_VT_RULE = {
    "mode": "score",
    "c": 1.0,
    "c1": 1.5,
    "pmin": 1,
    "kmax": 1,
    "strat": "notrestpos",
    "fill": [3, 8],
    "cmp1": True,
}


def split(x: str) -> list[str]:
    return [t for t in str(x).split(";") if t][:25]


def read_lists(path: Path) -> dict[str, list[str]]:
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: split(x) for m, x in zip(sub.molecule_id, sub.smiles, strict=True)}


@dataclass
class Run:
    root: Path
    truth: dict[str, str]  # molecule_id -> metric key
    lists: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    vt: dict[str, dict] = field(default_factory=dict)
    library_max: dict[str, float] = field(default_factory=dict)
    all_positive: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path | str) -> Run:
        root = Path(root)
        t = pd.read_csv(root / "truth.csv", dtype=str)
        run = cls(root=root, truth=dict(zip(t.molecule_id, t.mkey, strict=True)))
        for p in sorted(root.glob("*.csv")):
            try:
                head = pd.read_csv(p, nrows=1, dtype=str)
            except Exception:
                continue
            if list(head.columns[:2]) == ["molecule_id", "smiles"]:
                run.lists[p.name] = read_lists(p)
        if (root / "vt_lists.json").is_file():
            run.vt = json.loads((root / "vt_lists.json").read_text())
        ev = root / "frozen_candidate_evidence.parquet"
        if ev.is_file():
            lm = pd.read_parquet(ev, columns=["molecule_id", "library_max"])
            run.library_max = lm.groupby("molecule_id").library_max.max().to_dict()
        te = root / "test.parquet"
        if te.is_file():
            q = pd.read_parquet(te, columns=["molecule_id", "ionization_mode"])
            pos = q.ionization_mode.astype(str).str.lower().str.startswith("pos")
            run.all_positive = q.assign(p=pos).groupby("molecule_id").p.all().to_dict()
        return run

    # --- metric -------------------------------------------------------------------------
    def ranks(self, lists: dict[str, list[str]]) -> dict[str, int | None]:
        """Rank of the answer (first occurrence of each metric key only, as eval_impl)."""
        out = {}
        for mid, target in self.truth.items():
            seen, rank, hit = set(), 0, None
            for smi in lists.get(mid, [])[:25]:
                key = inchikey14(smi)
                if key is not None and key in seen:
                    continue
                if key is not None:
                    seen.add(key)
                rank += 1
                if key == target:
                    hit = rank
                    break
            out[mid] = hit
        return out

    def rr(self, lists: dict[str, list[str]]) -> np.ndarray:
        r = self.ranks(lists)
        return np.array([1.0 / r[m] if r[m] else 0.0 for m in self.truth])

    def mrr(self, lists: dict[str, list[str]]) -> float:
        return float(self.rr(lists).mean())

    # --- the public VT stratum ----------------------------------------------------------------
    def stratum(self, rule: dict) -> set[str] | None:
        """Molecules the VT merge applies to (public 'restpos'/'notrestpos' rule)."""
        if not rule.get("strat"):
            return None
        final = self.lists.get("submission_before_vt.csv", {})
        pre = self.lists.get("submission_pre_apex_extlib.csv", {})
        cur = self.lists.get("submission_pre_uniq.csv", {}) if rule.get("cmp1") else {}

        def same(a, b):
            return (a[:1] == b[:1]) if rule.get("cmp1") else (a == b)

        rest = {
            m
            for m, x in final.items()
            if not self.library_max.get(m, 0.0) >= 0.825
            and same(pre.get(m, x), cur.get(m, x))
            and bool(self.all_positive.get(m, False))
        }
        return rest if rule["strat"] == "restpos" else set(final) - rest

    def replay_vt(self, rule: dict, base: str = "submission_before_vt.csv") -> dict[str, list[str]]:
        """Re-run the VT merge with another rule on the pipeline's pre-VT lists."""
        lists = self.lists[base]
        strat = self.stratum(rule)
        out = {}
        for mid, L in lists.items():
            d = self.vt.get(mid)
            if d is None or (strat is not None and mid not in strat):
                out[mid] = list(L)
                continue
            out[mid] = vt_merge(L, d, rule)
        return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Mean of b - a with a 95% interval over molecules."""
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return {
        "delta": float(d.mean()),
        "lo": float(np.quantile(boots, 0.025)),
        "hi": float(np.quantile(boots, 0.975)),
        "sd": float(boots.std()),
        "n_changed": int((d != 0).sum()),
        "n_up": int((d > 0).sum()),
        "n_down": int((d < 0).sum()),
    }


def vt_merge(tower: list[str], d: dict, rule: dict) -> list[str]:
    """Public VT merge rule ('score' / 'pos' modes), unchanged; source in the module docstring."""
    mode = rule["mode"]
    tk = d.get("tower_keys") or []
    have = {k for k in tk if k}
    triples = zip(d["smiles"], d["keys"], d["s"], strict=False)
    new = [(s, sc) for s, k, sc in triples if k not in have]
    L = list(tower)
    if not new or len(tk) != len(L):
        return L[:25]
    if mode == "pos":
        for p, (s, _) in zip(rule["positions"], new, strict=False):
            L.insert(min(p - 1, len(L)), s)
        return L[:25]
    if mode != "score":
        raise ValueError(mode)
    sd = d["fz_sd"] or 1.0
    tz = [((f - d["fz_mean"]) / sd if f is not None else -50.0) for f in d["tower_fz"]]
    out: list[str] = []
    i = j = n = 0
    while (i < len(L) or j < len(new)) and len(out) < 25:
        c = rule.get("c1", rule["c"]) if not out else rule["c"]
        if (
            j < len(new)
            and n < rule["kmax"]
            and len(out) + 1 >= rule["pmin"]
            and (i >= len(L) or new[j][1] > tz[i] + c)
        ):
            out.append(new[j][0])
            j += 1
            n += 1
        elif i < len(L):
            out.append(L[i])
            i += 1
        else:
            break
    if rule.get("fill"):
        f0, fn = rule["fill"]
        cut = f0 - 1
        for x in L[:2]:
            if x in out:
                cut = max(cut, out.index(x) + 1)
        head = out[:cut]
        hs = set(head)
        block = [x for x, _ in new[:fn] if x not in hs]
        bs = set(block)
        out = head + block + [x for x in out[cut:] + L if x not in bs and x not in hs]
        seen: set[str] = set()
        out = [x for x in out if not (x in seen or seen.add(x))][:25]
    return out
