"""Compare ways of matching a molecule's spectra against same-formula isomers (Issue #55).

    uv run python experiments/55-ce-resolved/analyze.py <kernel output dir>

Reads groups.json (kernel kazu02/casmi26-isomer-groups): for each val_np answer that is in the
non-enveda library, the library structures with the same formula (the answer and its isomers),
their library spectra and the molecule's query spectra, with adduct, polarity, instrument and
collision energy (CE). Every method scores each member against the queries; we report where the
answer ranks inside its group (ties shared) and paired differences against the CE-merged
baseline. Nothing is fitted. Writes isomer_rank_by_method.json here and, for the harness,
truth_groups.csv and pred_<method>.csv (each group ranked by the method) into the kernel output dir.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOL = 0.01
CE_TOL = 10.0
TOPF = 10  # fragments followed along the CE axis


def prep(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 0.5)
    mz, it = mz[ok], np.sqrt(it[ok])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    return mz, it / (np.linalg.norm(it) or 1.0)


def cos(a, b):
    (m1, x), (m2, y) = a, b
    if len(m1) == 0 or len(m2) == 0:
        return 0.0
    lo = np.searchsorted(m2, m1 - TOL)
    hi = np.searchsorted(m2, m1 + TOL, "right")
    cand = sorted(
        ((x[i] * y[j], i, j) for i in range(len(m1)) for j in range(lo[i], hi[i])), reverse=True
    )
    ui, uj, tot = set(), set(), 0.0
    for v, i, j in cand:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            tot += v
    return tot


def merge(specs):
    """consensus of unit-norm spectra: peaks within TOL pooled, intensities summed, renormalised"""
    if not specs:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([s[0] for s in specs])
    it = np.concatenate([s[1] for s in specs])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    out_m, out_i = [], []
    for m, v in zip(mz, it, strict=True):
        if out_m and m - out_m[-1] <= TOL:
            w = out_i[-1] + v
            out_m[-1] = (out_m[-1] * out_i[-1] + m * v) / w
            out_i[-1] = w
        else:
            out_m.append(m)
            out_i.append(v)
    out_i = np.array(out_i)
    return np.array(out_m), out_i / (np.linalg.norm(out_i) or 1.0)


def ce_of(s):
    return float(np.mean(s["ce"])) if s["ce"] else None


def intensity_at(spec, mz):
    m, it = spec
    if len(m) == 0:
        return 0.0
    i = np.searchsorted(m, mz)
    best = 0.0
    for j in (i - 1, i):
        if 0 <= j < len(m) and abs(m[j] - mz) <= TOL:
            best = max(best, it[j])
    return best


def family(inst: str) -> str:
    s = inst.lower()
    if "orbitrap" in s or "ft" in s or "hcd" in s:
        return "orbitrap"
    if "tof" in s:
        return "tof"
    return "other"


# ---------- methods: member score from (query spectra, member spectra) ----------
def by_adduct(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["adduct"]].append(r)
    return d


def m_merged(Q, M, agg=np.mean):
    """CE-merged per adduct (the public pipeline's style), averaged over shared adducts"""
    qa, ma = by_adduct(Q), by_adduct(M)
    v = [cos(merge([r["s"] for r in qa[a]]), merge([r["s"] for r in ma[a]])) for a in qa if a in ma]
    return float(agg(v)) if v else 0.0


def m_pairmax(Q, M):
    ma = by_adduct(M)
    return max((cos(q["s"], r["s"]) for q in Q for r in ma.get(q["adduct"], [])), default=0.0)


def m_qmean(Q, M):
    """each query spectrum is evidence: best same-adduct match, averaged over query spectra"""
    ma = by_adduct(M)
    v = [
        max((cos(q["s"], r["s"]) for r in ma[q["adduct"]]), default=0.0)
        for q in Q
        if q["adduct"] in ma
    ]
    return float(np.mean(v)) if v else 0.0


def m_ce(Q, M, same_family=False):
    """CE-matched: each query spectrum against the member's same-adduct spectra within CE_TOL eV
    (same instrument family if asked); falls back to all same-adduct spectra when none is close"""
    ma = by_adduct(M)
    v = []
    for q in Q:
        rs = ma.get(q["adduct"], [])
        if not rs:
            continue
        qc = ce_of(q)
        close = [
            r
            for r in rs
            if qc is not None
            and ce_of(r) is not None
            and abs(ce_of(r) - qc) <= CE_TOL
            and (not same_family or family(r["inst"]) == family(q["inst"]))
        ]
        v.append(max(cos(q["s"], r["s"]) for r in (close or rs)))
    return float(np.mean(v)) if v else 0.0


def m_breakdown(Q, M):
    """breakdown curves: for the top fragments of the merged query, the share of each fragment's
    intensity at each query CE (shape along the CE axis), compared with the member's spectra at the
    nearest CE; None when the query or the member has <2 distinct CEs for the adduct"""
    qa, ma = by_adduct(Q), by_adduct(M)
    sims = []
    for a, qs in qa.items():
        qs = sorted((q for q in qs if ce_of(q) is not None), key=ce_of)
        rs = [r for r in ma.get(a, []) if ce_of(r) is not None]
        if len({ce_of(q) for q in qs}) < 2 or len({ce_of(r) for r in rs}) < 2:
            continue
        mq = merge([q["s"] for q in qs])
        frags = mq[0][np.argsort(-mq[1])[:TOPF]]
        near = []
        for q in qs:
            c = ce_of(q)
            near.append(min(rs, key=lambda r, c=c: abs(ce_of(r) - c)))
        for f in frags:
            a1 = np.array([intensity_at(q["s"], f) for q in qs])
            b1 = np.array([intensity_at(r["s"], f) for r in near])
            if a1.sum() <= 0:
                continue
            if b1.sum() <= 0:
                sims.append(0.0)
                continue
            sims.append(1 - 0.5 * np.abs(a1 / a1.sum() - b1 / b1.sum()).sum())
    return float(np.mean(sims)) if sims else None


def m_polsum(Q, M):
    """polarities as independent evidence: sum over polarities of the CE-merged score"""
    tot = 0.0
    for mode in ("positive", "negative"):
        q = [r for r in Q if r["mode"] == mode]
        m = [r for r in M if r["mode"] == mode]
        if q and m:
            tot += m_merged(q, m)
    return tot


# ---------- evaluation ----------
def place(scores, k=0):
    """(top-1 credit, expected reciprocal rank) of member k with ties shared"""
    s = np.asarray(scores, float)
    better = int((s > s[k] + 1e-12).sum())
    tie = int((np.abs(s - s[k]) <= 1e-12).sum())
    rr = float(np.mean([1 / (better + i) for i in range(1, tie + 1)]))
    return (1 / tie if better == 0 else 0.0), rr


def main() -> int:
    src = Path(sys.argv[1])
    raw = json.loads((src / "groups.json").read_text(encoding="utf-8"))
    res = defaultdict(dict)
    insts = defaultdict(int)
    order = defaultdict(list)  # method -> [(id, rank, smiles)]
    truth = []
    for mid, rec in raw.items():
        Q = [dict(q, s=prep(q["mz"], q["it"], q["prec"])) for q in rec["queries"]]
        mem = rec["members"]
        Ms = [[dict(r, s=prep(r["mz"], r["it"], r["prec"])) for r in m["spectra"]] for m in mem]
        for M in Ms:
            for r in M:
                insts[r["inst"]] += 1
        assert mem[0]["ik"] == rec["answer"]
        if not any(r["adduct"] in {q["adduct"] for q in Q} for r in Ms[0]):
            continue  # the answer has no library spectrum with a query adduct: no method can see it
        base = [m_merged(Q, M) for M in Ms]
        bd = [m_breakdown(Q, M) for M in Ms]
        meth = {
            "merged (baseline)": base,
            "merged_max": [m_merged(Q, M, agg=np.max) for M in Ms],
            "pairmax": [m_pairmax(Q, M) for M in Ms],
            "qmean": [m_qmean(Q, M) for M in Ms],
            "ce_matched": [m_ce(Q, M) for M in Ms],
            "ce_matched_same_family": [m_ce(Q, M, True) for M in Ms],
            "polarity_sum": [m_polsum(Q, M) for M in Ms],
            "merged+0.1*breakdown": [b + 0.1 * (x or 0.0) for b, x in zip(base, bd, strict=True)],
        }
        for name, sc in meth.items():
            res[name][mid] = place(sc)
            # ties broken against the answer (pessimistic), so the harness never flatters a method
            rank = sorted(range(len(mem)), key=lambda i, sc=sc: (-sc[i], i == 0, mem[i]["ik"]))
            order[name] += [(mid, j + 1, mem[i]["smiles"]) for j, i in enumerate(rank[:25])]
        truth.append((mid, mem[0]["smiles"]))
        res["_meta"][mid] = dict(
            size=len(mem),
            n_q=len(Q),
            breakdown_answer=bd[0] is not None,
            multi_ce=len({(q["adduct"], ce_of(q)) for q in Q}) > len({q["adduct"] for q in Q}),
        )
    meta = res.pop("_meta")
    mids = sorted(meta)
    out = {
        "molecules": len(mids),
        "group_size_median": float(np.median([meta[m]["size"] for m in mids])),
        "random_top1": round(float(sum(1 / meta[m]["size"] for m in mids)), 1),
        "molecules_with_multi_ce_query": sum(meta[m]["multi_ce"] for m in mids),
        "library_instruments_top": dict(sorted(insts.items(), key=lambda kv: -kv[1])[:8]),
        "methods": {},
    }
    b1 = np.array([res["merged (baseline)"][m][0] for m in mids])
    for name, d in res.items():
        t1 = np.array([d[m][0] for m in mids])
        rr = np.array([d[m][1] for m in mids])
        diff = t1 - b1
        out["methods"][name] = dict(
            top1=round(float(t1.sum()), 1),
            mrr=round(float(rr.mean()), 4),
            top1_vs_baseline=round(float(diff.sum()), 1),
            se=round(float(diff.std(ddof=1) * np.sqrt(len(diff))), 1) if len(diff) > 1 else None,
        )
        # subset where the query has several CEs for one adduct (where CE handling can matter)
        sub = [i for i, m in enumerate(mids) if meta[m]["multi_ce"]]
        out["methods"][name]["top1_multi_ce_subset"] = round(float(t1[sub].sum()), 1)
    pd.DataFrame(truth, columns=["id", "answer"]).to_csv(src / "truth_groups.csv", index=False)
    for name, rows in order.items():
        slug = name.split(" ")[0].replace("+", "_").replace("*", "").replace(".", "")
        pd.DataFrame(rows, columns=["id", "rank", "candidate"]).to_csv(
            src / f"pred_{slug}.csv", index=False
        )
    (HERE / "isomer_rank_by_method.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    df = pd.DataFrame(out["methods"]).T
    print({k: v for k, v in out.items() if k != "methods"})
    print(df.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
