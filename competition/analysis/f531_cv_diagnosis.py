"""#78 の診断: f531 が25位以内に出せなかった正解は、どこで落ちたか(f531-CV の出力から、CPU のみ)。

入力は Kaggle `kazu02/casmi26-f531-cv` の出力 `cv_out/`(truth.csv、ranks.csv、weak_group.json、
e004_candidate_inputs.json、vt_lists.json、frozen_candidate_evidence.parquet、query_spectra.csv)と、
候補プールの `pool_meta.parquet`。

分子ごとに、最終リスト(submission.csv)で正解が25位以内になかったものを次に分ける:
- A1: 延長リストの 26〜200 位に正解がある。延長リストは、最終25件の後ろに f531 の内部の
      候補リスト(融合のあふれ・エンジン2・主エンジンの続き・PubChem 経路・VT)を
      順位の round-robin でつないだもの。ICE/GL に渡せば判定を受けられる
- A2: 延長リストの 200 位より後ろ、または内部リストにない。ただし正解はプールにあり、質量の窓に入る
      (取り出しの深さで落ちた)
- M:  正解の中性質量が、観測した前駆体と付加イオンから出した質量の窓
      (VT と同じ -3.0〜+4.6 ppm)から外れる
- B:  正解がプールにない(どの候補源にもない。生成で作るしかない)

python -m competition.analysis.f531_cv_diagnosis --cv-out <dir>/cv_out \
    --pool data/ext/pool_meta.parquet --np-table data/ext/natural_products.parquet \
    --exp-id 78-ab-diagnosis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from competition.chem import formula_mass, inchikey14, neutral_mass
from competition.eval_impl import METRIC
from harness.eval.run import ROOT, write_metrics

ERR_LO, ERR_HI = -3.0, 4.6  # ppm, (target - m) / m, the VT window of f531
EXTEND_TO = 200
SOURCES = ("fusion_overflow", "engine2", "main_tail", "pubchem", "vt")


def internal_lists(payload: dict, vt: dict, mid: str) -> dict[str, list[str]]:
    eng = payload.get("engine2", {}).get(mid) or {}
    pc = payload.get("pubchem", {}).get(mid) or {}
    return {
        "fusion_overflow": list(payload.get("fusion_overflow", {}).get(mid) or []),
        "engine2": list(eng.get("smiles") or []),
        "main_tail": list(payload.get("base_tail", {}).get(mid) or []),
        "pubchem": list(pc.get("pc") or []),
        "vt": list((vt.get(mid) or {}).get("smiles") or []),
    }


def extended(
    final: list[str], lists: dict[str, list[str]], key
) -> tuple[list[str], dict[str, str]]:
    """Final 25 keys, then the internal lists in round-robin rank order; one entry per key."""
    out, src, seen = [], {}, set()
    for s in final:
        k = key(s)
        if k and k not in seen:
            seen.add(k)
            out.append(k)
            src[k] = "final"
    depth = max((len(v) for v in lists.values()), default=0)
    for r in range(depth):
        for name in SOURCES:
            v = lists[name]
            if r < len(v):
                k = key(str(v[r]))
                if k and k not in seen:
                    seen.add(k)
                    out.append(k)
                    src[k] = name
    return out, src


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv-out", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--np-table", type=Path, required=True)
    p.add_argument("--exp-id", default="78-ab-diagnosis")
    args = p.parse_args(argv)
    d = args.cv_out

    truth = pd.read_csv(d / "truth.csv", dtype=str)
    ranks = pd.read_csv(d / "ranks.csv", dtype=str).set_index("molecule_id")
    final_rank = pd.to_numeric(ranks["submission.csv"], errors="coerce")
    weak = (
        set(json.loads((d / "weak_group.json").read_text()))
        if (d / "weak_group.json").exists()
        else set()
    )
    payload = json.loads((d / "e004_candidate_inputs.json").read_text())
    vt = json.loads((d / "vt_lists.json").read_text()) if (d / "vt_lists.json").exists() else {}
    sub = pd.read_csv(d / "submission.csv", dtype=str, keep_default_na=False)
    finals = dict(zip(sub.molecule_id, sub.smiles, strict=True))
    ev = pd.read_parquet(
        d / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"]
    )
    libmax = ev.groupby("molecule_id").library_max.max()
    q = pd.read_csv(d / "query_spectra.csv")

    pool = pd.read_parquet(args.pool, columns=["key", "src"])
    pool_keys = set(pool.key.str[:14])
    subs = (
        pd.read_parquet(args.np_table, columns=["ik14", "pubchem_substances"])
        .drop_duplicates("ik14")
        .set_index("ik14")
        .pubchem_substances.fillna(0)
    )

    std: dict[str, tuple[str | None, str | None]] = {}
    metric: dict[str, str | None] = {}

    def std_key(s: str) -> tuple[str | None, str | None]:
        """(standard InChIKey14, formula); cheap"""
        if s not in std:
            m = Chem.MolFromSmiles(s) if s else None
            std[s] = (
                (Chem.MolToInchiKey(m)[:14] or None, rdMolDescriptors.CalcMolFormula(m))
                if m is not None
                else (None, None)
            )
        return std[s]

    rows = []
    for t in truth.itertuples(index=False):
        mid, ans = t.molecule_id, t.mkey

        def key(s: str, target_formula: str = t.formula) -> str | None:
            """The metric key (tautomer-canonical) only for candidates with the answer's formula:
            tautomers share a formula, so other candidates can never match the answer."""
            k, f = std_key(s)
            if f != target_formula or k is None:
                return k
            if s not in metric:
                metric[s] = inchikey14(s)
            return metric[s]

        r = final_rank.get(mid)
        lists = internal_lists(payload, vt, mid)
        ext, src = extended(finals.get(mid, "").split(";")[:25], lists, key)
        pos = ext.index(ans) + 1 if ans in ext else None
        m_ans = formula_mass(t.formula)
        qm = q[q.molecule_id == mid]
        obs = [neutral_mass(a, b) for a, b in zip(qm.precursor_mz, qm.adduct, strict=True)]
        obs = [x for x in obs if x]
        ppm = (np.median(obs) - m_ans) / m_ans * 1e6 if obs and m_ans else np.nan
        in_window = bool(ERR_LO <= ppm <= ERR_HI) if np.isfinite(ppm) else False
        in_pool = t.inchikey14 in pool_keys or ans in pool_keys
        if pd.notna(r):
            cls = "top25"
        elif pos is not None and pos <= EXTEND_TO:
            cls = "A1"
        elif not in_window:
            cls = "M"
        elif in_pool:
            cls = "A2"
        else:
            cls = "B"
        rows.append(
            dict(
                molecule_id=mid,
                final_rank=r,
                weak=mid in weak,
                library_max=float(libmax.get(mid, 0.0)),
                extended_rank=pos,
                extended_source=src.get(ans),
                extended_len=len(ext),
                **{f"in_{n}": any(key(str(s)) == ans for s in v) for n, v in lists.items()},
                ppm=ppm,
                in_window=in_window,
                in_pool=in_pool,
                pubchem_substances=float(subs.get(t.inchikey14, 0.0)),
                cls=cls,
            )
        )
    per = pd.DataFrame(rows)
    art = ROOT / "experiments" / args.exp_id / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    per.to_csv(art / "per_molecule.csv", index=False)

    def counts(df: pd.DataFrame) -> dict[str, int]:
        return {c: int((df.cls == c).sum()) for c in ("top25", "A1", "A2", "M", "B")}

    groups = {
        "all": per,
        "weak": per[per.weak],
        "nonweak": per[~per.weak],
        "lib_lt_0.825": per[per.library_max < 0.825],
    }
    table = {g: {"n": len(df), **counts(df)} for g, df in groups.items()}
    a1 = per[per.cls == "A1"]
    table["A1_extended_rank_quartiles"] = (
        {str(x): float(a1.extended_rank.quantile(x)) for x in (0.25, 0.5, 0.75)} if len(a1) else {}
    )
    table["A1_by_source"] = a1.extended_source.value_counts().to_dict()
    (art / "summary.json").write_text(
        json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(table, indent=1, ensure_ascii=False))

    preds = {mid: s.split(";")[:25] for mid, s in finals.items()}
    scores = METRIC(preds, dict(zip(truth.molecule_id, truth.normalized_smiles, strict=True)))
    flat = {f"f531/{k}": v for k, v in scores.items()}
    for g, c in table.items():
        if isinstance(c, dict) and "n" in c:
            flat.update({f"{g}/{k}": float(v) for k, v in c.items()})
    note = "f531 on external NP molecules not in train (references hidden); A1/A2/M/B of misses"
    write_metrics(args.exp_id, METRIC, flat[f"f531/{METRIC.name}"], flat, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
