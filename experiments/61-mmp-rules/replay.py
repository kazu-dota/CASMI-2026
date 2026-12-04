"""Issue #61: candidates from matched-pair rules, replayed on the #49 channel output (val_np, open).

    uv run python experiments/61-mmp-rules/replay.py --c2 c2.json --truth cv_out/truth.csv \
        --meta data/cv/meta.parquet --extra-truth data/cv/sets/val_big_truth.csv \
        --extra-truth data/cv/sets/val_np_truth.csv [--workers 16] [--dry-run]

c2.json is the per-molecule output of the #49 kernel (kazu02/casmi26-c2-tf): the modified-cosine
parents (top 200, the first 40 are used) and the candidates of the 47 hand-written transforms.
The rules are mined from the library structures that are not the answer of any val_np / val_big
molecule, with MIN_COUNT fixed before the run; each rule is applied to the parent whose mass
change equals the query mass minus the parent mass (+- 3 mDa). Candidates are ranked by the
parent's modified cosine (the `ps` arm), the same for the #49 candidates and the union, so
the two numbers are comparable. Nothing is tuned on the answers.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from competition import mmp_rules  # noqa: E402
from competition.eval_impl import METRIC  # noqa: E402
from harness.eval.run import write_metrics  # noqa: E402

RDLogger.DisableLog("rdApp.*")
N_PARENTS = 40
K = 25


def ik14(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def rr_at(scores: np.ndarray, t: int, k: int = K) -> float:
    better = int((scores > scores[t] + 1e-9).sum())
    ties = int((np.abs(scores - scores[t]) <= 1e-9).sum())
    return float(
        np.mean([1.0 / (better + j) if better + j <= k else 0.0 for j in range(1, ties + 1)])
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--c2", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--extra-truth", type=Path, action="append", default=[])
    p.add_argument("--rules-cache", type=Path, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--min-count", type=int, default=mmp_rules.MIN_COUNT)
    p.add_argument("--exp-id", default="61-mmp-rules")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    c2 = json.loads(args.c2.read_text(encoding="utf-8"))
    tr = pd.read_csv(args.truth, dtype=str)
    truth = dict(zip(tr.molecule_id, tr.normalized_smiles, strict=True))
    truth_ik = {m: ik14(s) for m, s in truth.items()}
    meta = pd.read_parquet(args.meta, columns=["inchikey14", "normalized_smiles"])
    meta = meta.drop_duplicates("inchikey14")
    smiles_of = dict(zip(meta.inchikey14, meta.normalized_smiles, strict=True))

    hidden = set(truth_ik.values())
    for f in args.extra_truth:
        hidden |= {ik14(s) for s in pd.read_csv(f, dtype=str)["answer"]}
    lib = [s for k, s in smiles_of.items() if k not in hidden]
    print(
        f"library {len(smiles_of)}; hidden answers excluded {len(smiles_of) - len(lib)}", flush=True
    )

    if args.rules_cache and args.rules_cache.exists():
        rules = pickle.loads(args.rules_cache.read_bytes())
    else:
        rules = mmp_rules.mine(lib, args.workers, args.min_count)
        if args.rules_cache:
            args.rules_cache.write_bytes(pickle.dumps(rules))
    # a cache mined at a lower count can be filtered to a higher one (sensitivity runs)
    rules = {a: [r for r in v if r[2] >= args.min_count] for a, v in rules.items()}
    rules = {a: v for a, v in rules.items() if v}
    n_rules = sum(len(v) for v in rules.values())
    print(
        f"rules {n_rules} over {len(rules)} variable fragments (count >= {args.min_count})",
        flush=True,
    )

    parent_mass: dict[str, float] = {}
    rows, base_preds, union_preds, how = [], {}, {}, {}
    for mid, m in c2.items():
        if mid not in truth:
            continue
        tk = truth_ik[mid]
        cands = {c["ik"]: (c["smiles"], c["cos"] + 1e-3 * np.log1p(c["n_par"])) for c in m["cands"]}
        base_all = set(m["cand_iks"]) | set(cands)
        new: dict[str, tuple[str, float, str]] = {}
        for par in m["parents"][:N_PARENTS]:
            ps = smiles_of.get(par["ik"])
            if ps is None:
                continue
            if par["ik"] not in parent_mass:
                parent_mass[par["ik"]] = Descriptors.ExactMolWt(Chem.MolFromSmiles(ps))
            need = m["mass"] - parent_mass[par["ik"]]
            if abs(need) < 0.5 or abs(need) > 400:
                continue
            for k, smi in mmp_rules.apply(ps, need, rules).items():
                if k not in base_all:
                    sc = par["cos"] + 1e-3 * np.log1p(1)
                    if k not in new or sc > new[k][1]:
                        new[k] = (smi, sc, par["ik"])
        base_list = sorted(cands.items(), key=lambda kv: -kv[1][1])
        union = {**{k: v for k, v in cands.items()}, **{k: v[:2] for k, v in new.items()}}
        union_list = sorted(union.items(), key=lambda kv: -kv[1][1])
        base_preds[mid] = [v[0] for _, v in base_list[:K]]
        union_preds[mid] = [v[0] for _, v in union_list[:K]]
        rows.append(
            dict(
                mid=mid,
                in_base=tk in base_all,
                in_new=tk in new,
                in_union=tk in base_all or tk in new,
                n_base=len(base_all),
                n_new=len(new),
            )
        )
        if tk in new and tk not in base_all:
            how[mid] = dict(truth=truth[mid], parent=smiles_of[new[tk][2]], cos=new[tk][1])

    df = pd.DataFrame(rows)
    n = len(df)
    res = dict(
        n=n,
        rules=n_rules,
        min_count=args.min_count,
        recall_base=float(df.in_base.mean()),
        recall_union=float(df.in_union.mean()),
        gained=int((df.in_union & ~df.in_base).sum()),
        n_base_median=float(df.n_base.median()),
        n_union_median=float((df.n_base + df.n_new).median()),
        n_new_median=float(df.n_new.median()),
        n_new_p90=float(df.n_new.quantile(0.9)),
        mrr_base=float(METRIC(base_preds, truth)["mrr@25"]),
        mrr_union=float(METRIC(union_preds, truth)["mrr@25"]),
        hit1_base=float(METRIC(base_preds, truth)["hit@1"]),
        hit1_union=float(METRIC(union_preds, truth)["hit@1"]),
    )
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if not args.dry_run:
        out = ROOT / "experiments" / args.exp_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(
            json.dumps(dict(summary=res, gained=how), indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        scores = {
            "mrr@25": res["mrr_union"],
            "hit@1": res["hit1_union"],
            "recall_union": res["recall_union"],
            "recall_base": res["recall_base"],
        }
        write_metrics(args.exp_id, METRIC, res["mrr_union"], scores, "ps arm over #49 + rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
