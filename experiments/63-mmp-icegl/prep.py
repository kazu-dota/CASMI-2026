"""Issue #63, step 1: the union of the #49 candidates and the #61 rule candidates, and the list of
candidates that still need an ICEBERG / GLACIER score.

    uv run --with rdkit --with pandas --with pyarrow python experiments/63-mmp-icegl/prep.py \
        --c2 c2.json --fwd fwd_scores.json --truth cv_out/truth.csv --meta data/cv/meta.parquet \

Writes OUT/union.json (per molecule: the #49 candidates, the new rule candidates, both in the
parent-cosine order) and OUT/need.json (molecule -> SMILES to score for arm A and arm B).
Nothing here looks at the answers except to drop the answer structures of val_np / val_big from
the rules' source library (as in #61) and from nothing else.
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
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from competition import mmp_rules  # noqa: E402

RDLogger.DisableLog("rdApp.*")
N_PARENTS = 40  # parents that get the rules (as in #61)
K_A = 30  # arm A: the first K_A of the union are scored
K_B_BASE = 30  # arm B: the first 30 of #49 (already scored) ...
K_B_NEW = 15  # ... plus the first 15 of the new candidates
NEW_KEEP = 60  # new candidates kept per molecule
_TAUT = rdMolStandardize.TautomerEnumerator()


def std_key(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def taut_key(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    try:
        return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] if m is not None else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--c2", type=Path, required=True)
    p.add_argument("--fwd", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--rules-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    c2 = json.loads(args.c2.read_text(encoding="utf-8"))
    fwd = json.loads(args.fwd.read_text(encoding="utf-8"))
    tr = pd.read_csv(args.truth, dtype=str)
    meta = pd.read_parquet(args.meta, columns=["inchikey14", "normalized_smiles"])
    meta = meta.drop_duplicates("inchikey14")
    smiles_of = dict(zip(meta.inchikey14, meta.normalized_smiles, strict=True))
    rules = pickle.loads(args.rules_cache.read_bytes())
    print("rules", sum(len(v) for v in rules.values()), flush=True)

    parent_mass: dict[str, float] = {}
    union, need = {}, {}
    n_new_tot = 0
    for mid in tr.molecule_id:
        m = c2.get(mid)
        if m is None or not m["cands"]:
            continue
        base = [
            dict(
                smiles=c["smiles"],
                ps=c["cos"] + 1e-3 * np.log1p(c["n_par"]),
                key=c["key"],
                src="base",
            )
            for c in m["cands"]
        ]
        base_all = set(m["cand_iks"])
        new: dict[str, dict] = {}
        for par in m["parents"][:N_PARENTS]:
            ps = smiles_of.get(par["ik"])
            if ps is None:
                continue
            if par["ik"] not in parent_mass:
                parent_mass[par["ik"]] = Descriptors.ExactMolWt(Chem.MolFromSmiles(ps))
            nd = m["mass"] - parent_mass[par["ik"]]
            if abs(nd) < 0.5 or abs(nd) > 400:
                continue
            for k, smi in mmp_rules.apply(ps, nd, rules).items():
                if k in base_all:
                    continue
                sc = par["cos"] + 1e-3 * np.log1p(1)
                if k not in new or sc > new[k]["ps"]:
                    new[k] = dict(smiles=smi, ps=sc, parent=par["ik"], src="new")
        new_l = sorted(new.values(), key=lambda x: -x["ps"])[:NEW_KEEP]
        base_keys = {b["key"] for b in base}
        seen, kept = set(), []
        for x in new_l:
            x["key"] = taut_key(x["smiles"])
            if x["key"] is None or x["key"] in base_keys or x["key"] in seen:
                continue
            seen.add(x["key"])
            kept.append(x)
        n_new_tot += len(kept)
        merged = sorted(base + kept, key=lambda x: -x["ps"])  # stable: base first on ties
        union[mid] = dict(base=base, new=kept, union=merged, mass=m["mass"])
        have = set((fwd.get(mid) or {}).get("ice") or {}) & set(
            (fwd.get(mid) or {}).get("gl") or {}
        )
        want = [x["smiles"] for x in merged[:K_A]] + [x["smiles"] for x in kept[:K_B_NEW]]
        want += [x["smiles"] for x in base[:K_B_BASE]]
        todo = list(dict.fromkeys(s for s in want if s not in have))
        if todo:
            need[mid] = todo
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "union.json").write_text(json.dumps(union), encoding="utf-8")
    (args.out / "need.json").write_text(json.dumps(need), encoding="utf-8")
    print(
        f"molecules {len(union)}, new candidates kept {n_new_tot}, "
        f"molecules to score {len(need)}, smiles to score {sum(map(len, need.values()))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
