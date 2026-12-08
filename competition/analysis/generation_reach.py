"""#78 の 4: どの候補源にもない正解を、#49 の生成規則(47 変換)で実際に作れるか。

構造だけで見た上限。正解の質量から各変換の質量変化を引いた質量(±3 mDa)にあるプールの構造を
すべて親にして(正解そのものは除く)、その変換をかけ、正解が出るかを見る。本番のチャネルは親を
スペクトルの類似度の上位 40 に絞るので、実際に届く数はこれ以下になる。

siteloc.py は #49 のブランチから取る:
    git show origin/exp/49-more-transforms:competition/kaggle/c2_tf/siteloc.py > <dir>/siteloc.py
python -m competition.analysis.generation_reach --siteloc <dir>/siteloc.py \
    --pool data/ext/pool_meta.parquet --answers <csv with id,smiles> --out <csv>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")
TOL = 0.003  # Da


def std_key(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol).split("-")[0] or None
    except Exception:  # noqa: BLE001
        return None


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("siteloc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reach(answers: pd.DataFrame, pool: pd.DataFrame, siteloc, tol: float = TOL) -> pd.DataFrame:
    deltas = siteloc.transform_deltas()
    pool = pool.sort_values("mass").reset_index(drop=True)
    mass = pool.mass.to_numpy()
    rows = []
    for a in answers.itertuples(index=False):
        mol = Chem.MolFromSmiles(a.smiles)
        if mol is None:
            continue
        key_a, m_a = std_key(a.smiles), Descriptors.ExactMolWt(mol)
        hits, tried = [], 0
        for t, d in deltas.items():
            lo, hi = np.searchsorted(mass, [m_a - d - tol, m_a - d + tol])
            for p in pool.iloc[lo:hi].itertuples(index=False):
                if p.key14 == key_a:
                    continue
                pm = Chem.MolFromSmiles(p.smiles)
                if pm is None:
                    continue
                tried += 1
                prods = siteloc.derivatives(pm, std_key, only={t}).get(t, {})
                if key_a in prods:
                    hits.append(f"{t}<-{p.smiles}")
                    break
        rows.append(
            dict(
                id=a.id,
                reachable=bool(hits),
                n_transforms=len(hits),
                parents_tried=tried,
                via=" | ".join(hits[:3]),
            )
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--siteloc", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--answers", type=Path, required=True, help="CSV with id, smiles")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    pool = pd.read_parquet(args.pool, columns=["key", "smiles", "mass"]).dropna()
    pool["key14"] = pool.key.str[:14]
    res = reach(pd.read_csv(args.answers), pool, load_module(args.siteloc))
    res.to_csv(args.out, index=False)
    print(f"reachable {int(res.reachable.sum())} / {len(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
