"""#78 の 4(MMP): B の正解を、#61 の MMP 規則でプールのどれかの構造から作れるか(構造だけの上限)。

正解を1か所で切った (key, var) について、規則 var <-> b2 があり(train から集めた置き換え、
出現 3 以上)、key と b2 をつないだ親がプールにあれば届く。
規則の材料からは、調べる正解そのものを外す。

mmp_rules.py は #61 のブランチから取る:
    git show origin/exp/61-mmp-rules:competition/mmp_rules.py > <dir>/mmp_rules.py
python -m competition.analysis.mmp_reach --mmp-rules <dir>/mmp_rules.py \
    --meta data/cv/meta.parquet --pool data/ext/pool_meta.parquet \
    --answers <csv with id,smiles> ... --out-dir <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def ik14(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def reach(answers: pd.DataFrame, rules: dict, pool: set[str], mr) -> pd.DataFrame:
    rows = []
    for a in answers.itertuples(index=False):
        ka, via = ik14(a.smiles), ""
        for key, var in mr.cuts(a.smiles):
            for _, b2, n in rules.get(var, []):
                try:
                    par = Chem.molzip(Chem.MolFromSmiles(key), Chem.MolFromSmiles(b2))
                    Chem.SanitizeMol(par)
                    kp = Chem.MolToInchiKey(par)[:14]
                except Exception:  # noqa: BLE001
                    continue
                if kp != ka and kp in pool:
                    via = f"{b2}->{var} (n={n})"
                    break
            if via:
                break
        rows.append(dict(id=a.id, mmp_reachable=bool(via), via=via))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mmp-rules", type=Path, required=True)
    p.add_argument(
        "--meta", type=Path, required=True, help="data/cv/meta.parquet (train structures)"
    )
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    spec = importlib.util.spec_from_file_location("mmp_rules", args.mmp_rules)
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    sets = {f.stem: pd.read_csv(f) for f in args.answers}
    excl = {ik14(s) for df in sets.values() for s in df.smiles}
    meta = pd.read_parquet(args.meta, columns=["inchikey14", "normalized_smiles"])
    meta = meta.drop_duplicates("inchikey14")
    rules = mr.mine(
        meta[~meta.inchikey14.isin(excl)].normalized_smiles.dropna().tolist(), args.workers
    )
    pool = set(pd.read_parquet(args.pool, columns=["key"]).key.str[:14])
    out = {}
    for name, df in sets.items():
        r = reach(df, rules, pool, mr)
        r.to_csv(args.out_dir / f"{name}_mmp.csv", index=False)
        out[name] = f"{int(r.mmp_reachable.sum())} / {len(r)}"
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
