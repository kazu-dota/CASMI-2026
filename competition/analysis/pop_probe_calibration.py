"""#76 のプローブの読み方の目安: 正解がどんな分子なら、プローブは何点になるか。

正解の集合を仮に作り(知識表から抽出)、質量に 2 ppm の誤差を足して、本番と同じ `pop_probe.rank`
で並べる。一致は知識表の InChIKey14 で判定する(評価ハーネスの互変異性体の正規化はしない、目安)。

python -m competition.analysis.pop_probe_calibration --np-table data/ext/natural_products.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition import pop_probe


def mrr(answers: pd.DataFrame, table: pd.DataFrame, rng: np.random.Generator) -> float:
    noisy = answers.mono_mass.to_numpy() * (1 + rng.normal(0, 2e-6, len(answers)))
    masses = pd.Series(noisy, index=answers.ik14.to_numpy())
    key_of = dict(zip(table.smiles, table.ik14, strict=True))
    ranked = pop_probe.rank(masses, table)
    rr = []
    for k, cands in ranked.items():
        keys = [key_of[s] for s in cands]
        rr.append(1 / (keys.index(k) + 1) if k in keys else 0.0)
    return float(np.mean(rr))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--np-table", type=Path, required=True)
    p.add_argument("--n", type=int, default=2000)
    args = p.parse_args(argv)
    cols = [*pop_probe.TABLE_COLUMNS, "in_casmi_train"]
    raw = pd.read_parquet(args.np_table, columns=cols).drop_duplicates("ik14")
    table = pop_probe.prepare_table(raw)
    table = table[~table.smiles.duplicated()].reset_index(drop=True)
    rng = np.random.default_rng(0)
    pool = raw[
        (~raw.in_casmi_train.astype(bool))
        & raw.mono_mass.between(150, 1200)
        & raw.ik14.isin(table.ik14)
    ].assign(subs=lambda d: d.pubchem_substances.fillna(0))
    print("| 正解の集合(train 外、質量 150〜1200) | 件数 | MRR |")
    print("|---|---:|---:|")
    for label, thr in [("知識表から無作為", 0), ("登録数 ≥ 10", 10), ("登録数 ≥ 100", 100)]:
        s = pool[pool.subs >= thr]
        s = s.sample(min(args.n, len(s)), random_state=0)
        print(f"| {label} | {len(s)} | {mrr(s, table, rng):.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
