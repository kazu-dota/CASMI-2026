"""テストはどの train の集合に似ているか(正解を使わない比較、#76)。

各集合の分子について、観測した前駆体から出した中性質量で次を数える:
- 質量の分布(p10 / p50 / p90)
- 天然物の知識表(LOTUS + NPAtlas)の構造が 10 ppm 以内に何件あるか(0 件の割合と中央値)
- enveda-180 に出てくる分子式の質量と 2 / 5 ppm で一致する割合(抜いた分子の式は参照から除く)

比べる集合: test / val_np(enveda-np-examples)/ enveda-180 から抜いた分子 / 知識表の天然物
(train 外、質量の分布をテストに合わせて抽出、2 ppm の誤差を足す)。

python -m competition.analysis.test_resemblance --data data \
    --np-table data/ext/natural_products.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition import pop_probe
from competition.chem import formula_mass

SPEC_COLS = ["molecule_id", "adduct", "precursor_mz"]


def within(sorted_ref: np.ndarray, masses: np.ndarray, ppm: float) -> np.ndarray:
    lo = np.searchsorted(sorted_ref, masses * (1 - ppm * 1e-6))
    hi = np.searchsorted(sorted_ref, masses * (1 + ppm * 1e-6))
    return hi - lo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="dir with test.parquet and cv/")
    p.add_argument("--np-table", type=Path, required=True)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    cols = ["inchikey14", "molecular_formula", "ingest_lib", "adduct", "precursor_mz"]
    meta = pd.read_parquet(args.data / "cv" / "meta.parquet", columns=cols)
    e180 = meta[meta.ingest_lib == "enveda-180"]
    hold = set(rng.choice(np.sort(e180.inchikey14.unique()), args.n, replace=False))
    ref_f = e180.loc[~e180.inchikey14.isin(hold), "molecular_formula"].dropna().unique()
    e180_fm = np.sort(np.array([m for m in map(formula_mass, ref_f) if m]))

    raw = pd.read_parquet(args.np_table, columns=[*pop_probe.TABLE_COLUMNS, "in_casmi_train"])
    np_mass = pop_probe.prepare_table(raw).mono_mass.to_numpy()

    test = pd.read_parquet(args.data / "test.parquet", columns=SPEC_COLS)
    val_np = pd.read_parquet(
        args.data / "cv" / "sets" / "val_np_queries.parquet", columns=SPEC_COLS
    )
    held = e180[e180.inchikey14.isin(hold)].rename(columns={"inchikey14": "molecule_id"})
    sets = {
        "test": pop_probe.neutral_masses(test).to_numpy(),
        "val_np": pop_probe.neutral_masses(val_np).to_numpy(),
        "enveda-180(抜いた分子)": pop_probe.neutral_masses(held[SPEC_COLS]).to_numpy(),
    }
    # documented NPs outside train, resampled to the test mass histogram
    nt = raw.drop_duplicates("ik14")
    nt = nt.loc[~nt.in_casmi_train.astype(bool), "mono_mass"].to_numpy()
    bins = np.arange(100, 2100, 25)
    h_t, _ = np.histogram(sets["test"], bins)
    h_n, _ = np.histogram(nt, bins)
    w = np.where(h_n > 0, h_t / np.maximum(h_n, 1), 0.0)[
        np.clip(np.digitize(nt, bins) - 1, 0, len(bins) - 2)
    ]
    pick = rng.choice(len(nt), args.n, p=w / w.sum())
    sets["知識表の天然物(質量をテストに合わせた)"] = nt[pick] * (1 + rng.normal(0, 2e-6, args.n))

    print(
        "| 集合 | 分子数 | 質量 p10 / p50 / p90 | 知識表 10 ppm: 0 件 | 同: 中央値 "
        "| enveda-180 の式と一致: 2 ppm | 同: 5 ppm |"
    )
    print("|---|---:|---|---:|---:|---:|---:|")
    for name, m in sets.items():
        q = " / ".join(f"{x:.0f}" for x in np.percentile(m, [10, 50, 90]))
        c = within(np_mass, m, 10)
        f2, f5 = (np.mean(within(e180_fm, m, ppm) > 0) for ppm in (2, 5))
        print(
            f"| {name} | {len(m)} | {q} | {np.mean(c == 0):.2f} | {np.median(c):.0f} "
            f"| {f2:.2f} | {f5:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
