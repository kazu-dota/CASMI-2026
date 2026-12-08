"""#76 のプローブを2つの手元の集合で採点し、experiments/76-pop-probe/metrics.json を書く。

- val_np: `enveda-np-examples` の 250 分子(主の値、`cv`)
- e180_holdout: `enveda-180` から無作為に選んだ分子(既定 1,000)。テストの質量分布・分子式の
  分布は val_np より enveda-180 に近い(README)。テストが enveda-180 と同じ種類の分子なら、
  プローブの Public はこちらの値に近くなる

python -m competition.analysis.pop_probe_eval --cv data/cv \
    --np-table data/ext/natural_products.parquet --exp-id 76-pop-probe
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition import pop_probe
from competition.eval_impl import METRIC
from harness.eval.run import ROOT, load_truth, write_metrics

SPEC_COLS = ["molecule_id", "adduct", "precursor_mz"]


def e180_holdout(cv: Path, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, str]]:
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "precursor_mz"]
    meta = pd.read_parquet(cv / "meta.parquet", columns=cols)
    e = meta[meta.ingest_lib == "enveda-180"]
    keys = np.random.default_rng(seed).choice(np.sort(e.inchikey14.unique()), n, replace=False)
    e = e[e.inchikey14.isin(set(keys))].assign(molecule_id=lambda d: "e180_" + d.inchikey14)
    truth = e.drop_duplicates("molecule_id").set_index("molecule_id").normalized_smiles.to_dict()
    return e[SPEC_COLS], truth


def score(spectra: pd.DataFrame, truth: dict[str, str], table: pd.DataFrame, out: Path) -> dict:
    ranked = pop_probe.rank(pop_probe.neutral_masses(spectra), table)
    pop_probe.write_long(ranked, out)
    return METRIC(ranked, truth)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv", type=Path, required=True)
    p.add_argument("--np-table", type=Path, required=True)
    p.add_argument("--exp-id", default="76-pop-probe")
    p.add_argument("--n-e180", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    table = pop_probe.prepare_table(pd.read_parquet(args.np_table, columns=pop_probe.TABLE_COLUMNS))
    art = ROOT / "experiments" / args.exp_id / "artifacts"
    sets = {
        "val_np": (
            pd.read_parquet(args.cv / "sets" / "val_np_queries.parquet", columns=SPEC_COLS),
            load_truth(args.cv / "sets" / "val_np_truth.csv"),
        ),
        "e180_holdout": e180_holdout(args.cv, args.n_e180, args.seed),
    }
    flat: dict[str, float] = {}
    for name, (spectra, truth) in sets.items():
        s = score(spectra, truth, table, art / f"pred_{name}.csv")
        flat.update({f"{name}/{k}": v for k, v in s.items()})
    note = (
        "spectra not used; documented NPs (LOTUS+NPAtlas table) within 10 ppm of the median "
        "neutral mass (20/50 ppm if empty), ordered by PubChem substance count. cv = val_np"
    )
    write_metrics(args.exp_id, METRIC, flat[f"val_np/{METRIC.name}"], flat, note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
