"""独立な分子式を留保し、#78 と #29 のペアを同じ学習データで採点する。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.isomer.model import encode, load_reference, predict
from harness.eval.run import load_predictions

EXP = "95-isomer-contrast"
DEST = Path("experiments") / EXP
CACHE = DEST / "artifacts"


def split(ref, exclude):
    pos = ref[
        (ref.adduct == "[M+H]+")
        & (ref.ingest_lib == "enveda-180")
        & ~ref.molecular_formula.isin(exclude)
    ]
    counts = pos.molecular_formula.value_counts()
    chosen = counts[counts >= 3].sample(n=500, random_state=95).index
    taken = pos[pos.molecular_formula.isin(chosen)]
    pairs = taken.groupby("molecular_formula", sort=True).sample(n=2, random_state=95)
    rng = np.random.default_rng(95)
    qs, base, truth = [], {}, {}
    for i, (_, rows) in enumerate(pairs.groupby("molecular_formula", sort=True)):
        mid = f"hold_{i}"
        target = rows.iloc[rng.integers(2)].to_dict()
        qs.append(dict(target, molecule_id=mid))
        base[mid] = list(rows.normalized_smiles)
        truth[mid] = target["normalized_smiles"]
    return (
        ref[~ref.molecular_formula.isin(chosen)].reset_index(drop=True),
        pd.DataFrame(qs),
        base,
        truth,
    )


def main(art, ext, val):
    RDLogger.DisableLog("rdApp.*")
    CACHE.mkdir(parents=True, exist_ok=True)
    source = pd.concat([pd.read_csv(d / "truth.csv") for d in (ext, val)], ignore_index=True)
    keys = set(source.inchikey14) | set(source.mkey)
    excluded = set()
    for sm in source.normalized_smiles:
        mol = Chem.MolFromSmiles(sm)
        keys.add(Chem.MolToInchiKey(mol)[:14])
        excluded.add(CalcMolFormula(mol))
    raw = load_reference(art / "train.parquet", keys)
    assert not set(raw.inchikey14) & keys
    ref, hold, pairs, truth = split(raw, excluded)
    assert not set(ref.molecular_formula) & set(hold.molecular_formula)
    print("train", len(ref), "held", len(pairs), flush=True)
    pd.DataFrame(list(truth.items()), columns=["id", "answer"]).to_csv(
        CACHE / "truth.csv", index=False
    )
    base = load_predictions(art / "before.csv")
    val_base = read_candidates((val / "submission.csv").read_bytes())
    assert not base.keys() & val_base.keys()
    base.update(val_base)
    base.update(pairs)
    (CACHE / "candidates.json").write_text(json.dumps(base))
    x, f = encode(ref)
    assert len(ref) == x.shape[0] == f.shape[0]
    q = pd.concat([pd.read_parquet(ext / "cv_test.parquet"), pd.read_parquet(val / "test.parquet")])
    for label, data in [("main", q), ("held", hold)]:
        result = predict(ref, x, f, data, base)
        (CACHE / (label + ".json")).write_text(json.dumps(result))
        print(label, len(result), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
