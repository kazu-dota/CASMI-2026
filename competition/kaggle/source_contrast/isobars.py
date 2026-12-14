"""既存の探索群と別の分子式を留保して異なる組成の近接質量ペアを評価する。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

from competition.kaggle.isomer.evaluate import assess
from competition.kaggle.isomer.model import encode, load_reference, predict
from competition.kaggle.isomer.prepare import CACHE
from competition.kaggle.source_contrast.evaluate import DEST
from competition.kaggle.source_contrast.rules import favors_second
from harness.eval.run import load_truth


def sample_pairs(ref, exclude):
    q = ref[
        (ref.adduct == "[M+H]+")
        & (ref.ingest_lib == "enveda-180")
        & ~ref.molecular_formula.isin(exclude)
    ]
    pool = q.groupby("molecular_formula").sample(1, random_state=97).copy()
    pool["mw"] = [CalcExactMolWt(Chem.MolFromSmiles(s)) for s in pool.normalized_smiles]
    pool = pool.sort_values("mw").reset_index(drop=True)
    rng = np.random.default_rng(97)
    chosen, queries, base = set(), [], {}
    for j in rng.permutation(np.flatnonzero(pool.mw.diff().between(0.00001, 0.005))):
        a, b = pool.iloc[j - 1], pool.iloc[j]
        if a.molecular_formula in chosen or b.molecular_formula in chosen:
            continue
        chosen.update((a.molecular_formula, b.molecular_formula))
        mid = f"iso_{len(base)}"
        queries.append(dict((a, b)[rng.integers(2)], molecule_id=mid))
        base[mid] = [a.normalized_smiles, b.normalized_smiles]
        if len(base) == 500:
            break
    assert len(chosen) == 1000 and not chosen & exclude
    return chosen, pd.DataFrame(queries), base


def main(art):
    RDLogger.DisableLog("rdApp.*")
    exclude = set()
    for src in (art / "ext", art / "val_np", CACHE):
        for s in load_truth(src / "truth.csv").values():
            exclude.add(CalcMolFormula(Chem.MolFromSmiles(s)))
    ref = load_reference(art / "train.parquet")
    chosen, data, pairs = sample_pairs(ref, exclude)
    ref = ref[(ref.adduct == "[M+H]+") & ~ref.molecular_formula.isin(chosen)]
    assert not set(data.inchikey14) & set(ref.inchikey14)
    signals = predict(ref, *encode(ref), data, pairs)
    choice = {m: seq[::-1] if favors_second(signals[m]) else seq for m, seq in pairs.items()}
    folder = DEST / "artifacts" / "isobars"
    folder.mkdir(parents=True, exist_ok=True)
    truth = folder / "truth.csv"
    pd.DataFrame(dict(id=data.molecule_id, answer=data.normalized_smiles)).to_csv(
        truth, index=False
    )
    scores, comparison = assess(DEST, "isobars", truth, pairs, {"contrast": choice})
    (folder / "report.json").write_text(json.dumps([scores, comparison]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
