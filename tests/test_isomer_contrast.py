import numpy as np
import pandas as pd

from competition.kaggle.isomer.evaluate import score_delta
from competition.kaggle.isomer.model import encode, predict


def sample(smiles, mass, peak):
    return dict(
        molecule_id="q",
        normalized_smiles=smiles,
        precursor_mz=mass,
        ms2_mzs=np.array([peak]),
        ms2_normalized_intensities=np.array([1.0]),
        adduct="[M+H]+",
        molecular_formula="C3H8O",
        ingest_lib="example",
    )


def test_common_spectrum_cancels():
    base = {"q": ["CCO", "COC"]}
    q = pd.DataFrame([sample("", 47, 35)])
    ref = pd.DataFrame([sample("CCCO", 61, 35), sample("CCOC", 61, 35)])
    score = predict(ref, *encode(ref), q, base)["q"]["[M+H]+"]
    assert min(score[0]) > 0
    assert score[1] == [0, 0]
    ref = pd.DataFrame([sample("CCCO", 61, 35), sample("CCOC", 61, 40)])
    result = predict(ref, *encode(ref), q, base)
    assert score_delta(result["q"])[1] < 0


def test_same_formula_and_same_mass_are_excluded():
    q = pd.DataFrame([sample("", 47, 35)])
    ref = pd.DataFrame([sample("CCCO", 61, 35), sample("CCOC", 61, 40)])
    for pair in (["CCCO", "CCOC"], ["OCCC", "CCOC"]):
        result = predict(ref, *encode(ref), q, {"q": pair})
        assert not np.any(score_delta(result["q"]))
    q.precursor_mz = 61.05
    result = predict(ref, *encode(ref), q, {"q": ["CCO", "COC"]})
    assert not np.any(score_delta(result["q"]))
