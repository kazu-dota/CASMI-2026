import pytest

from competition.chem import inchikey14
from competition.cv_split import fold_of
from competition.eval_impl import MrrAtK

PYRIDONE = "O=c1cccc[nH]1"
HYDROXYPYRIDINE = "Oc1ccccn1"
ETHANOL = "CCO"
BENZENE = "c1ccccc1"


def test_tautomers_share_key():
    assert inchikey14(PYRIDONE) == inchikey14(HYDROXYPYRIDINE)


def test_stereo_is_ignored():
    assert inchikey14("C[C@H](N)O") == inchikey14("CC(N)O")


def test_invalid_smiles_returns_none():
    assert inchikey14("not-a-smiles") is None


def test_mrr_basic_ranks():
    m = MrrAtK(k=25)
    preds = {"a": [ETHANOL, BENZENE], "b": [ETHANOL, BENZENE], "c": [ETHANOL]}
    truth = {"a": ETHANOL, "b": BENZENE, "c": BENZENE}
    s = m(preds, truth)
    assert s["mrr@25"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert s["hit@1"] == pytest.approx(1 / 3)


def test_tautomer_counts_as_hit():
    s = MrrAtK()({"a": [HYDROXYPYRIDINE]}, {"a": PYRIDONE})
    assert s["mrr@25"] == 1.0


def test_dedupe_and_cutoff():
    m = MrrAtK(k=2, dedupe=True)
    # duplicate ethanol is skipped, so benzene is rank 2
    assert m.rank_of_answer([ETHANOL, "OCC", BENZENE], BENZENE) == 2
    # beyond k -> miss
    assert MrrAtK(k=1).rank_of_answer([ETHANOL, BENZENE], BENZENE) is None


def test_missing_prediction_counts_as_zero():
    s = MrrAtK()({}, {"a": ETHANOL})
    assert s["mrr@25"] == 0.0
    assert s["n_missing"] == 1.0


def test_fold_is_deterministic_and_grouped():
    assert fold_of(PYRIDONE) == fold_of(HYDROXYPYRIDINE)
    assert fold_of(ETHANOL) == fold_of(ETHANOL)
    assert 0 <= fold_of(BENZENE) < 5
