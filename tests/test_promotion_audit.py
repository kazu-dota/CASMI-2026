import pandas as pd
import pytest

from competition.kaggle.promotion.rules import apply_audit, decide


def test_requires_stage_agreement_and_trace():
    items = ["COC", "OCC", "C"]
    assert decide(items, "CCO", "CCO", "COC", (0.8, "COC")) == (True, True)
    for trace in (None, (0.95, "COC"), (0.9, "CCO"), (float("nan"), "COC")):
        assert decide(items, "CCO", "CCO", "COC", trace) == (True, False)
    for early, pre, post in (("C", "CCO", "COC"), ("CCO", "C", "COC"), ("CCO", "CCO", "CCO")):
        assert decide(items, early, pre, post, (0.85, "COC")) == (False, False)


@pytest.mark.parametrize("items", [["C"], ["COC", "C"], ["CCO", "OCC"], ["CCO", ""]])
def test_rejects_ineligible_pairs(items):
    assert decide(items, "C", "C", items[0], (0.9, items[0])) == (False, False)


def test_atomic_swap(tmp_path):
    path = tmp_path / "submission.csv"
    prefix = "molecule_id,smiles\na,"
    suffix = "\nb,CCO\n"
    path.write_text(prefix + "COC;CCO;C" + suffix)
    stage = path.read_bytes()
    pre = tmp_path / "submission_pre_apex_extlib.csv"
    pre.write_text(prefix + "CCO;C" + suffix)
    pd.DataFrame(dict(molecule_id=["a"], smiles=["CCO"], baseline_rank=[1])).to_parquet(
        tmp_path / "frozen_candidate_evidence.parquet"
    )
    apply_audit(tmp_path, {"a": (0.85, "COC")}, stage)
    assert path.read_text() == prefix + "CCO;COC;C" + suffix
    before = path.read_bytes()
    pre.write_text(prefix + "CCO\n")
    with pytest.raises(ValueError, match="stage IDs"):
        apply_audit(tmp_path, {"a": (0.85, "COC")}, stage)
    assert path.read_bytes() == before


def test_no_promotions_without_optional_stage_files(tmp_path):
    path = tmp_path / "submission.csv"
    original = b"molecule_id,smiles\na,CCO\n"
    path.write_bytes(original)
    apply_audit(tmp_path, {}, original)
    assert path.read_bytes() == original
