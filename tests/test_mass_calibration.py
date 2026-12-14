import numpy as np
import pandas as pd
import pytest

from competition.analysis.mass_calibration.rules import (
    SHIFTS,
    anchors,
    calibration,
    describe,
    observed,
    rerank,
    winner,
)


def test_reference_requires_three_and_shared_formula():
    ref = anchors({"a": ["CCO", "COC", "OCC"], "b": ["C", "C"], "c": ["C", "C", "N"]})
    assert ref == {"a": describe("COC")[1]}
    assert describe("[Na+]") is None


def test_no_self_reference_and_minimum_other_molecules():
    obs = {str(i): {"pos": 100.0002} for i in range(11)}
    ref = {str(i): 100 for i in range(11)}
    ref["0"] = 50
    data = calibration(obs, ref)
    _, bias, spread = data["0"]["pos"]
    assert bias == pytest.approx(2)
    assert spread == 0.5
    del ref["1"]
    assert not calibration(obs, ref)["0"]


def test_repeated_scans_are_one_vote_per_ion():
    frame = pd.DataFrame(
        {
            "molecule_id": ["a"] * 4,
            "adduct": ["[M+H]+"] * 3 + ["unidentified"],
            "precursor_mz": [99, 100, 111, 1],
        }
    )
    assert observed(frame) == {"a": {"[M+H]+": 100 - SHIFTS["[M+H]+"]}}


def test_contradiction_protection_and_tail_order():
    # The first two molecules share a formula. Only a different formula can move.
    seq = ["COC", "CCO", "CCN", "C", "N", "O"]
    support = (describe("CCN")[1], 0.0, 1.0)
    conflict = (describe("COC")[1], 0.0, 1.0)
    assert winner(seq, {"pos": support, "neg": conflict}) == 0
    assert winner(seq, {}) == 0
    rows = {"a": seq, "b": seq}
    table = {m: {"pos": support} for m in rows}
    result = rerank(rows, table, {"a"}, True)
    assert result["a"] == seq
    assert result["b"] == [seq[2], seq[0], seq[1], *seq[3:]]
    assert winner(seq, {"pos": (describe("O")[1], 0.0, 1.0)}) != 5


def test_nearby_measurements_only():
    obs = {str(i): {"a": 99.0} for i in range(40)}
    obs.update({f"far{i}": {"a": 110.0} for i in range(100)})
    ref = dict.fromkeys(obs, 99.0)
    obs["target"] = {"a": 98.9}
    assert np.isclose(calibration(obs, ref)["target"]["a"][1], 0)
