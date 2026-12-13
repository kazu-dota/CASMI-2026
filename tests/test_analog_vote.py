import pytest

from competition.analysis.analog_vote import decisions, paired, swap

PAIR = ["COC(=O)C", "CCCC"]  # 異なる分子式
ISOMERS = ["CCOC", "CCCO"]


def test_same_formula_and_shield():
    parents = [("CCCCO", 0.9), ("CCCCCO", 0.8)]
    assert decisions(PAIR, parents, 0.0) == (False, False)
    assert decisions(ISOMERS, parents, 0.0) == (True, True)
    assert decisions(ISOMERS, parents, 0.80) == (False, False)
    assert decisions(ISOMERS, parents, float("nan")) == (False, False)
    assert decisions(["CCOC"], parents, 0.0) == (False, False)


def test_same_formula_cannot_supply_two_witnesses():
    parents = [("CCCCO", 0.9), ("OCCCC", 0.8), ("CCCO", 1.0)]
    assert decisions(ISOMERS, parents, 0.0) == (False, False)


def test_vote_changes_only_top_pair():
    items = ISOMERS + ["CC(C)O", "O=CCCC"]
    assert swap(items, False) == items
    assert swap(items, True) == ISOMERS[::-1] + items[2:]
    assert items[:2] == ISOMERS


def test_paired_counts_misses_and_both_directions():
    result = paired({"q": 2, "r": 1, "s": None}, {"q": 1, "r": 2, "s": None}, 3)
    assert result["wins"] == result["losses"] == 1
    assert result["delta"] == pytest.approx(0)
