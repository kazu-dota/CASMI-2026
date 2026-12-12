import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rd

from competition.analysis.complementary import cuts, evidence, matches, rerank


def test_complement():
    mol = Chem.MolFromSmiles("CCO")
    for p, n in cuts(mol):
        assert p + n == pytest.approx(rd.CalcExactMolWt(mol))
    assert evidence(mol, [29.03858], [17.00329]) == (True, True)
    assert evidence(mol, [29.03858], [31.01894]) == (True, False)
    assert evidence(mol, [], []) == (False, False)


def test_formula_slots():
    source = ["COC", "CCC", "CCO"]
    _, pair = rerank(source, [29.03858], [17.00329])
    assert pair == ["CCO", "CCC", "COC"]
    assert rerank(source, [], []) == [source, source]


def test_no_ring_or_salt():
    for smiles in ("C1CCCCC1", "CC.O", "C[NH3+]"):
        assert not list(cuts(Chem.MolFromSmiles(smiles)))


def test_mz_tolerance():
    assert matches([100.004], 100)
    assert not matches([100.006], 100)
    assert matches([900.008], 900)
