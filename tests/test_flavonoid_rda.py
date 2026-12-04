import numpy as np
import pytest

from competition import flavonoid_rda as rda

APIGENIN = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
LUTEOLIN = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
APIGENIN_7_GLC = "O=c1cc(-c2ccc(O)cc2)oc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12"


def has(ions, mz):
    return bool(np.any(np.abs(ions - mz) < 0.002))


@pytest.mark.parametrize(
    ("smiles", "a_pos", "b_pos"),
    [(APIGENIN, 153.018, 119.049), (LUTEOLIN, 153.018, 135.044)],
)
def test_13_ions_match_literature(smiles, a_pos, b_pos):
    ions = rda.ions(rda.parts(smiles), "positive")
    assert has(ions, a_pos) and has(ions, b_pos)


def test_negative_mode_and_aglycone():
    ions = rda.ions(rda.parts(APIGENIN_7_GLC), "negative")
    assert has(ions, 151.003) and has(ions, 117.034)  # aglycone 1,3A- / 1,3B-
    assert rda.parts("CCO") is None


def test_rerank_only_moves_same_formula_flavonoids():
    # 7,4'-dihydroxy vs 6,7-dihydroxy flavone: same formula, different A/B split
    ab = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)ccc12"  # 1,3A 137.023, 1,3B 119.049
    aa = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)cc12"  # 1,3A 153.018, 1,3B 103.054
    other = "CCCCCCCCCCCCCCCC(=O)O"
    spec = [(np.array([137.023, 119.049, 255.065]), np.array([0.5, 0.4, 1.0]), 255.07, "positive")]
    assert rda.rerank([aa, other, ab], spec) == [ab, other, aa]
    assert rda.rerank([ab, other, aa], spec) == [ab, other, aa]
