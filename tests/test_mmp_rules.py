from rdkit import Chem

from competition import mmp_rules as mm

# the ester / acid pair appears on three different scaffolds
LIB = [
    "CCCCCC(=O)O",
    "CCCCCC(=O)OCC",
    "c1ccccc1CC(=O)O",
    "c1ccccc1CC(=O)OCC",
    "OC1CCCCC1CC(=O)O",
    "OC1CCCCC1CC(=O)OCC",
]


def test_mined_rule_has_the_mass_change_and_count():
    rules = mm.mine(LIB, min_count=3)
    acid = "O=C(O)[*:1]"
    ester = "CCOC(=O)[*:1]"
    found = {b: (d, n) for d, b, n in rules.get(acid, [])}
    assert ester in found
    delta, n = found[ester]
    assert abs(delta - 28.0313) < 1e-3  # + C2H4
    assert n >= 3


def test_apply_makes_the_product_when_the_mass_matches():
    rules = mm.mine(LIB, min_count=3)
    parent = "NCCCCC(=O)O"
    got = mm.apply(parent, 28.0313, rules)
    want = Chem.MolToInchiKey(Chem.MolFromSmiles("NCCCCC(=O)OCC"))[:14]
    assert want in got
    assert mm.apply(parent, 14.0157, rules) == {} or want not in mm.apply(parent, 14.0157, rules)
