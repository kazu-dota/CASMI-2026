import numpy as np
from rdkit import Chem

from competition import chem_rules as cr

# 代表的な天然物(SMILES は手で書いた。化学として正しいことを確認するための小さな例)
QUERCETIN_3_GLC = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
RUTIN = "O=c1c(OC2OC(COC3OC(C)C(O)C(O)C3O)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
NOBILETIN = "COc1ccc(-c2cc(=O)c3c(OC)c(OC)c(OC)c(OC)c3o2)cc1OC"  # ポリメトキシフラボン
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
DIACETYL_ARBUTIN = "CC(=O)OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O"
PRENYL = "CC(C)=CCc1c(O)cc2c(c1O)C(=O)C=C(c1ccccc1)O2"
SULFATE = "CCCCCCCCCCCCOS(=O)(=O)O"
PHOSPHOCHOLINE = "CCCCCCCCCCCCCCCCOP(=O)([O-])OCC[N+](C)(C)C"
BENZYLAMINE = "NCc1ccccc1"
LINALOOL = "CC(C)=CCCC(C)(O)C=C"  # 第三級・アリル位のアルコール
TRIMETHYLAMINE_LIKE = "CCN(CC)CC"


def _has(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    patt = cr._FG_PATTS[name]
    return len(mol.GetSubstructMatches(patt))


def test_functional_groups():
    assert _has(ASPIRIN, "cooh") == 1
    assert _has(ASPIRIN, "ester") == 1
    assert _has(QUERCETIN_3_GLC, "phenol") >= 4
    assert _has(LINALOOL, "tert_oh") == 1
    assert _has(LINALOOL, "allylic_oh") == 1
    assert _has(SULFATE, "sulfonic") == 1
    assert _has(TRIMETHYLAMINE_LIKE, "basic_amine") == 1
    assert _has("CC(=O)NC", "basic_amine") == 0  # アミドは塩基性ではない
    assert _has("Nc1ccccc1", "basic_amine") == 0  # アニリン
    assert _has("c1ccncc1", "pyridine_n") == 1
    assert _has(PHOSPHOCHOLINE, "quat_n") == 1
    assert _has(NOBILETIN, "methoxy_ar") == 6


def test_sugar_patterns():
    for smi, name in [
        (QUERCETIN_3_GLC, "hexose"),
        (RUTIN, "deoxyhexose"),
        (RUTIN, "hexose"),
        ("O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O", "glucuronic"),
    ]:
        mol = Chem.MolFromSmiles(smi)
        patt = next(p for n, _d, _pol, ps, _w in cr._LOSS_PATTS if n == name for p in ps[:1])
        assert mol.HasSubstructMatch(patt), (name, smi)
    # アグリコンだけの分子は糖の規則に当たらない
    agl = Chem.MolFromSmiles("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12")
    for n, _d, _pol, ps, _w in cr._LOSS_PATTS:
        if n in ("hexose", "deoxyhexose", "pentose", "glucuronic"):
            assert not any(agl.HasSubstructMatch(p) for p in ps)


def test_observed_and_score_glycoside():
    # [M+H]+ の前駆 465.1028(ケルセチン 3-グルコシド)から、ヘキソース 162.0528 を脱離した 303.0499
    sp = [dict(adduct="[M+H]+", precursor_mz=465.1028, mzs=[303.0499, 153.0182], ints=[1.0, 0.1])]
    seen = cr.observed_rules(sp)
    assert ("loss", "hexose") in seen
    glc = Chem.MolFromSmiles(QUERCETIN_3_GLC)
    # 同じ分子式の別の化合物: 糖を持たない(ヘキソース脱離を説明できない)
    other = Chem.MolFromSmiles("OC1C(O)C(O)C(O)C(O)C1O.c1ccccc1")  # ダミー(糖ではない形)
    s_glc, _ = cr.rule_score(glc, seen)
    s_oth, _ = cr.rule_score(other, seen)
    assert s_glc > 0 > s_oth


def test_methyl_radical_only_for_protonated_or_deprotonated():
    sp = [dict(adduct="[M+Na]+", precursor_mz=500.0, mzs=[484.9765], ints=[1.0])]
    assert ("loss", "methyl_radical") not in cr.observed_rules(sp)
    sp = [dict(adduct="[M+H]+", precursor_mz=500.0, mzs=[484.9765], ints=[1.0])]
    assert ("loss", "methyl_radical") in cr.observed_rules(sp)


def test_diagnostic_ion():
    sp = [dict(adduct="[M+H]+", precursor_mz=500.0, mzs=[184.0733, 300.0], ints=[1.0, 0.2])]
    seen = cr.observed_rules(sp)
    assert ("ion", "phosphocholine") in seen
    pc = Chem.MolFromSmiles(PHOSPHOCHOLINE)
    assert cr.rule_score(pc, seen)[0] > 0
    assert cr.rule_score(Chem.MolFromSmiles(SULFATE), seen)[0] < 0


def test_env_table_leave_one_out():
    t = cr.EnvTable()
    mols = [Chem.MolFromSmiles(s) for s in (ASPIRIN, QUERCETIN_3_GLC, NOBILETIN, LINALOOL)]
    for m in mols:
        t.add(m)
    assert t.total == 4
    # DB にある構造は、自分の寄与を引くので、未知の構造と極端には違わない
    own = t.score(mols[0])
    unknown = t.score(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)OC"))
    assert np.isfinite(own) and np.isfinite(unknown)
    # 重複の追加は無視される
    assert t.add(mols[0]) is False


def test_logreg_recovers_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    y = (X[:, 0] * 2.0 - X[:, 1] + 0.3 * rng.normal(size=2000) > 0).astype(float)
    w, b = cr.fit_logreg(X, y)
    assert w[0] > 1.0 and w[1] < -0.3 and abs(w[2]) < 0.4


def test_adduct_model_prefers_acid_for_deprotonated():
    names = cr.K2_NAMES
    d = len(names)
    w = np.zeros(d)
    w[names.index("cooh")] = 2.0
    model = cr.AdductModel({"[M-H]-": (w.tolist(), -1.0)}, [0.0] * d, [1.0] * d)
    acid = cr.functional_features(Chem.MolFromSmiles(ASPIRIN))
    ester = cr.functional_features(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)OC"))
    assert model.score({"[M-H]-"}, acid) > model.score({"[M-H]-"}, ester)


def test_water_ladder():
    # [M+H]+ 400.0 から、-18.0106, -36.0211, -54.0317 の3段
    prec = 400.0
    sp = [
        dict(
            adduct="[M+H]+",
            precursor_mz=prec,
            mzs=[prec - 18.0106, prec - 36.0211, prec - 54.0317, 100.0],
            ints=[0.5, 1.0, 0.3, 0.2],
        )
    ]
    assert cr.water_ladder(sp) == 3
    assert cr.water_ladder([dict(adduct="[M-2H2O+H]+", precursor_mz=prec, mzs=[], ints=[])]) == 2
    triol = Chem.MolFromSmiles("CC(O)C(O)C(O)C")
    phenols = Chem.MolFromSmiles("Oc1ccc(O)cc1")
    assert cr.water_score(triol, 3) == 0.0
    assert cr.water_score(phenols, 3) == -3.0
    assert cr.water_score(phenols, 0) == 0.0
