import numpy as np
import pandas as pd
import pytest

from competition.chem import formula_mass, neutral_mass
from competition.cv_split import fold_of, fold_of_key
from competition.cv_suite import ExclusionPolicy
from competition.spectra import BIN, vectorize


def test_formula_mass_matches_known_values():
    assert formula_mass("C6H12O6") == pytest.approx(180.063388, abs=1e-5)  # glucose
    assert formula_mass("C2H6O") == pytest.approx(46.041865, abs=1e-5)
    assert formula_mass("C2H6Xx") is None


def test_neutral_mass_round_trip():
    m = formula_mass("C6H12O6")
    assert neutral_mass(m + 1.007276, "[M+H]+") == pytest.approx(m, abs=1e-6)
    assert neutral_mass(m - 1.007276, "[M-H]-") == pytest.approx(m, abs=1e-6)
    assert neutral_mass(2 * m + 22.989218, "[2M+Na]+") == pytest.approx(m, abs=1e-6)
    assert neutral_mass(100.0, "[M+Unknown]+") is None


def test_fold_of_key_consistent_with_fold_of():
    from competition.chem import inchikey14

    smi = "CCO"
    assert fold_of(smi) == fold_of_key(inchikey14(smi))


def test_vectorize_topk_precursor_and_norm():
    mzs = np.array([50.0, 60.0, 70.0, 99.8, 50.0, 80.0])
    ints = np.array([1.0, 4.0, 9.0, 100.0, 1.0, 1.0])
    offsets = np.array([0, 4, 6])
    m = vectorize(mzs, ints, offsets, np.array([100.0, 200.0]), top_k=2)
    row0 = m.getrow(0).toarray().ravel()
    # 99.8 is within 0.5 Da of the precursor -> dropped; top-2 of the rest are 70 and 60
    assert np.count_nonzero(row0) == 2
    assert row0[int(round(70.0 / BIN))] > row0[int(round(60.0 / BIN))] > 0
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    assert norms == pytest.approx([1.0, 1.0])


def test_exclusion_policy_scenarios():
    meta = pd.DataFrame(
        {"mkey": ["A", "A", "A", "B"], "ingest_lib": ["riken", "gnps", "riken", "riken"]}
    )
    pol = ExclusionPolicy(meta)
    assert sorted(pol.rows_to_mask("A", "riken", "lib-present")) == [0, 2]
    assert sorted(pol.rows_to_mask("A", "riken", "lib-absent")) == [0, 1, 2]
    assert len(pol.rows_to_mask("Z", "riken", "lib-absent")) == 0


def test_pool_absent_drops_all_aliases_and_hides_rows():
    meta = pd.DataFrame({"mkey": ["A", "A", "B"], "ingest_lib": ["riken", "gnps", "riken"]})
    pool = pd.DataFrame({"key14": ["A1", "A2", "B1"], "mkey": ["A", "A", "B"]})
    pol = ExclusionPolicy(meta, pool)
    assert pol.pool_keys_to_drop("A", "pool-absent") == {"A1", "A2"}
    assert pol.pool_keys_to_drop("A", "lib-absent") == frozenset()
    assert sorted(pol.rows_to_mask("A", "riken", "pool-absent")) == [0, 1]
