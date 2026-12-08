import pandas as pd
import pytest

from competition import pop_probe
from competition.chem import ADDUCTS
from competition.kaggle.pop_probe.build import build


def test_adduct_shifts_match_chem():
    for adduct, shift in pop_probe.ADDUCT_SHIFT.items():
        delta, n_mol = ADDUCTS[adduct]
        assert n_mol == 1
        assert shift == pytest.approx(delta, abs=1e-6)


def test_neutral_mass_is_median_over_known_adducts():
    spectra = pd.DataFrame(
        {
            "molecule_id": ["a", "a", "a", "b"],
            "adduct": ["[M+H]+", "[M-H]-", "[weird]", "[M+Na]+"],
            "precursor_mz": [101.007276, 98.992724, 5.0, 122.989218],
        }
    )
    m = pop_probe.neutral_masses(spectra)
    assert m["a"] == pytest.approx(100.0)
    assert m["b"] == pytest.approx(100.0)


def _table(rows):
    return pop_probe.prepare_table(pd.DataFrame(rows, columns=pop_probe.TABLE_COLUMNS))


def test_rank_orders_by_substances_then_closeness():
    t = _table(
        [
            ("K1", "C1", 100.0000, 5.0),
            ("K2", "C2", 100.0005, 50.0),
            ("K3", "C3", 100.0002, None),  # missing count -> 0
            ("K4", "C4", 100.0001, 5.0),
            ("K5", "C5", 100.0100, 999.0),  # 100 ppm away: outside every window
            ("K2", "dup", 100.0, 1.0),  # duplicate InChIKey14 is dropped
        ]
    )
    out = pop_probe.rank(pd.Series({"q": 100.0}), t)
    assert out["q"] == ["C2", "C1", "C4", "C3"]


def test_rank_widens_window_only_when_empty():
    t = _table([("K1", "C1", 100.0015, 1.0), ("K2", "C2", 100.0040, 9.0)])
    # 15 ppm: empty at 10 ppm, C1 at 20 ppm; C2 (40 ppm) only enters at 50 ppm, so it is not added
    assert pop_probe.rank(pd.Series({"q": 100.0}), t)["q"] == ["C1"]
    assert pop_probe.rank(pd.Series({"q": 100.0}), t, windows_ppm=(10.0,))["q"] == []


def test_build_inlines_module(tmp_path):
    script = build(tmp_path)
    code = script.read_text(encoding="utf8")
    assert "#POP_PROBE#" not in code and "def rank(" in code and "__main__" not in code
    compile(code, str(script), "exec")
