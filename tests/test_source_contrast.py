import pandas as pd
import pytest

from competition.kaggle.guarded_fusion.guard import read_candidates
from competition.kaggle.source_contrast.build import runtime
from competition.kaggle.source_contrast.rules import (
    choose,
    eligible,
    favors_second,
    identity,
    save_checked,
)


def example():
    rows = {"m": ["COC", "CCO", "C"]}
    ev = pd.DataFrame(
        dict(
            molecule_id=["m", "m"],
            smiles=["COC", "CCO"],
            metric_key=[identity("COC"), identity("CCO")],
            main_rank=[0, 1],
            engine2_rank=[0, 1],
            processed=[True, True],
            library_max=[0.2, 0.2],
        )
    )
    return rows, ev


def test_support_and_protection():
    rows, ev = example()
    assert eligible(rows, ev, set()) == {"m": (True, True)}
    assert eligible(rows, ev, {"m"}) == {}
    for col, value in [("library_max", 0.8), ("main_rank", 2), ("processed", False)]:
        changed = ev.copy()
        changed.loc[0, col] = value
        assert eligible(rows, changed, set()) == {}
    assert eligible({"m": ["CCC", "OCC"]}, ev, set()) == {"m": (True, False)}


def test_contrast_requires_measured_signal():
    votes = {"m": {"[M+H]+": [[4, 3, 1], [0, 1, 0]]}}
    assert choose({"m": (False, True)}, votes) == {"m"}
    assert not choose({"m": (False, False)}, votes)
    assert not choose({"m": (False, True)}, {})
    assert choose({"m": (True, False)}, {}) == {"m"}
    assert not favors_second({"[M+H]+": [[1, 0], [0, float("nan")]]})


def test_atomic_swap(tmp_path):
    rows, _ = example()
    path = tmp_path / "submission.csv"
    path.write_text("molecule_id,smiles\nm,COC;CCO;C\n")
    save_checked(path, rows, {"m"})
    assert read_candidates(path.read_bytes()) == {"m": ["CCO", "COC", "C"]}
    saved = path.read_bytes()
    with pytest.raises(ValueError):
        save_checked(path, {"m": ["C"]}, {"m"})
    assert path.read_bytes() == saved


def test_notebook_uses_identical_decisions():
    scope = {"read_candidates": read_candidates}
    exec(runtime(), scope)
    rows, ev = example()
    assert scope["eligible"](rows, ev, set()) == eligible(rows, ev, set())
