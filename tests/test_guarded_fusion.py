import pytest

from competition.kaggle.guarded_fusion.guard import check_fusion, read_candidates

BASE = b"molecule_id,smiles\na,C;N;O\nb,CO\n"


def test_permutation(tmp_path):
    path = tmp_path / "submission.csv"
    path.write_bytes(BASE.replace(b"N;O", b"O;N"))
    check_fusion(BASE, path, False)
    assert read_candidates(path.read_bytes())["a"] == ["C", "O", "N"]


@pytest.mark.parametrize("change", [b"N;C;O", b"C;N", b"C;N;N", b"C;;O", b"C;" * 25 + b"O"])
def test_invalid_rerun_rolls_back(tmp_path, change):
    path = tmp_path / "submission.csv"
    path.write_bytes(BASE.replace(b"C;N;O", change))
    check_fusion(BASE, path, True)
    assert path.read_bytes() == BASE


@pytest.mark.parametrize("bad", [b"", BASE + b"a,C\n", BASE.replace(b"b,", b"c,")])
def test_smoke_run_fails_loudly(tmp_path, bad):
    path = tmp_path / "submission.csv"
    path.write_bytes(bad)
    with pytest.raises(ValueError):
        check_fusion(BASE, path, False)
    assert path.read_bytes() == BASE
