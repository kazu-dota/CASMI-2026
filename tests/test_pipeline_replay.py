"""The vendored VT merge must behave exactly like the public one embedded in baseline-v0."""

import base64
import importlib.util
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

from competition.pipeline_replay import PUBLIC_VT_RULE, paired_bootstrap, vt_merge

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "competition/kaggle/baseline-v0/casmi26-baseline-v0.ipynb"


@pytest.fixture(scope="module")
def public_merge(tmp_path_factory):
    nb = json.loads(NB.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][-1]["source"])
    files = eval(re.search(r"^_VT_FILES = (\{.*?\})$", src, re.M).group(1))  # noqa: S307 - our own notebook
    path = tmp_path_factory.mktemp("vt") / "vt_core.py"
    path.write_bytes(base64.b64decode(files["vt_core.py"]))
    spec = importlib.util.spec_from_file_location("vt_core_public", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.merge


def record(rng: random.Random, tower: list[str]) -> dict:
    n = rng.randint(0, 12)
    smiles = [f"V{i}" for i in range(n)]
    keys = [f"K{i}" if rng.random() > 0.2 else f"T{rng.randint(0, 24)}" for i in range(n)]
    tk = [f"T{i}" for i in range(len(tower))]
    return {
        "smiles": smiles,
        "keys": keys,
        "s": [rng.gauss(1.0, 1.5) for _ in range(n)],
        "tower_keys": tk,
        "tower_fz": [rng.gauss(0.0, 1.0) if rng.random() > 0.1 else None for _ in tower],
        "fz_mean": 0.0,
        "fz_sd": 1.0,
    }


@pytest.mark.parametrize("seed", range(40))
def test_vt_merge_matches_public(public_merge, seed):
    rng = random.Random(seed)
    tower = [f"P{i}" for i in range(rng.randint(1, 25))]
    d = record(rng, tower)
    rule = dict(PUBLIC_VT_RULE, kmax=rng.choice([1, 2, 10]), c1=rng.choice([0.5, 1.5, 9.0]))
    if seed % 3 == 0:
        rule.pop("fill")
    assert vt_merge(tower, d, rule) == public_merge(tower, d, rule)


def test_paired_bootstrap_sign():
    a = np.zeros(100)
    b = np.r_[np.full(10, 0.5), np.zeros(90)]
    r = paired_bootstrap(a, b)
    assert r["delta"] == pytest.approx(0.05)
    assert r["lo"] > 0 and r["n_up"] == 10 and r["n_down"] == 0
