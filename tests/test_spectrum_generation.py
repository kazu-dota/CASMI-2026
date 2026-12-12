import json

import pandas as pd
import pytest
from rdkit import Chem

from competition.kaggle.generation.build import patch_e160
from competition.kaggle.generation.parents import PROTON, find_parents
from competition.kaggle.generation.pipeline import insert87, select87
from competition.kaggle.generation.propose import MASS, Observation, proposals


def mass(s):
    return MASS(Chem.MolFromSmiles(s))


def spectrum(target, peaks):
    return pd.DataFrame(
        [
            dict(
                molecule_id="q",
                adduct="[M+H]+",
                precursor_mz=target + PROTON,
                ms2_mzs=[p + PROTON for p in peaks],
                ms2_normalized_intensities=[1.0] * len(peaks),
            )
        ]
    )


@pytest.mark.parametrize("nuc,product", [("CCO", "CCOC(C)=O"), ("CCN", "CCNC(C)=O")])
def test_acyl(nuc, product):
    parents = [("CC(=O)O", 0.8), (nuc, 0.6)]
    obs = Observation(spectrum(mass(product), [mass(nuc), mass("CC(=O)O")]))
    rows = proposals(obs, parents)
    assert any("acyl" in r["routes"] and r["support"] == 2 for r in rows)
    assert not proposals(Observation(spectrum(mass(product), [31.1])), parents)


def test_exchange_requires_two_parents_and_matching_mass():
    obs = Observation(spectrum(mass("CCCCCCC"), [mass("CCC")]))
    parents = [("CCCCC", 0.9), ("CCCCCC", 0.6)]
    assert not proposals(obs, parents[:1])
    assert any("exchange" in r["routes"] for r in proposals(obs, parents))
    assert not proposals(Observation(spectrum(mass("CCCCCCC") + 0.1, [mass("CCC")])), parents)


def test_two_step_needs_intermediate_ion():
    parent = "Oc1ccc(O)cc1"
    neutral = mass(parent) + 14.015650 + 42.010565
    obs = Observation(spectrum(neutral, [mass(parent), mass(parent) + 14.015650]))
    assert any("two_step" in r["routes"] for r in proposals(obs, [(parent, 0.7)]))
    assert not proposals(Observation(spectrum(neutral, [mass(parent)])), [(parent, 0.7)])


def test_reference_filters(tmp_path):
    ref = spectrum(150, [50, 60, 70, 80])
    ref["num_peaks"] = 4
    parts = []
    for i, lib in enumerate(["gnps", "enveda-np-examples", "enveda-180", "mona"]):
        parts.append(
            ref.assign(
                ingest_lib=lib,
                inchikey14=str(i),
                normalized_smiles="C" * (i + 2),
                precursor_mz=(200 if i == 3 else 150) + PROTON,
            )
        )
    train = tmp_path / "train.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(train)
    assert [s for s, _ in find_parents(train, spectrum(200, [50, 60, 70, 80]))["q"]] == ["CC"]


def test_slot_and_veto(tmp_path):
    base = ["C" * i for i in range(1, 26)]
    strong = {base[-1]: 0, "CO": 1}
    weak = {base[-1]: 1, "CO": 0}
    assert select87(base, ["CO"], [strong, weak] * 2) == base
    assert select87(base, ["CO"], [strong] * 3 + [{}]) == base
    assert select87(base, ["CO"], [strong] * 3 + [weak]) == base[:-1] + ["CO"]
    assert select87(base, ["C(C)"], [{base[-1]: 0, "C(C)": 1}] * 4) == base
    ids = ["a", "b"]
    pd.DataFrame(dict(molecule_id=ids, smiles=[";".join(base)] * 2)).to_csv(
        tmp_path / "submission.csv", index=False
    )
    pd.DataFrame(dict(molecule_id=ids, library_max=[0.8, 0.7])).to_parquet(
        tmp_path / "frozen_candidate_evidence.parquet"
    )
    state = {k: dict.fromkeys(ids, strong) for k in ["_v10_out", "_v9_out", "_cp_out", "_v11_out"]}
    insert87(tmp_path, dict.fromkeys(ids, ["CO"]), state)
    assert json.loads((tmp_path / "insert87.json").read_text()) == ["b"]


def test_patch_rejects_drift():
    with pytest.raises(ValueError):
        patch_e160("pass")
