import json

import pandas as pd
import pytest
from rdkit import Chem

from competition.kaggle.generation import diagnose
from competition.kaggle.generation.build import patch_e160
from competition.kaggle.generation.complements import products, read_parts
from competition.kaggle.generation.diagnose import (
    IgnorePeaks,
    availability,
    check_products,
    decompositions,
    internal_candidates,
    reverse_index,
    scan_batch,
)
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


def test_diagnostic_peak_ablation_keeps_precursor_and_connectivity():
    parents = [("CC(=O)O", 0.8), ("CCO", 0.6)]
    target = "CCOC(C)=O"
    obs = IgnorePeaks(spectrum(mass(target), [31.1]))
    rows = proposals(obs, parents)
    assert check_products(rows, target)
    assert not check_products(rows, "CCCC(=O)O")
    assert not proposals(IgnorePeaks(spectrum(mass(target) + 0.1, [])), parents)
    assert check_products([{"formula": "C3H6O3", "smiles": "CC(O)C(=O)O"}], "C[C@H](O)C(=O)O")


def test_diagnostic_cut_requires_matched_endpoints_and_distinct_sources():
    assert not decompositions(Chem.MolFromSmiles("C1CCCCC1"))
    pairs = decompositions(Chem.MolFromSmiles("CCOC(C)=O"))
    a, b = ("exchange", "*C(C)=O", 8), ("exchange", "*OCC", 6)
    assert (a, b) in pairs
    assert (("acid", "CC(=O)O", 0), ("nuc", "CCO", 0)) in pairs
    obs = Observation(spectrum(mass("CCOC(C)=O"), [mass("CCO")]))
    sources = {a: {"p"}, b: {"p"}}
    assert availability({(a, b)}, sources, {"p"}, obs) == "missing_pair"
    sources[b].add("q")
    assert availability({(a, b)}, sources, set(), obs) == "remote_pair"
    assert availability({(a, b)}, sources, {"p", "q"}, obs) == "local_pair"


def test_catalog_is_masked_before_search_and_reverse_diagnosis(tmp_path):
    acid, nuc, target = "CC(=O)O", "CCO", "CCOC(C)=O"
    files = [scan_batch([acid, nuc], tmp_path / "parts.parquet")]
    wanted = {("acid", acid, 0), ("nuc", nuc, 0)}
    both = Observation(spectrum(mass(target), [mass(acid), mass(nuc)]))
    single = Observation(spectrum(mass(target), [mass(acid)]))
    for library in [{acid}, {acid, nuc}]:
        by_mass, local = read_parts(files, library, {acid})
        index = reverse_index(files, library, wanted)
        assert (("nuc", nuc, 0) in index) == (nuc in library)
        assert check_products(products(both, local[acid], by_mass), target) == (nuc in library)
        assert not products(single, local[acid], by_mass)
    _, local = read_parts(files, {acid, nuc}, {acid, nuc})
    assert not products(both, local[acid] | local[nuc], by_mass)


def test_complementary_fragment_exchange_keeps_peak_and_element_constraints(tmp_path):
    target = "CCCCCCC"
    files = [scan_batch(["CCCC", "CCCCCC", "CCCCCO"], tmp_path / "parts.parquet")]
    obs = Observation(spectrum(mass(target), [mass("CC")]))
    for partner in ("CCCCCC", "CCCCCO"):
        by_mass, local = read_parts(files, {"CCCC", partner}, {"CCCC"})
        assert check_products(products(obs, local["CCCC"], by_mass), target) == (
            partner == "CCCCCC"
        )
        blank = Observation(spectrum(mass(target), [31.1]))
        assert not products(blank, local["CCCC"], by_mass)


def test_internal_candidates_remove_existing_and_duplicate_structures(tmp_path):
    payload = {
        "fusion_overflow": {"q": ["CO", "CCN"]},
        "base_tail": {"q": ["OCC", "NCC"]},
        "engine2": {"q": {"smiles": ["CCC"]}},
        "pubchem": {"q": {"pc": ["CCCC"]}},
    }
    (tmp_path / "e004_candidate_inputs.json").write_text(json.dumps(payload))
    (tmp_path / "vt_lists.json").write_text(json.dumps({"q": {"smiles": ["CCS"]}}))
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nq,OC;CCO\n")
    assert internal_candidates(tmp_path) == {"q": {"CCN", "CCC", "CCCC", "CCS"}}


def test_generation_diagnosis_end_to_end(tmp_path):
    base = tmp_path / "artifacts"
    target = "CCOC(C)=O"
    test = spectrum(mass(target), [31, 33, 35, 37])
    train = spectrum(mass("CCCC"), [31, 33, 35, 37]).assign(
        num_peaks=4, ingest_lib="sample", inchikey14="a", normalized_smiles="CCCC"
    )
    for label, filename in [("ext", "cv_test.parquet"), ("val_np", "test.parquet")]:
        folder = base / label
        folder.mkdir(parents=True)
        test.to_parquet(folder / filename)
        train.to_parquet(folder / "masked.parquet")
        (folder / "truth.csv").write_text(f"id,answer\nq,{target}\n")
        (folder / "reach.csv").write_text("id,n,old,any\nq,0,False,False\n")
    (base / "before.csv").write_text("id,rank,candidate\nq,1,CCCC\n")
    (base / "ext/submission.csv").write_text("molecule_id,smiles\nq,CCCC\n")
    payload = dict(fusion_overflow={}, base_tail={}, engine2={}, pubchem={})
    (base / "ext/e004_candidate_inputs.json").write_text(json.dumps(payload))
    (base / "ext/vt_lists.json").write_text("{}")
    diagnose.main(base, base / "ext", base / "val_np")
    report = json.loads((tmp_path / "diagnosis.json").read_text())
    assert report["ext_control_misses"]["stages"] == {"missing_pair": 1}
    assert report["val_np_both_miss"]["complement_reached"] == 0
    assert "common" not in report["val_np"]
