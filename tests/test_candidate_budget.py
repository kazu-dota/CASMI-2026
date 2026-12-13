import json

import pandas as pd

from competition.kaggle.generation import budget_eval
from competition.kaggle.generation.audit import EXP
from competition.kaggle.generation.budget import (
    blind_choices,
    external_choices,
    prioritize,
    source_order,
)
from competition.kaggle.generation.budget_eval import blind, measure, replace_tail, selection_detail
from harness.eval import run


def test_order_matches_internal_round_robin_without_duplicates():
    raw = dict(
        fusion_overflow={"q": ["OCC", "CCS"]},
        engine2={"q": {"smiles": ["CN", "C"]}},
        base_tail={"q": ["CCN"]},
        pubchem={"q": {"pc": ["CCO"]}},
    )
    vt = {"q": {"smiles": ["CCC"]}}
    assert source_order(raw, vt, "q") == ["CCO", "CN", "CCN", "CCC", "CCS", "C"]


def test_rare_ions_and_duplicate_ion_handling():
    matches = {"a": [30, 30], "b": [30], "c": [40], "d": [30, 50]}
    assert prioritize(matches, ["b", "c", "d", "a"]) == ["d", "c", "b", "a"]
    assert prioritize({}, []) == []


def test_external_filters_protect_known_structures_and_limit_cost():
    base = ["C", "CC", "CCO"]
    row = {
        "order": ["OCC", "CO", "CN", "CCS", "CCC"],
        "matches": {"OCC": [1], "CN": [2], "CCS": [2], "CCC": [3]},
    }
    assert external_choices(row, base, 0.5) == {
        "internal": ["CO", "CN"],
        "intersection": ["CN", "CCS"],
        "evidence": ["CCC", "CN"],
    }
    assert not any(external_choices(row, base, 0.8).values())
    assert not any(external_choices(row, base[:2], 0.5).values())
    assert not any(external_choices(row, base, float("nan")).values())


def test_blind_ties_do_not_depend_on_original_order():
    matches = {"CCN": [50], "CCO": [50], "CCC": [50]}
    result = blind_choices("q", matches)
    assert result == blind_choices("q", dict(reversed(list(matches.items()))))
    assert result["hash"] == result["evidence"]
    assert len(result["hash"]) == 2


def test_fixed_24_replaces_exactly_one_and_counts_second_slot():
    base = ["C" * i for i in range(1, 26)]
    assert replace_tail(base, []) == base
    assert replace_tail(base, ["CCO", "CCN"]) == base[:-1] + ["CCO"]
    assert replace_tail(base[:4], ["CCO"]) == base[:4] + ["CCO"]
    stats = measure({"a": ["CCO", "CCN"], "b": []}, {"a": "NCC", "b": "C"})
    assert stats == dict(nonempty=1, proposals=2, first=0, second=1)


def test_bootstrap_counts_queries_without_candidates():
    frame = pd.DataFrame(dict(possible=[True, False], expected=[1.0, 0], actual=[True, False]))
    assert selection_detail(frame) == dict(
        queries=2, reachable=1, selected=1, expected_uniform=1.0, gain_ci95=[0, 0]
    )


def test_blind_uniform_control_uses_unique_keys_and_all_queries(tmp_path):
    pool = {
        "q": {"matches": {"CCO": [45], "OCC": [45], "CCN": [44], "CCS": [61]}},
        "r": {"matches": {}},
    }
    (tmp_path / "budget_pool.json").write_text(json.dumps(pool))
    (tmp_path / "truth.csv").write_text("id,answer\nq,CCS\nr,C\n")
    result = blind(tmp_path)
    assert result["all"]["queries"] == 2
    assert result["all"]["expected_uniform"] == 2 / 3
    assert result["evidence"]["proposals"] == 2
    assert result["all"]["selected"] == 1


def test_external_and_blind_reports_keep_original_metric(tmp_path_factory, monkeypatch):
    # Windows の長い一時ディレクトリでも評価結果のパスを短く保つ。
    tmp_path = tmp_path_factory.mktemp("b")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    dest = tmp_path / "experiments" / EXP
    base = dest / "artifacts"
    for label in ("before", "after", "ext", "val_np"):
        folder = base / label
        folder.mkdir(parents=True)
        metric = {"scores": {"mrr@25": 0.5 if label == "after" else 0, "n": 1}}
        (folder / "metrics.json").write_text(json.dumps(metric))
    (base / "before.csv").write_text("id,rank,candidate\nq,1,C\nq,2,CC\nq,3,CCC\n")
    evidence = base / "evidence.parquet"
    pd.DataFrame({"molecule_id": ["q"], "library_max": [0.1]}).to_parquet(evidence)
    for label in ("ext", "val_np"):
        folder = base / label
        pool = {"q": {"matches": {"CCO": [45]}, "order": ["CCO"]}}
        (folder / "budget_pool.json").write_text(json.dumps(pool))
        (folder / "truth.csv").write_text("id,answer\nq,CCO\n")
        (folder / "reach.csv").write_text("id,old,any\nq,False,False\n")
        budget_eval.blind(folder)
    budget_eval.external(base, evidence)
    budget_eval.write_report(base)
    report = json.loads((dest / "budget.json").read_text())
    assert report["external_comparison"]["reached_by_both"] == 1
    assert report["blind"]["val_np"]["both_miss"]["selected"] == 1
    metric = json.loads((dest / "metrics.json").read_text())
    assert metric["cv"] == 0.5
    assert metric["scores"]["budget_evidence/mrr@25"] == 0.25
