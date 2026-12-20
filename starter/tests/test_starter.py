import tomllib
from pathlib import Path

import pytest
import yaml

from competition.eval_impl import METRIC
from harness.eval.run import load_predictions, load_truth
from scripts.check_plan import check

ROOT = Path(__file__).resolve().parents[1]


def test_demo_and_policy():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    policy = cfg["tool"]["harness"]
    assert policy["primary_metric"] == METRIC.name
    assert policy["higher_is_better"] == METRIC.higher_is_better
    pred = load_predictions(ROOT / "examples/pred.csv")
    truth = load_truth(ROOT / "examples/truth.csv")
    assert METRIC(pred, truth)["accuracy"] == 0.75
    with pytest.raises(ValueError):
        METRIC({}, truth)


def test_launch_requires_plan_review_and_approval():
    fields = yaml.safe_load((ROOT / ".github/ISSUE_TEMPLATE/idea.yml").read_text(encoding="utf8"))
    plan = "\n".join("### " + f["attributes"]["label"] + "\n記入例" for f in fields["body"])
    labels = ["kind:idea", "review:go", "approved:ready", "status:ready"]
    issue = {"state": "open", "labels": [{"name": v} for v in labels], "body": plan}
    comments = [
        f"<!-- idea-review role={role} round=1 verdict=go -->"
        for role in ("scientist", "data-scientist")
    ]
    check(issue, comments, True)
    for change, reviews, approved in [
        ({"state": "closed"}, comments, True),
        ({"body": ""}, comments, True),
        ({"labels": issue["labels"][:-1]}, comments, True),
        ({}, comments[:1], True),
        ({}, comments, False),
        ({}, comments + ["<!-- idea-review role=scientist round=2 verdict=reject -->"], True),
    ]:
        with pytest.raises(ValueError):
            check(issue | change, reviews, approved)
