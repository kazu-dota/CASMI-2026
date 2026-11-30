import pytest

from scripts.idea_review import Mark, has_review, outcome, parse_marker


def c(role: str, rnd: int, verdict: str | None = None) -> str:
    v = f" verdict={verdict}" if verdict else ""
    return f"<!-- idea-review role={role} round={rnd}{v} -->\n### review\nbody"


def test_parse_marker():
    assert parse_marker(c("scientist", 1, "go")) == Mark("scientist", 1, "go")
    assert parse_marker(c("author", 1)) == Mark("author", 1, None)
    assert parse_marker("\n\n" + c("data-scientist", 2, "reject")).verdict == "reject"


@pytest.mark.parametrize(
    "body",
    [
        "plain comment",
        "text first\n" + c("scientist", 1, "go"),  # marker must be on the first line
        c("scientist", 1),  # reviewer without verdict
        c("scientist", 1, "maybe"),
        c("prioritizer", 1, "go"),
        "<!-- idea-review role=scientist round=x verdict=go -->",
    ],
)
def test_parse_marker_rejects(body):
    assert parse_marker(body) is None


@pytest.mark.parametrize(
    ("sci", "ds", "rnd", "expected"),
    [
        ("go", "go", 1, "review:go"),
        ("reject", "reject", 1, "review:reject"),
        ("go", "revise", 1, "review:revise"),
        ("go", "reject", 1, "review:revise"),
        ("go", "go", 2, "review:go"),
        ("reject", "reject", 2, "review:reject"),
        ("go", "revise", 2, "review:split"),
        ("go", "reject", 2, "review:split"),
    ],
)
def test_outcome_table(sci, ds, rnd, expected):
    comments = [c("scientist", rnd, sci), c("data-scientist", rnd, ds)]
    assert outcome(comments) == (rnd, expected)


def test_incomplete_round_is_ignored():
    assert outcome([c("scientist", 1, "go")]) is None
    comments = [
        c("scientist", 1, "revise"),
        c("data-scientist", 1, "go"),
        c("author", 1),
        c("scientist", 2, "go"),  # round 2 not complete yet
    ]
    assert outcome(comments) == (1, "review:revise")


def test_latest_comment_in_same_round_wins():
    comments = [c("scientist", 1, "revise"), c("data-scientist", 1, "go"), c("scientist", 1, "go")]
    assert outcome(comments) == (1, "review:go")


def test_has_review():
    assert not has_review(["hello"])
    assert has_review(["hello", c("author", 1)])


def test_next_action_flow():
    from scripts.idea_review import next_action

    log: list[str] = []
    assert next_action(log) == ("review", 1, ["scientist", "data-scientist"])
    log.append(c("scientist", 1, "revise"))
    assert next_action(log) == ("review", 1, ["data-scientist"])
    log.append(c("data-scientist", 1, "go"))
    assert next_action(log) == ("respond", 1, ["author"])
    log.append(c("author", 1))
    assert next_action(log) == ("review", 2, ["scientist", "data-scientist"])
    log.append(c("scientist", 2, "go"))
    log.append(c("data-scientist", 2, "revise"))
    assert next_action(log) == ("done", 2, ["review:split"])


def test_next_action_done_on_go():
    from scripts.idea_review import next_action

    log = [c("scientist", 1, "go"), c("data-scientist", 1, "go")]
    assert next_action(log) == ("done", 1, ["review:go"])
