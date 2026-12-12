"""Aggregate idea-review verdicts posted as Issue comments.

Protocol: .agents/protocols/idea-review.md. Each review comment starts with a marker like
    <!-- idea-review role=scientist round=1 verdict=revise -->
This module is pure (no gh / network) so that it can be unit-tested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_ROUNDS = 2
REVIEWERS = ("scientist", "data-scientist")
VERDICTS = ("go", "revise", "reject")
OUTCOME_LABELS = ["review:go", "review:revise", "review:reject", "review:split"]

_MARKER = re.compile(r"<!--\s*idea-review\s+([^>]*?)\s*-->")
_ATTR = re.compile(r"(\w[\w-]*)=([\w-]+)")


@dataclass(frozen=True)
class Mark:
    role: str
    round: int
    verdict: str | None


def parse_marker(body: str) -> Mark | None:
    """Return the marker on the first non-empty line of a comment, if any."""
    first = next((ln for ln in (body or "").splitlines() if ln.strip()), "")
    m = _MARKER.search(first)
    if not m:
        return None
    attrs = dict(_ATTR.findall(m.group(1)))
    role = attrs.get("role")
    try:
        rnd = int(attrs.get("round", ""))
    except ValueError:
        return None
    verdict = attrs.get("verdict")
    if role not in (*REVIEWERS, "author") or rnd < 1:
        return None
    if role in REVIEWERS and verdict not in VERDICTS:
        return None
    return Mark(role, rnd, verdict if role in REVIEWERS else None)


def outcome(comments: list[str]) -> tuple[int, str] | None:
    """Return (round, outcome label) for the latest round both reviewers completed.

    Comments must be in chronological order; a later comment by the same reviewer in the
    same round replaces the earlier one. Returns None if no round is complete yet.
    """
    verdicts: dict[int, dict[str, str]] = {}
    for body in comments:
        mark = parse_marker(body)
        if mark and mark.role in REVIEWERS:
            verdicts.setdefault(mark.round, {})[mark.role] = mark.verdict
    complete = [r for r, v in verdicts.items() if all(x in v for x in REVIEWERS)]
    if not complete:
        return None
    rnd = max(complete)
    vs = {verdicts[rnd][x] for x in REVIEWERS}
    if vs == {"go"}:
        return rnd, "review:go"
    if vs == {"reject"}:
        return rnd, "review:reject"
    return rnd, ("review:revise" if rnd < MAX_ROUNDS else "review:split")


def has_review(comments: list[str]) -> bool:
    return any(parse_marker(b) for b in comments)


def next_action(comments: list[str]) -> tuple[str, int, list[str]]:
    """Decide the next step of the protocol for scripts/idea-review.sh.

    Returns one of
      ("review", round, [missing reviewers])  - reviewers still to post in this round
      ("respond", round, ["author"])          - author must respond / revise before next round
      ("done", round, [outcome label])        - nothing left for agents (go / reject / split)
    """
    marks = [m for m in map(parse_marker, comments) if m]
    result = outcome(comments)
    if result is None:
        rnd = max((m.round for m in marks if m.role in REVIEWERS), default=1)
    else:
        rnd, label = result
        if label != "review:revise":
            return "done", rnd, [label]
        if not any(m.role == "author" and m.round == rnd for m in marks):
            return "respond", rnd, ["author"]
        rnd += 1
    posted = {m.role for m in marks if m.role in REVIEWERS and m.round == rnd}
    return "review", rnd, [r for r in REVIEWERS if r not in posted]


def _main(argv: list[str]) -> int:
    """CLI: python scripts/idea_review.py next <issue>  ->  prints "<action> <round> <a,b>"."""
    import json
    import subprocess

    if len(argv) != 3 or argv[1] != "next":
        print(_main.__doc__)
        return 2
    out = subprocess.run(
        ["gh", "issue", "view", argv[2], "--json", "comments"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    comments = [c["body"] for c in json.loads(out)["comments"]]
    action, rnd, who = next_action(comments)
    print(action, rnd, ",".join(who))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main(sys.argv))
