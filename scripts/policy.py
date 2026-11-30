"""Shared helpers for CI scripts: policy config, git and gh wrappers."""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def policy() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["tool"]["harness"]


def run(*args: str, check: bool = True) -> str:
    out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=check)
    return out.stdout


def gh_json(*args: str):
    text = run("gh", *args)
    return json.loads(text) if text.strip() else None


def approvers() -> set[str]:
    """Logins allowed to apply human-only labels. Defaults to the repository owner."""
    raw = os.environ.get("APPROVERS") or os.environ.get("GITHUB_REPOSITORY_OWNER", "")
    return {x.strip() for x in raw.split(",") if x.strip()}


def matches_any(path: str, globs: list[str]) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, g) or fnmatch.fnmatch(name, g) for g in globs)


def is_protected(path: str) -> bool:
    return any(
        path == p or (p.endswith("/") and path.startswith(p)) for p in policy()["protected_paths"]
    )


def label_adders(repo: str, number: int, label: str) -> list[str]:
    """Return actors who added `label` to issue/PR `number`, oldest first."""
    events = gh_json("api", "--paginate", "--slurp", f"repos/{repo}/issues/{number}/events") or []
    flat = (
        [e for page in events for e in page] if events and isinstance(events[0], list) else events
    )
    return [
        e["actor"]["login"]
        for e in flat
        if e.get("event") == "labeled"
        and e.get("label", {}).get("name") == label
        and e.get("actor")
    ]


def upsert_comment(repo: str, number: int, marker: str, body: str) -> None:
    body = f"{marker}\n{body}"
    comments = gh_json("api", "--paginate", "--slurp", f"repos/{repo}/issues/{number}/comments")
    flat = [c for page in comments or [] for c in page]
    mine = [c for c in flat if c.get("body", "").startswith(marker)]
    payload = json.dumps({"body": body})
    if mine:
        endpoint = f"repos/{repo}/issues/comments/{mine[-1]['id']}"
        method = "PATCH"
    else:
        endpoint = f"repos/{repo}/issues/{number}/comments"
        method = "POST"
    subprocess.run(
        ["gh", "api", "-X", method, endpoint, "--input", "-"],
        input=payload,
        text=True,
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
