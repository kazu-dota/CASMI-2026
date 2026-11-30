"""Mechanical state transitions driven by PR / issue events.

opened : experiment PR opened  -> linked issue: status:ready -> status:in-progress
review : PR passes CI / marked ready -> linked issue: status:in-review
closed : PR closed -> linked issue gets result:* (and is closed if not merged);
         a row is appended to wiki/Experiment-Log.md on the default branch.
approve: issue labeled approved:ready by an approver -> status:ready
         (label added by a non-approver is removed; an idea without review:go gets a warning)
comment: idea-review comment on an idea issue -> status:idea -> status:discussion and
         the review:* outcome label (see .agents/protocols/idea-review.md)
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

from idea_review import OUTCOME_LABELS, has_review, outcome
from policy import ROOT, approvers, gh_json, policy, run

LOG = ROOT / "wiki" / "Experiment-Log.md"
STATUS_LABELS = [
    "status:idea",
    "status:discussion",
    "status:triaged",
    "status:ready",
    "status:in-progress",
    "status:in-review",
]


def linked_issues(body: str) -> list[int]:
    return [int(n) for n in re.findall(r"(?i)\b(?:closes|fixes|resolves)\s+#(\d+)", body or "")]


def set_status(repo: str, issue: int, status: str) -> None:
    current = {lb["name"] for lb in gh_json("api", f"repos/{repo}/issues/{issue}")["labels"]}
    for s in STATUS_LABELS:
        if s in current and s != status:
            run("gh", "issue", "edit", str(issue), "-R", repo, "--remove-label", s)
    run("gh", "issue", "edit", str(issue), "-R", repo, "--add-label", status)


def metrics_at(repo: str, exp_id: str, sha: str) -> dict | None:
    try:
        data = gh_json("api", f"repos/{repo}/contents/experiments/{exp_id}/metrics.json?ref={sha}")
        return json.loads(base64.b64decode(data["content"]))
    except Exception:
        return None


def on_pr(kind: str, event: dict, repo: str) -> None:
    pr = event["pull_request"]
    cfg = policy()
    head = pr["head"]["ref"]
    if not head.startswith(cfg["experiment_branch_prefix"]):
        return
    issues = linked_issues(pr.get("body", ""))
    if kind == "opened":
        for i in issues:
            set_status(repo, i, "status:in-progress")
    elif kind == "review":
        for i in issues:
            set_status(repo, i, "status:in-review")
    elif kind == "closed":
        labels = {lb["name"] for lb in pr.get("labels", [])}
        result = next((lb for lb in sorted(labels) if lb.startswith("result:")), None)
        result = result or ("result:adopted" if pr.get("merged") else "result:rejected")
        exp_id = head[len(cfg["experiment_branch_prefix"]) :]
        m = metrics_at(repo, exp_id, pr["head"]["sha"])
        cv = f"{m['cv']:.4f}" if m else "-"
        for i in issues:
            for s in STATUS_LABELS:
                run("gh", "issue", "edit", str(i), "-R", repo, "--remove-label", s, check=False)
            run("gh", "issue", "edit", str(i), "-R", repo, "--add-label", result)
            if not pr.get("merged"):
                run(
                    "gh",
                    "issue",
                    "close",
                    str(i),
                    "-R",
                    repo,
                    "-c",
                    f"PR #{pr['number']} は merge されずに close されました({result})。",
                )
        row = (
            f"| {date.today().isoformat()} | #{pr['number']} | {pr['title']} | "
            f"{result.removeprefix('result:')} | {cv} | "
            f"{', '.join(f'#{i}' for i in issues) or '-'} |\n"
        )
        with LOG.open("a", encoding="utf-8") as f:
            f.write(row)
        with Path(os.environ.get("GITHUB_OUTPUT", os.devnull)).open("a") as out:
            out.write("log_changed=true\n")


def on_issue_labeled(event: dict, repo: str) -> None:
    label = event["label"]["name"]
    if label != "approved:ready":
        return
    issue = event["issue"]["number"]
    actor = event["sender"]["login"]
    if actor not in approvers():
        run("gh", "issue", "edit", str(issue), "-R", repo, "--remove-label", label)
        run(
            "gh",
            "issue",
            "comment",
            str(issue),
            "-R",
            repo,
            "-b",
            f"`{label}` は承認者のみが付与できます(付与者: {actor})。ラベルを外しました。",
        )
        return
    set_status(repo, issue, "status:ready")
    labels = {lb["name"] for lb in event["issue"].get("labels", [])}
    if "kind:idea" in labels and "review:go" not in labels:
        run(
            "gh",
            "issue",
            "comment",
            str(issue),
            "-R",
            repo,
            "-b",
            "⚠️ この Issue は批判的レビューで `review:go` になっていない状態で承認されました"
            "(人間の判断が優先されます)。"
            "レビューの手順は `.agents/protocols/idea-review.md` を参照してください。",
        )


def issue_comments(repo: str, issue: int) -> list[str]:
    pages = gh_json("api", "--paginate", "--slurp", f"repos/{repo}/issues/{issue}/comments") or []
    flat = [c for page in pages for c in page] if pages and isinstance(pages[0], list) else pages
    return [c.get("body", "") for c in sorted(flat, key=lambda c: c["created_at"])]


def on_issue_comment(event: dict, repo: str) -> None:
    issue = event["issue"]
    if issue.get("pull_request") or issue.get("state") != "open":
        return
    labels = {lb["name"] for lb in issue.get("labels", [])}
    if "kind:idea" not in labels:
        return
    comments = issue_comments(repo, issue["number"])
    if not has_review(comments):
        return
    if "status:idea" in labels:
        set_status(repo, issue["number"], "status:discussion")
    result = outcome(comments)
    if result is None:
        return
    rnd, label = result
    if label in labels:
        return
    for old in OUTCOME_LABELS:
        if old in labels:
            run("gh", "issue", "edit", str(issue["number"]), "-R", repo, "--remove-label", old)
    run("gh", "issue", "edit", str(issue["number"]), "-R", repo, "--add-label", label)
    nxt = {
        "review:go": "優先順位付け(prioritizer)がスコアを付けます。",
        "review:revise": "起票者が応答と本文の改訂をして、次のラウンドを起動してください。",
        "review:reject": "優先順位付けが理由を添えて close します(人間が覆してもよい)。",
        "review:split": "2 ラウンドで合意できませんでした。人間が判断してください。",
    }[label]
    run(
        "gh",
        "issue",
        "comment",
        str(issue["number"]),
        "-R",
        repo,
        "-b",
        f"🤖 idea-review ラウンド {rnd} の集計: **`{label}`**。{nxt}",
    )


def main() -> int:
    kind = sys.argv[1]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    repo = os.environ["GITHUB_REPOSITORY"]
    if kind == "approve":
        on_issue_labeled(event, repo)
    elif kind == "comment":
        on_issue_comment(event, repo)
    else:
        on_pr(kind, event, repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
