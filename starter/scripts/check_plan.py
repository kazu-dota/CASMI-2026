"""Check the experiment Issue before launching an implementation worktree."""

import os
import re
import sys

import yaml

from scripts.idea_review import outcome, parse_marker
from scripts.policy import ROOT, approvers, gh_json, label_adders, run


def check(issue, comments, authorized):
    if issue["state"] != "open" or "pull_request" in issue:
        raise ValueError("未完了の実験 Issue を指定してください")
    labels = {label["name"] for label in issue["labels"]}
    required = {"kind:idea", "review:go", "approved:ready", "status:ready"}
    if not authorized or not required <= labels:
        raise ValueError("レビュー通過と承認者による着手承認が必要です")
    result = outcome(comments)
    rounds = [mark.round for body in comments if (mark := parse_marker(body))]
    if not result or result != (max(rounds), "review:go"):
        raise ValueError("最新ラウンドの両者の go 判定を確認してください")
    form = ROOT / ".github/ISSUE_TEMPLATE/idea.yml"
    fields = yaml.safe_load(form.read_text(encoding="utf-8"))["body"]
    sections = re.split(r"(?m)^### ", (issue["body"] or "").replace("\r\n", "\n"))
    answers = {}
    for section in sections[1:]:
        label, _, value = section.partition("\n")
        answers[label.strip()] = value.strip()
    for field in fields:
        label = field["attributes"]["label"]
        if answers.get(label, "") in {"", "_No response_"}:
            raise ValueError(f"計画に未記入の項目があります。{label}")


def main(number):
    repo = run("gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner").strip()
    os.environ.setdefault("GITHUB_REPOSITORY_OWNER", repo.split("/")[0])
    path = f"repos/{repo}/issues/{number}"
    issue = gh_json("api", path)
    pages = gh_json("api", "--paginate", "--slurp", path + "/comments")
    comments = [c["body"] for page in pages for c in page]
    adders = label_adders(repo, number, "approved:ready")
    check(issue, comments, bool(adders) and adders[-1] in approvers())


if __name__ == "__main__":
    try:
        main(int(sys.argv[1]))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
