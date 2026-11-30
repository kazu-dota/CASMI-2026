"""PR policy checks + experiment report (run by .github/workflows/pr-policy.yml).

Checks
  1. PR body has the required sections (experiment PRs: hypothesis/change/result/conclusion
     and `Closes #n`).
  2. Protected paths changed -> `approved:eval-change` must have been added by an approver.
  3. Human-only labels present on the PR were added by an approver.
  4. Experiment PRs ship a valid experiments/<id>/metrics.json; a comparison table against
     the best adopted experiment on the base branch is posted as a sticky comment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import jsonschema
from policy import ROOT, approvers, is_protected, label_adders, policy, run, upsert_comment

MARKER = "<!-- pr-policy -->"
SCHEMA = json.loads((ROOT / "harness/tracking/metrics.schema.json").read_text(encoding="utf-8"))


def changed_files(base: str) -> list[str]:
    return [p for p in run("git", "diff", "--name-only", f"origin/{base}...HEAD").splitlines() if p]


def base_metrics(base: str) -> list[dict]:
    paths = run("git", "ls-tree", "-r", "--name-only", f"origin/{base}", "experiments/")
    out = []
    for p in paths.splitlines():
        if p.endswith("/metrics.json"):
            try:
                out.append(json.loads(run("git", "show", f"origin/{base}:{p}")))
            except json.JSONDecodeError:
                continue
    return out


def fmt(x) -> str:
    return f"{x:.4f}" if isinstance(x, int | float) else str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", action="store_true", help="post/update the sticky PR comment")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = policy()
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    pr = event["pull_request"]
    repo = os.environ["GITHUB_REPOSITORY"]
    number = pr["number"]
    body = pr.get("body") or ""
    head = pr["head"]["ref"]
    base = pr["base"]["ref"]
    labels = {lb["name"] for lb in pr.get("labels", [])}
    is_exp = head.startswith(cfg["experiment_branch_prefix"])
    exp_id = head[len(cfg["experiment_branch_prefix"]) :] if is_exp else None

    errors: list[str] = []
    lines: list[str] = ["## PR ポリシーチェック", ""]

    # 1. sections
    required = cfg["experiment_pr_sections"] if is_exp else cfg["other_pr_sections"]
    missing = [s for s in required if s not in body]
    if missing:
        errors.append(f"PR 本文に必須見出しがありません: {', '.join(missing)}")
    if is_exp and not re.search(r"(?i)\b(closes|fixes|resolves)\s+#\d+", body):
        errors.append("実験 PR には `Closes #<issue>` が必要です(1 Issue = 1 PR)")

    # 2/3. protected paths and human-only labels
    files = changed_files(base)
    protected = [f for f in files if is_protected(f)]
    allowed = approvers()
    if protected:
        lines.append(f"- 保護対象の変更: {', '.join(f'`{f}`' for f in protected)}")
        if "approved:eval-change" not in labels:
            errors.append("保護対象の変更には、人間による `approved:eval-change` ラベルが必要です")
    for label in sorted(labels & set(cfg["human_only_labels"])):
        adders = label_adders(repo, number, label)
        if not adders or adders[-1] not in allowed:
            errors.append(f"`{label}` は承認者({', '.join(sorted(allowed))})のみが付与できます")

    # 4. metrics
    if is_exp:
        mfiles = [f for f in files if f.startswith("experiments/") and f.endswith("/metrics.json")]
        if not mfiles:
            errors.append(f"実験 PR には `experiments/{exp_id}/metrics.json` が必要です")
        baseline = base_metrics(base)
        hib = cfg["higher_is_better"]
        best = None
        if baseline:
            best = (max if hib else min)(baseline, key=lambda m: m["cv"])
        rows = []
        for f in mfiles:
            path = ROOT / f
            if not path.exists():  # deleted in this PR
                continue
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
                jsonschema.validate(m, SCHEMA)
            except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                errors.append(f"`{f}` が不正です: {str(e).splitlines()[0]}")
                continue
            if m["exp_id"] != f.split("/")[1]:
                errors.append(f"`{f}` の exp_id がディレクトリ名と一致しません")
            delta = "" if best is None else fmt(m["cv"] - best["cv"])
            rows.append(f"| `{m['exp_id']}` | {fmt(m['cv'])} | {delta} | `{m['git_sha'][:7]}` |")
        lines += ["", f"### 実験結果({cfg['primary_metric']})", ""]
        ref = f"`{best['exp_id']}` = {fmt(best['cv'])}" if best else "なし(初回)"
        lines.append(f"比較対象(`{base}` 上の最良採用実験): {ref}")
        lines += ["", "| exp | CV | Δ vs best | sha |", "|---|---|---|---|", *rows]

    lines += ["", "### 結果"]
    lines += [f"- ❌ {e}" for e in errors] or ["- ✅ すべてのチェックを通過"]
    report = "\n".join(lines)

    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report + "\n")
    if args.post:
        upsert_comment(repo, number, MARKER, report)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
