"""Fail if tracked files include competition data, weights, secrets or oversized files."""

from __future__ import annotations

import sys

from policy import ROOT, matches_any, policy, run


def main() -> int:
    cfg = policy()
    limit = cfg["max_file_mb"] * 1024 * 1024
    problems: list[str] = []
    for path in run("git", "ls-files").splitlines():
        if matches_any(path, cfg["forbidden_globs"]):
            problems.append(f"禁止パターンに一致: {path}")
            continue
        f = ROOT / path
        if f.is_file() and f.stat().st_size > limit:
            problems.append(f"{cfg['max_file_mb']}MB 超: {path} ({f.stat().st_size / 1e6:.1f}MB)")
    for p in problems:
        print(f"::error::{p}")
    if problems:
        print("競技データ・重み・秘密情報はコミットしないでください(AGENTS.md 原則5)。")
        return 1
    print("guard_files: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
