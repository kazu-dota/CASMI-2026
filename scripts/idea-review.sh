#!/usr/bin/env bash
# Drive the idea-review protocol (.agents/protocols/idea-review.md) on idea issues:
#   round n: scientist -> data-scientist ; if review:revise: author (ideator) responds -> round n+1
# Stops at review:go / review:reject / review:split (max 2 rounds). The outcome labels are set by CI
# (lifecycle.yml); this script decides the next step from the same comment markers.
# Usage: scripts/idea-review.sh <issue>...   |   scripts/idea-review.sh --all
#   --all: every open kind:idea issue in status:idea or status:discussion
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

if [[ "${1:-}" == "--all" ]]; then
  mapfile -t issues < <(gh issue list --state open --label kind:idea --json number,labels -L 100 \
    -q '.[] | select([.labels[].name] | any(. == "status:idea" or . == "status:discussion")) | .number')
else
  issues=("$@")
fi
[[ ${#issues[@]} -gt 0 ]] || { echo "usage: $0 <issue>... | --all" >&2; exit 2; }

review_issue() {
  local n="$1" step action rnd who out
  for step in 1 2 3 4 5 6; do
    out="$(uv run --quiet python scripts/idea_review.py next "$n")" || return 1
    read -r action rnd who <<<"$out"
    echo "[idea-review] #$n step=$step action=$action round=$rnd ($who)"
    case "$action" in
      review)
        local role
        for role in ${who//,/ }; do
          AGENT_TASK=idea-review AGENT_TASK_NOTE="ラウンド ${rnd} の ${role} レビューを書く。" \
            scripts/run-agent.sh "$role" "$n"
        done ;;
      respond)
        AGENT_TASK=idea-review AGENT_TASK_NOTE="起票者として、ラウンド ${rnd} の指摘に応答し Issue 本文を改訂する。" \
          scripts/run-agent.sh ideator "$n" ;;
      done) return 0 ;;
    esac
  done
  echo "[idea-review] #$n: no convergence after $step steps; check the issue by hand" >&2
}

for n in "${issues[@]}"; do review_issue "$n"; done
