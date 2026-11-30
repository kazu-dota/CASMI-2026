#!/usr/bin/env bash
# Queue a GPU job so that only one runs at a time on the single local GPU.
# Usage: scripts/gpu-run.sh <exp-id> -- <command...>
#   status: tsp        output: tsp -c <job-id>        wait: tsp -w <job-id>
set -euo pipefail

exp="${1:?exp-id}"; shift
[[ "${1:-}" == "--" ]] && shift
[[ $# -gt 0 ]] || { echo "command required" >&2; exit 2; }
command -v tsp >/dev/null || { echo "task-spooler が必要です: sudo apt install task-spooler" >&2; exit 1; }

root="$(git rev-parse --show-toplevel)"
mkdir -p "$root/logs/gpu"
tsp -S 1 >/dev/null
cmd="cd $(printf '%q' "$PWD") && $(printf '%q ' "$@")"
id="$(tsp -L "$exp" bash -lc "$cmd")"
echo "queued GPU job $id ($exp)"
