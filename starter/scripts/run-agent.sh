#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ "${1:-}" == data-scientist && "${AGENT_TASK:-}" != idea-review ]]; then
  uv run --quiet python -m scripts.check_plan "${2:?issue number}"
fi
exec bash scripts/launch-agent.sh "$@"
