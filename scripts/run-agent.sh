#!/usr/bin/env bash
# Launch a role agent with Claude Code or Codex through one entry point.
# Usage: scripts/run-agent.sh <role> <issue|pr number> [claude|codex]
# Used from the CLI, from a phone session, and by .github/workflows/agent-dispatch.yml.
# Optional: AGENT_TASK=<protocol> runs the role on .agents/protocols/<protocol>.md instead of
# its default duty (no worktree); AGENT_TASK_NOTE adds a line to the prompt (e.g. the round).
set -euo pipefail
task="${AGENT_TASK:-}"

role="${1:?role}"; target="${2:?issue or pr number}"; engine_override="${3:-}"
root="$(git rev-parse --show-toplevel)"
cd "$root"

read -r engine role_file worktree < <(uv run --quiet python - "$role" <<'PY'
import sys, yaml
r = yaml.safe_load(open("agents.yml", encoding="utf-8"))["roles"].get(sys.argv[1])
if r is None:
    sys.exit(f"unknown role: {sys.argv[1]}")
print(r["engine"], r["role_file"], str(r.get("worktree", False)).lower())
PY
)
engine="${engine_override:-$engine}"

workdir="$root"
if [[ "$worktree" == "true" && -z "$task" ]]; then
  workdir="$root/.worktrees/$target"
  if [[ ! -d "$workdir" ]]; then
    git fetch -q origin
    git worktree add -q --detach "$workdir" origin/main
  fi
fi

repo="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
prompt="あなたは「${role}」ロールです。まず AGENTS.md と ${role_file} を読み、それに従ってください。
対象: ${repo} の #${target}(gh issue view ${target} または gh pr view ${target} で内容を確認)。
作業ディレクトリ: ${workdir}
完了したら、成果と次に起動すべきロール(あれば)を対象の Issue / PR にコメントで報告してください。"
if [[ -n "$task" ]]; then
  [[ -f "$root/.agents/protocols/${task}.md" ]] || { echo "unknown task: $task" >&2; exit 2; }
  prompt+="
今回のタスク: .agents/protocols/${task}.md の手順と書式に従い、${role} の担当部分だけを行ってください(通常の責務は行わず、別の報告コメントも書かない)。${AGENT_TASK_NOTE:-}"
fi

mkdir -p "$root/logs/agents"
log="$root/logs/agents/$(date +%Y%m%d-%H%M%S)-${role}${task:+-$task}-${target}-${engine}.log"
echo "[run-agent] role=$role target=#$target engine=$engine workdir=$workdir log=$log"

cd "$workdir"
case "$engine" in
  claude)
    claude -p "$prompt" --permission-mode acceptEdits --output-format text 2>&1 | tee "$log" ;;
  codex)
    codex exec --sandbox workspace-write \
      -c sandbox_workspace_write.network_access=true "$prompt" 2>&1 | tee "$log" ;;
  *) echo "unknown engine: $engine" >&2; exit 2 ;;
esac
