#!/usr/bin/env bash
# Idempotent WSL2 (Ubuntu 24.04) setup for the agent loop. Safe to re-run.
# Usage (inside WSL):  bash scripts/setup-wsl.sh [repo_dir]
#   KAGGLE_JSON_SRC=/mnt/c/Users/<you>/.kaggle/kaggle.json  copies Kaggle credentials if missing.
# Logins stay manual (browser): gh auth login / codex login / claude
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
SUDO=""; [[ $EUID -ne 0 ]] && SUDO=sudo
repo="${1:-$HOME/work/CASMI-2026}"
export PATH="$HOME/.local/bin:$PATH"
step() { printf '\n== %s\n' "$*"; }

step "apt packages"
# APT_MIRROR=https://ftp.udx.icscoe.jp/Linux/ubuntu/  when archive.ubuntu.com is unreachable
src=/etc/apt/sources.list.d/ubuntu.sources
if [[ -n "${APT_MIRROR:-}" && -f "$src" ]] && ! grep -q "$APT_MIRROR" "$src"; then
  [[ -f "$src.orig" ]] || $SUDO cp "$src" "$src.orig"
  $SUDO sed -i -E "s#^URIs: http://(archive|security)\.ubuntu\.com/ubuntu/?\$#URIs: ${APT_MIRROR}#" "$src"
fi
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git tmux task-spooler curl ca-certificates jq unzip build-essential gh >/dev/null

step "Node.js 22 (for Codex CLI; the Windows node under /mnt/c is not used)"
if ! /usr/bin/node -e 'process.exit(+process.versions.node.split(".")[0] < 22)' 2>/dev/null; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO bash - >/dev/null
  $SUDO apt-get install -y -qq nodejs >/dev/null
fi

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null

step "Codex CLI"
/usr/bin/npm ls -g @openai/codex >/dev/null 2>&1 || $SUDO /usr/bin/npm install -g --silent @openai/codex

step "Claude Code (native Linux build)"
[[ -x "$HOME/.local/bin/claude" ]] || curl -fsSL https://claude.ai/install.sh | bash >/dev/null

step "Kaggle CLI"
kaggle --version >/dev/null 2>&1 || uv tool install -q --force kaggle --with six  # six: undeclared dep

step "Kaggle credentials"
if [[ ! -f "$HOME/.kaggle/kaggle.json" && -n "${KAGGLE_JSON_SRC:-}" && -f "$KAGGLE_JSON_SRC" ]]; then
  install -D -m 600 "$KAGGLE_JSON_SRC" "$HOME/.kaggle/kaggle.json"
fi

step "shell PATH"
grep -q 'HOME/.local/bin' "$HOME/.bashrc" || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"

if [[ -d "$repo" ]]; then
  step "repo deps ($repo)"
  (cd "$repo" && uv sync -q && uv run -q pytest -q | tail -1)
fi

step "versions"
for c in git gh tmux tsp node uv codex claude kaggle nvidia-smi; do
  printf '%-11s %s\n' "$c" "$(command -v "$c" || echo MISSING)"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

step "manual steps left"
gh auth status >/dev/null 2>&1 || echo "- gh auth login"
[[ -f "$HOME/.codex/auth.json" ]] || echo "- codex login"
[[ -f "$HOME/.claude/.credentials.json" || -f "$HOME/.claude.json" ]] || echo "- claude  (sign in once)"
[[ -f "$HOME/.kaggle/kaggle.json" ]] || echo "- place kaggle.json in ~/.kaggle (chmod 600)"
