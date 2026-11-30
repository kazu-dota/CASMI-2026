#!/usr/bin/env bash
# Push a Kaggle notebook directory after checking it is private and offline.
# Usage: scripts/kaggle-push.sh competition/kaggle/<name>
#   status: kaggle kernels status <id>     output: kaggle kernels output <id> -p <dir>
# Submitting is a human gate (approved:submit); this script never submits.
set -euo pipefail

dir="${1:?notebook directory}"
meta="$dir/kernel-metadata.json"
[[ -f "$meta" ]] || { echo "missing $meta" >&2; exit 1; }

py=python3
python3 -c 'import sys' 2>/dev/null || py=python   # Windows: python3 may be the Store stub

"$py" - "$meta" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
errors = []
if m.get("is_private") is not True:
    errors.append("is_private must be true")
if m.get("enable_internet") is not False:
    errors.append("enable_internet must be false (offline inference)")
if not m.get("id", "").count("/") == 1:
    errors.append("id must be <user>/<slug>")
if errors:
    sys.exit("kernel-metadata.json: " + "; ".join(errors))
print(f"push {m['id']} (gpu={m.get('enable_gpu')}, datasets={len(m.get('dataset_sources', []))})")
PY

PYTHONUTF8=1 kaggle kernels push -p "$dir"   # Windows: avoid cp932 decoding of the notebook
