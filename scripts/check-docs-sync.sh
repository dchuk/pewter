#!/usr/bin/env bash
# Antigravity PostToolUse hook: after `git commit`, checks whether code/shader/GUI
# changes landed without updating README.md, and validates README hygiene.
set -euo pipefail

PAYLOAD="$(cat 2>/dev/null || true)"

if ! printf '%s' "$PAYLOAD" | grep -qE 'git[[:space:]]+commit'; then
  printf '{}\n'
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CHANGED_FILES="$(git diff-tree --no-commit-id --name-only -r HEAD 2>/dev/null || true)"
if [ -z "$CHANGED_FILES" ]; then
  printf '{}\n'
  exit 0
fi

HYGIENE_ERR=""
if ! HYGIENE_OUT="$("${REPO_ROOT}/scripts/check-readme-hygiene.sh" 2>&1)"; then
  HYGIENE_ERR="$HYGIENE_OUT"
fi

TOUCHED_CODE=0
if printf '%s\n' "$CHANGED_FILES" | grep -qE '^(src/|shaders/|gui/src/|Cargo\.toml)'; then
  TOUCHED_CODE=1
fi

TOUCHED_README=0
if printf '%s\n' "$CHANGED_FILES" | grep -qE '^README\.md$'; then
  TOUCHED_README=1
fi

if [ -n "$HYGIENE_ERR" ]; then
  python3 - "$HYGIENE_ERR" <<'PY'
import json, sys
msg = (
    "[pewter-docs-sync] README hygiene check failed after commit:\n"
    + sys.argv[1].strip()
    + "\nFix README.md (keeping the two-layer plain-English + '*Under the hood:*' format) before pushing."
)
print(json.dumps({"systemMessage": msg}))
PY
  exit 0
fi

if [ "$TOUCHED_CODE" -eq 1 ] && [ "$TOUCHED_README" -eq 0 ]; then
  HEAD_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo HEAD)"
  python3 - "$HEAD_SHA" <<'PY'
import json, sys
sha = sys.argv[1]
msg = (
    f"[pewter-docs-sync] Commit {sha} changed code/shaders/GUI without updating README.md. "
    "Check whether README.md (and src/presets.rs) needs an update for new features, flags, models, "
    "or benchmarks — using the two-layer plain-English + '*Under the hood:*' format — and run "
    "./scripts/check-readme-hygiene.sh."
)
print(json.dumps({"systemMessage": msg}))
PY
  exit 0
fi

printf '{}\n'
