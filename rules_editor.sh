#!/usr/bin/env sh
# Start the rule-set editor. Usage: ./rules_editor.sh [RULES.json]
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
exec "$PY" scripts/rules_editor.py "$@"
