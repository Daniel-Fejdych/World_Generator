#!/usr/bin/env sh
# Start the 3-D world viewer WITHOUT OpenGL (the tkinter software renderer).
# Usage: ./world_viewer_no_OGL.sh [WORLD.json] [options]
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
exec "$PY" scripts/world_viewer.py --no-gl "$@"
