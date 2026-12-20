#!/usr/bin/env sh
# Start the 3-D world viewer. Usage: ./world_viewer.sh [WORLD.json] [options]
# Without a file the viewer opens its main menu. Uses the OpenGL viewer
# (pyglet + numpy, see requirements-viewer.txt) and falls back to the Tk
# viewer automatically when they are missing.
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
exec "$PY" scripts/world_viewer.py "$@"
