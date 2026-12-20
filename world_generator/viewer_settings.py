"""User settings shared by the OpenGL and the Tk viewer.

Stored as JSON in ``~/.world_viewer_settings.json``; unknown or malformed
entries fall back to the defaults, and a read-only home directory simply
means the settings do not persist.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS_FILE = Path.home() / ".world_viewer_settings.json"

ROTATE_SPEEDS = {"slow": 0.25, "normal": 0.5, "fast": 1.0}        # degrees per pixel
ARROW_STEPS = {"fine (2°)": 2.0, "normal (5°)": 5.0, "coarse (15°)": 15.0}
MOVE_STEPS = {"small": 0.02, "normal": 0.05, "large": 0.15}        # fraction of the world size
QUALITIES = ("high", "low")
ZOOM_STEP = 1.15

DEFAULT_SETTINGS = {
    "invert_rotate_x": False,
    "invert_rotate_y": False,
    "invert_pan_x": False,
    "invert_pan_y": False,
    "invert_zoom": False,
    "swap_buttons": False,        # pan with the left button, rotate with the right
    "zoom_to_cursor": True,
    "rotate_speed": "normal",
    "invert_arrows": False,
    "arrow_step": "normal (5°)",
    "move_step": "normal",
    "invert_forward": False,      # W moves backwards, S forwards
    "quality": "high",
    "shading": True,
    "recent_files": [],           # most recent first, kept by the viewer
    "screenshot_world_only": True,
}
CHOICES = {"rotate_speed": tuple(ROTATE_SPEEDS), "arrow_step": tuple(ARROW_STEPS),
           "move_step": tuple(MOVE_STEPS), "quality": QUALITIES}


def load_settings(path: Path | None = None) -> dict:
    """Saved settings merged over the defaults; unreadable files are ignored."""
    path = path or SETTINGS_FILE
    settings = dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key, default in DEFAULT_SETTINGS.items():
                if key in data and type(data[key]) is type(default):
                    settings[key] = data[key]
    except (OSError, ValueError):
        pass
    for key, options in CHOICES.items():
        if settings[key] not in options:
            settings[key] = DEFAULT_SETTINGS[key]
    settings["recent_files"] = [p for p in settings["recent_files"] if isinstance(p, str)][:10]
    return settings


def remember_file(settings: dict, path: str, limit: int = 8) -> None:
    """Put ``path`` at the front of the recent-files list (in place)."""
    recent = [p for p in settings.get("recent_files", []) if p != path]
    settings["recent_files"] = [path] + recent[:limit - 1]


def save_settings(settings: dict, path: Path | None = None) -> None:
    try:
        (path or SETTINGS_FILE).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except OSError:
        pass
