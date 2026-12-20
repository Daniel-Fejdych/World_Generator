#!/usr/bin/env python3
"""3-D viewer for saved worlds (OpenGL via pyglet, meshing with numpy).

    python scripts/world_viewer.py [WORLD.json] [--view composite|depth|cave|liquid|ore|structure]
                                   [--quality high|low] [--workers N]
    python scripts/world_viewer.py --structure STRUCTURE.json [--rules RULES]

Started without a file it shows a main menu: open a world file, open one of
the world files found in the current directory, or generate a fresh world
with any built-in rule set. Needs ``pyglet`` and ``numpy``
(``pip install -r requirements-viewer.txt``); if they are missing or no
OpenGL window can be created it falls back to the Tk viewer
(scripts/world_viewer_tk.py) automatically.

Controls
    left-drag            rotate (orbit around the target point)
    right-drag / middle  pan (move the target in the view plane)
    mouse wheel, + / -   zoom in / out (towards the mouse pointer)
    arrow keys (hold)    rotate
    W / S, A / D (hold)  move forward / back, left / right
    R / F (hold)         move up / down
    C                    camera mode: orbit (around the target) / fly
                         (fly: drag looks around, WASD move the camera
                         along its own axes, wheel moves forward / back)
    1 .. 6, Tab          switch the visible channel
    [ / ], PgDn / PgUp   lower / raise the horizontal cut
    L                    toggle face shading (flat colours when off)
    P                    toggle perspective / orthographic
    Q                    toggle high / low visual quality
    Home                 fit the whole world into the window
    O                    open another world file
    G                    generate a new world (menu)
    F1 / H               this help
    Esc                  menu (open / generate / settings / quit)

Directions, speeds and the quality mode can be changed in Settings (the
choices are remembered in ~/.world_viewer_settings.json, shared with the Tk
viewer).

How it works: the world is meshed in worker processes (numpy, one process
per face direction, see world_generator/glmesh.py) while the window stays
responsive, then uploaded to the GPU once. Drawing a frame is a single draw
call regardless of world size, so the frame rate is limited by the display
(v-sync) rather than by the world. The low-quality mode merges blocks of
cells before meshing; with a GPU it is rarely needed, but it keeps very
large worlds cheap on weak integrated graphics.

Edit mode (E) keeps a copy of the world's cells in the viewer process; each
click changes one cell (see world_generator/editing.py for the brush rules),
the workers replay the edit log before meshing, and Ctrl+S writes the world
file (the heightmap is recomputed from the edited cells).

Structure editing uses the same machinery on a small empty world whose
materials come from a rule set: every painted cell (including carved air)
belongs to the structure, and Ctrl+S writes a structure file
(world_generator/structures.py) that rule sets can place.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import math
import multiprocessing
import os
import runpy
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from world_generator import viewer_settings
from world_generator.rules import builtin_rules, parse_rules
from world_generator.viewer3d import VIEWS, Camera, Scene
from world_generator.viewer_settings import (
    ARROW_STEPS,
    CHOICES,
    DEFAULT_SETTINGS,
    MOVE_STEPS,
    QUALITIES,
    ROTATE_SPEEDS,
    ZOOM_STEP,
)

HELP_TEXT = __doc__.split("Controls\n", 1)[1].split("\nDirections", 1)[0]
BACKGROUND = (0.169, 0.184, 0.227, 1.0)
PANEL = (20, 24, 32, 215)
PANEL_LIGHT = (40, 46, 60, 230)
HIGHLIGHT = (70, 110, 170, 240)
TEXT = (235, 235, 240, 255)
DIM = (170, 175, 190, 255)
FONT = 12
LINE = 22
GENERATED_DIR = Path.cwd() / "generated_worlds"

VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 color;
out vec3 vcolor;
uniform mat4 mvp;
void main() {
    gl_Position = mvp * vec4(position, 1.0);
    vcolor = color;
}
"""
FRAGMENT_SHADER = """#version 330 core
in vec3 vcolor;
out vec4 frag;
void main() {
    frag = vec4(vcolor, 1.0);
}
"""


_FONT_CACHE: dict[bool, str | None] = {}


def ui_font(mono: bool = False) -> str | None:
    """A font that exists on this machine (``None`` = pyglet's default).

    Generic names such as ``monospace`` only resolve on Linux (fontconfig);
    on Windows pyglet asserts on unknown fonts, so probe real candidates.
    """
    if mono in _FONT_CACHE:
        return _FONT_CACHE[mono]
    import pyglet

    candidates = (("Consolas", "DejaVu Sans Mono", "Menlo", "Liberation Mono", "Courier New",
                   "Lucida Console", "monospace") if mono else ())
    found = None
    for name in candidates:
        try:
            available = pyglet.font.have_font(name)
        except Exception:  # noqa: BLE001 - a probing problem just means "not available"
            available = False
        if available:
            found = name
            break
    _FONT_CACHE[mono] = found
    return found


# --------------------------------------------------------------------------
# background workers
# --------------------------------------------------------------------------
class Workers:
    """A process pool for meshing / loading / generating, with a thread
    fallback when processes cannot be used. ``kind`` tells which is active."""

    def __init__(self, max_workers: int | None = None):
        cpu = os.cpu_count() or 1
        self.max_workers = max(1, min(max_workers or 6, cpu))
        self.kind = "processes"
        try:
            ctx = multiprocessing.get_context("spawn")
            self.pool: concurrent.futures.Executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers, mp_context=ctx)
        except Exception:  # noqa: BLE001 - any failure: stay usable with threads
            self.use_threads()

    def use_threads(self) -> None:
        self.kind = "threads"
        self.max_workers = 1
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def submit(self, fn, *args) -> concurrent.futures.Future:
        try:
            return self.pool.submit(fn, *args)
        except Exception:  # noqa: BLE001 - broken pool: fall back to threads
            self.use_threads()
            return self.pool.submit(fn, *args)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------
# GPU mesh
# --------------------------------------------------------------------------
class GpuMesh:
    """One VAO with position / colour VBOs and an index buffer."""

    def __init__(self, program):
        from pyglet import gl

        self.gl = gl
        self.count = 0
        self.vao = gl.GLuint()
        gl.glGenVertexArrays(1, ctypes.byref(self.vao))
        gl.glBindVertexArray(self.vao)
        self.buffers = (gl.GLuint * 3)()
        gl.glGenBuffers(3, self.buffers)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffers[0])
        loc = program.attributes["position"]["location"]
        gl.glEnableVertexAttribArray(loc)
        gl.glVertexAttribPointer(loc, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, 0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffers[1])
        loc = program.attributes["color"]["location"]
        gl.glEnableVertexAttribArray(loc)
        gl.glVertexAttribPointer(loc, 3, gl.GL_UNSIGNED_BYTE, gl.GL_TRUE, 0, 0)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.buffers[2])
        gl.glBindVertexArray(0)

    def upload(self, data) -> None:
        gl = self.gl
        gl.glBindVertexArray(self.vao)
        for buffer, target, array in ((self.buffers[0], gl.GL_ARRAY_BUFFER, data.positions),
                                      (self.buffers[1], gl.GL_ARRAY_BUFFER, data.colors),
                                      (self.buffers[2], gl.GL_ELEMENT_ARRAY_BUFFER, data.indices)):
            gl.glBindBuffer(target, buffer)
            contiguous = array if array.flags["C_CONTIGUOUS"] else array.copy()
            gl.glBufferData(target, contiguous.nbytes,
                            contiguous.ctypes.data_as(ctypes.c_void_p), gl.GL_STATIC_DRAW)
        gl.glBindVertexArray(0)
        self.count = len(data.indices)

    def draw(self, lines: bool = False) -> None:
        if self.count:
            gl = self.gl
            gl.glBindVertexArray(self.vao)
            gl.glDrawElements(gl.GL_LINES if lines else gl.GL_TRIANGLES, self.count, gl.GL_UNSIGNED_INT, 0)
            gl.glBindVertexArray(0)


def camera_matrix(cam: Camera, width: int, height: int, diagonal: float):
    """Projection * view for the orbit camera (see viewer3d.Camera)."""
    from pyglet.math import Mat4, Vec3

    _, u, f = cam.basis()
    target = Vec3(*cam.target)
    width, height = max(width, 1), max(height, 1)
    if cam.perspective:
        dist = cam.distance
        eye = target - Vec3(*f) * dist
        fovy = math.degrees(2 * math.atan((height / 2) / (cam.zoom * dist)))
        fovy = max(1.0, min(170.0, fovy))
        near = max(0.02, dist * 0.001)
        proj = Mat4.perspective_projection(width / height, near, dist * 4 + diagonal * 2, fovy)
    else:
        dist = 2 * diagonal + 1
        eye = target - Vec3(*f) * dist
        hw, hh = width / (2 * cam.zoom), height / (2 * cam.zoom)
        proj = Mat4.orthogonal_projection(-hw, hw, -hh, hh, 0.1, 2 * dist + diagonal)
    return proj @ Mat4.look_at(eye, target, Vec3(*u))


# --------------------------------------------------------------------------
# overlay widgets (menus, help, toolbar)
# --------------------------------------------------------------------------
class Entry:
    def __init__(self, text, action=None, enabled=True, kind="action", get=None, set_=None,
                 allowed="0123456789"):
        self.text = text            # str or callable returning str (for live values)
        self.action = action
        self.enabled = enabled
        self.kind = kind            # "action" | "back" | "title" | "edit"
        self.get = get              # edit: current value as a string
        self.set = set_             # edit: store a new string value
        self.allowed = allowed      # edit: characters that may be typed

    def label(self) -> str:
        return self.text() if callable(self.text) else self.text


class Overlay:
    """A centred list menu drawn over the 3-D view.

    Up/Down (or the mouse) select, Enter/Space/click activate, Escape goes
    back. ``items`` may be rebuilt at any time via ``refresh``.
    """

    def __init__(self, app, title: str, items: list[Entry], on_close=None, text: str | None = None,
                 tag: str = ""):
        self.app = app
        self.title = title
        self.tag = tag              # "help", "menu", "settings", "generate": lets the opening key close it
        self.items = items
        self.on_close = on_close
        self.text = text            # free text block (help / messages) instead of items
        self.selected = next((i for i, e in enumerate(items) if e.enabled and e.kind != "title"), 0)
        self.labels = []
        self.shapes = []
        self.layout()

    # -- drawing ---------------------------------------------------------
    def layout(self) -> None:
        import pyglet

        for obj in self.labels + self.shapes:
            obj.delete()
        self.labels, self.shapes = [], []
        batch, bg, fg = self.app.ui_batch, self.app.group_bg, self.app.group_fg
        W, H = self.app.window.get_size()
        if self.text is not None:
            width = min(W - 60, 760)
            body = pyglet.text.Label(self.text, font_size=FONT, color=TEXT, multiline=True,
                                     width=width - 30, anchor_x="left", anchor_y="top",
                                     batch=batch, group=fg, font_name=ui_font(mono=True))
            height = min(H - 60, body.content_height + 70)
            x0, y0 = (W - width) / 2, (H - height) / 2
            self.shapes.append(pyglet.shapes.Rectangle(x0, y0, width, height, color=PANEL,
                                                       batch=batch, group=bg))
            head = pyglet.text.Label(self.title, font_size=FONT + 2, weight="bold", color=TEXT,
                                     x=x0 + 15, y=y0 + height - 12, anchor_y="top", batch=batch, group=fg)
            body.x, body.y = x0 + 15, y0 + height - 42
            body.height = height - 60
            foot = pyglet.text.Label("Esc / click: close", font_size=FONT - 2, color=DIM,
                                     x=x0 + 15, y=y0 + 8, batch=batch, group=fg)
            self.labels += [head, body, foot]
            self.rect = (x0, y0, width, height)
            self.item_rects = []
            return
        width = min(W - 40, max(360, 20 + max((len(e.label()) for e in self.items), default=20) * 8))
        height = (len(self.items) + 2) * LINE + 20
        x0, y0 = (W - width) / 2, (H - height) / 2
        self.rect = (x0, y0, width, height)
        self.shapes.append(pyglet.shapes.Rectangle(x0, y0, width, height, color=PANEL, batch=batch, group=bg))
        self.labels.append(pyglet.text.Label(self.title, font_size=FONT + 2, weight="bold", color=TEXT,
                                             x=x0 + 15, y=y0 + height - 14, anchor_y="top",
                                             batch=batch, group=fg))
        self.item_rects = []
        self.highlight = pyglet.shapes.Rectangle(0, 0, 0, 0, color=HIGHLIGHT, batch=batch, group=bg)
        top = y0 + height - 14 - LINE * 1.5
        for i, entry in enumerate(self.items):
            y = top - i * LINE
            color = TEXT if entry.enabled else DIM
            if entry.kind == "title":
                color = DIM
            self.labels.append(pyglet.text.Label(entry.label(), font_size=FONT, color=color,
                                                 x=x0 + 25, y=y, anchor_y="center", batch=batch, group=fg))
            self.item_rects.append((x0 + 10, y - LINE / 2, width - 20, LINE))
        self.update_highlight()

    def update_highlight(self) -> None:
        if self.text is not None or not self.item_rects:
            return
        x, y, w, h = self.item_rects[self.selected]
        self.highlight.x, self.highlight.y, self.highlight.width, self.highlight.height = x, y, w, h
        self.highlight.visible = self.items[self.selected].kind != "title"

    def refresh(self) -> None:
        for label, entry in zip(self.labels[1:], self.items):
            if label.text != entry.label():
                label.text = entry.label()

    def set_visible(self, flag: bool) -> None:
        """Only the topmost overlay is shown; the ones below are hidden."""
        for obj in self.labels + self.shapes:
            obj.visible = flag
        if self.text is None and hasattr(self, "highlight"):
            self.highlight.visible = flag and self.items[self.selected].kind != "title"

    def delete(self) -> None:
        for obj in self.labels + self.shapes:
            obj.delete()
        if self.text is None and hasattr(self, "highlight"):
            self.highlight.delete()
        self.labels, self.shapes = [], []

    # -- input -------------------------------------------------------------
    def move(self, step: int) -> None:
        if self.text is not None or not self.items:
            return
        n = len(self.items)
        i = self.selected
        for _ in range(n):
            i = (i + step) % n
            if self.items[i].enabled and self.items[i].kind != "title":
                self.selected = i
                break
        self.update_highlight()

    def activate(self) -> None:
        if self.text is not None:
            self.close()
            return
        entry = self.items[self.selected]
        if not entry.enabled or entry.kind == "title":
            return
        if entry.kind == "back":
            self.close()
        elif entry.action is not None:
            entry.action()
            self.refresh()

    # -- text editing of "edit" entries -------------------------------------
    def handles_text(self) -> bool:
        return (self.text is None and bool(self.items)
                and self.items[self.selected].kind == "edit")

    def on_text(self, text: str) -> None:
        entry = self.items[self.selected]
        typed = "".join(c for c in text if c in entry.allowed)
        if typed:
            entry.set((entry.get() + typed)[:12])
            self.refresh()

    def backspace(self) -> None:
        entry = self.items[self.selected]
        entry.set(entry.get()[:-1])
        self.refresh()

    def close(self) -> None:
        self.app.close_overlay(self)

    def hover(self, x: float, y: float) -> bool:
        for i, (rx, ry, rw, rh) in enumerate(self.item_rects):
            if rx <= x <= rx + rw and ry <= y <= ry + rh and self.items[i].enabled \
                    and self.items[i].kind != "title":
                self.selected = i
                self.update_highlight()
                return True
        return False

    def click(self, x: float, y: float) -> None:
        if self.text is not None:
            self.close()
        elif self.hover(x, y):
            self.activate()


class Slider:
    """A horizontal slider (click or drag to set an integer 0..maximum)."""

    def __init__(self, app, label_fn, get_fn, set_fn, maximum: int):
        self.app = app
        self.label_fn, self.get_fn, self.set_fn = label_fn, get_fn, set_fn
        self.maximum = max(1, maximum)
        self.dragging = False
        self.objects: list = []
        self.bar = self.handle = self.label = None
        self.x = self.y = self.width = 0

    def layout(self, x: float, y: float, width: float) -> None:
        import pyglet

        self.delete()
        self.x, self.y, self.width = x, y, width
        batch, bg, fg = self.app.ui_batch, self.app.group_bg, self.app.group_fg
        self.label = pyglet.text.Label(self.label_fn(), font_size=FONT - 1, color=TEXT, x=x, y=y + 14,
                                       anchor_y="bottom", batch=batch, group=fg)
        self.bar = pyglet.shapes.Rectangle(x, y + 2, width, 6, color=(110, 118, 140, 255), batch=batch, group=bg)
        self.handle = pyglet.shapes.Rectangle(x, y - 4, 10, 18, color=HIGHLIGHT, batch=batch, group=fg)
        self.objects = [self.label, self.bar, self.handle]
        self.refresh()

    def refresh(self) -> None:
        if self.handle is None:
            return
        frac = self.get_fn() / self.maximum
        self.handle.x = self.x + frac * (self.width - 10)
        text = self.label_fn()
        if self.label.text != text:
            self.label.text = text

    def hit(self, px: float, py: float) -> bool:
        return self.x - 10 <= px <= self.x + self.width + 10 and self.y - 8 <= py <= self.y + 16

    def set_from_x(self, px: float) -> None:
        frac = (px - self.x - 5) / max(1.0, self.width - 10)
        self.set_fn(round(max(0.0, min(1.0, frac)) * self.maximum))
        self.refresh()

    def delete(self) -> None:
        for obj in self.objects:
            obj.delete()
        self.objects = []
        self.bar = self.handle = self.label = None


class Toolbar:
    """Clickable text buttons along the top edge, wrapping to more rows when
    the window is narrow."""

    ROW = LINE + 8

    def __init__(self, app):
        self.app = app
        self.buttons: list[tuple] = []     # (text_fn, action, label, rect) ; text_fn None = separator
        self.rows = 1
        self.bar = None

    @property
    def height(self) -> int:
        return self.rows * self.ROW

    def build(self, spec: list[tuple]) -> None:
        import pyglet

        self.clear()
        batch, bg, fg = self.app.ui_batch, self.app.group_bg, self.app.group_fg
        W, H = self.app.window.get_size()
        self.bar = pyglet.shapes.Rectangle(0, H - self.ROW, W, self.ROW, color=PANEL, batch=batch, group=bg)
        for text_fn, action in spec:
            if text_fn is None:
                self.buttons.append((None, None, None, None))
                continue
            label = pyglet.text.Label(text_fn(), font_size=FONT, color=TEXT, anchor_y="center",
                                      batch=batch, group=fg)
            rect = pyglet.shapes.Rectangle(0, 0, 10, self.ROW - 8, color=PANEL_LIGHT, batch=batch, group=bg)
            self.buttons.append((text_fn, action, label, rect))
        self.layout()

    def layout(self) -> int:
        """Place the buttons; returns the number of rows used."""
        W, H = self.app.window.get_size()
        x, row = 8, 0
        for text_fn, _action, label, rect in self.buttons:
            if text_fn is None:
                x += 14
                continue
            width = label.content_width + 12
            if x + width > W - 8 and x > 8:
                x, row = 8, row + 1
            y_top = H - row * self.ROW
            label.x, label.y = x + 6, y_top - self.ROW / 2
            rect.x, rect.y, rect.width = x, y_top - self.ROW + 4, width
            x += width + 6
        rows = row + 1
        if self.bar is not None:
            self.bar.y, self.bar.height, self.bar.width = H - rows * self.ROW, rows * self.ROW, W
        changed = rows != self.rows
        self.rows = rows
        if changed:
            self.app.on_toolbar_height_changed()
        return rows

    def refresh(self) -> None:
        changed = False
        for text_fn, _action, label, _rect in self.buttons:
            if text_fn is None:
                continue
            text = text_fn()
            if label.text != text:
                label.text = text
                changed = True
        if changed:
            self.layout()

    def clear(self) -> None:
        for text_fn, _a, label, rect in self.buttons:
            if text_fn is not None:
                label.delete()
                rect.delete()
        self.buttons = []
        if self.bar is not None:
            self.bar.delete()
            self.bar = None

    def click(self, x: float, y: float) -> bool:
        for text_fn, action, _label, rect in self.buttons:
            if text_fn is not None and rect.x <= x <= rect.x + rect.width and rect.y <= y <= rect.y + rect.height:
                action()
                return True
        return False


# --------------------------------------------------------------------------
# the application
# --------------------------------------------------------------------------
class Viewer:
    def __init__(self, path: str | None, view: str, quality: str | None, workers: int | None,
                 generate: str | None = None, seed: int | None = None, structure: str | None = None,
                 rules: str | None = None):
        import pyglet
        from pyglet import gl
        from pyglet.graphics.shader import Shader, ShaderProgram

        self.pyglet = pyglet
        self.gl = gl
        self.settings = viewer_settings.load_settings()
        if quality in QUALITIES:
            self.settings["quality"] = quality
        screen = pyglet.display.get_display().get_default_screen()
        width = min(1200, screen.width - 80)
        height = min(800, screen.height - 120)
        self.window = pyglet.window.Window(width, height, resizable=True,
                                           caption="World Generator - 3-D viewer")
        self.window.set_minimum_size(640, 420)
        gl.glClearColor(*BACKGROUND)
        self.program = ShaderProgram(Shader(VERTEX_SHADER, "vertex"), Shader(FRAGMENT_SHADER, "fragment"))
        self.mesh = GpuMesh(self.program)
        self.ui_batch = pyglet.graphics.Batch()
        self.group_bg = pyglet.graphics.Group(order=0)
        self.group_fg = pyglet.graphics.Group(order=1)
        self.keys = pyglet.window.key.KeyStateHandler()
        # Our on_key_press returns EVENT_HANDLED (to stop pyglet's default
        # "Esc closes the window"), which would hide key events from handlers
        # below us on the stack - so the key-state handler must be pushed
        # *after* us, i.e. on top, or held keys (WASD, arrows) never register.
        self.window.push_handlers(self)
        self.window.push_handlers(self.keys)

        self.workers = Workers(workers)
        self.cam = Camera()
        self.info: object | None = None           # glmesh.SceneInfo
        self.scene_meta: Scene | None = None      # rules/materials only (no channels)
        self.view = view
        self.y_clip: int | None = None
        self.overlays: list[Overlay] = []
        self.mesh_futures: list = []
        self.mesh_request = 0
        self.mesh_started = 0.0
        self.build_time = 0.0
        self.face_count = 0
        self.vertex_count = 0
        self.load_future = None
        self.generate_future = None
        self.rebuild_at: float | None = None
        self.frame_times: list[float] = []
        self.last_status = 0.0
        self.status_note = ""
        self.cut_slider: Slider | None = None
        self.editor = None                        # editing.WorldEditor when edit mode was entered
        self.edit_mode = False
        self.brush: tuple[str, int] = ("air", 0)
        self.brush_label = "air (remove)"
        self.pick_grid = None                     # flat numpy grid of drawn cells for picking
        self.channels_future = None
        self.last_hit = None
        self.highlight = GpuMesh(self.program)
        self._press: tuple[int, int, int, int] | None = None   # (button, x, y, modifiers)
        self._closing = False
        self.brush_size = 1
        self.hover_info = ""
        self.stats_future = None
        self._orbit_projection = False
        self.structure: dict | None = None        # structure-editing session (see new_structure_world)
        self.gen_structure = {"name": "structure", "x": "9", "y": "7", "z": "9", "rules": "overworld", "path": ""}
        self.gen = {"kind": "rules", "rules": "overworld", "x": "", "y": "", "z": "", "seed": "",
                    "randomise": "0", "offset": "1"}
        self._gen_defaults("overworld")
        self._build_static_ui()
        self.toolbar = Toolbar(self)
        self._build_toolbar()
        pyglet.clock.schedule_interval(self.update, 1 / 120)
        if structure:
            if Path(structure).is_file():
                self.open_structure(structure, rules)
            else:
                if rules:
                    self.gen_structure["rules"] = rules
                self.open_new_structure_form(structure)
        elif generate:
            from world_generator.glmesh import GenerateRequest

            self.generate(GenerateRequest("rules", generate, seed=seed))
        elif path:
            self.load(path)
        else:
            self.open_main_menu()

    # ------------------------------------------------------------- static UI
    def _build_static_ui(self) -> None:
        pyglet = self.pyglet
        W, H = self.window.get_size()
        self.status_bg = pyglet.shapes.Rectangle(0, 0, W, LINE + 4, color=PANEL, batch=self.ui_batch, group=self.group_bg)
        self.status_label = pyglet.text.Label("", font_size=FONT - 1, color=TEXT, x=8, y=(LINE + 4) / 2,
                                              anchor_y="center", batch=self.ui_batch, group=self.group_fg)
        self.info_label = pyglet.text.Label("", font_size=FONT - 1, color=TEXT, x=8, y=H - LINE - 16,
                                            anchor_y="top", multiline=True, width=300,
                                            batch=self.ui_batch, group=self.group_fg)
        self.legend_items: list = []

    def _build_toolbar(self) -> None:
        spec: list[tuple] = []
        views = self.info.views if self.info else VIEWS
        for n, name in enumerate(views, 1):
            spec.append((lambda name=name, n=n: f"[{name}]" if self.view == name else f"{name} ({n})",
                         lambda name=name: self.set_view(name)))
        spec.append((None, None))
        spec.append((lambda: f"shading: {'on' if self.settings['shading'] else 'off'}", self.toggle_shading))
        spec.append((lambda: "perspective" if self.cam.perspective else "orthographic", self.toggle_perspective))
        spec.append((lambda: f"quality: {self.settings['quality']}", self.toggle_quality))
        spec.append((lambda: f"camera: {self.cam.mode}", self.toggle_camera_mode))
        spec.append((None, None))
        spec.append((lambda: f"cut: {self.cut_text()}", lambda: None))
        spec.append((lambda: "-", lambda: self.change_clip(-1)))
        spec.append((lambda: "+", lambda: self.change_clip(1)))
        spec.append((None, None))
        spec.append((lambda: "fit", self.fit))
        spec.append((None, None))
        spec.append((lambda: f"edit: {'on' if self.edit_mode else 'off'}", self.toggle_edit_mode))
        spec.append((lambda: f"brush: {self.brush_label} x{self.brush_size}" if self.edit_mode else "brush",
                     self.open_brush_menu))
        spec.append((lambda: "menu", self.open_main_menu))
        spec.append((lambda: "help", self.show_help))
        self.toolbar.build(spec)

    def _build_legend(self) -> None:
        for obj in self.legend_items:
            obj.delete()
        self.legend_items = []
        if self.scene_meta is None:
            return
        pyglet = self.pyglet
        mats, _ = self.scene_meta.materials(self.view)
        W, H = self.window.get_size()
        x = W - 190
        y = H - self.toolbar.height - 16
        if self.cut_slider is not None:
            self.cut_slider.layout(x, y - 26, 170)
            y -= 52
        self.legend_items.append(pyglet.text.Label("Legend", font_size=FONT, weight="bold", color=TEXT,
                                                   x=x, y=y, anchor_y="top", batch=self.ui_batch, group=self.group_fg))
        y -= LINE
        for m in mats:
            rgb = tuple(int(m.color[i:i + 2], 16) for i in (1, 3, 5))
            self.legend_items.append(pyglet.shapes.Rectangle(x, y - 16, 16, 16, color=rgb,
                                                             batch=self.ui_batch, group=self.group_fg))
            self.legend_items.append(pyglet.text.Label(m.name, font_size=FONT - 1, color=TEXT, x=x + 24, y=y - 8,
                                                       anchor_y="center", batch=self.ui_batch, group=self.group_fg))
            y -= LINE - 2

    def on_toolbar_height_changed(self) -> None:
        H = self.window.get_size()[1]
        self.info_label.y = H - self.toolbar.height - 16
        self._build_legend()

    def cut_text(self) -> str:
        if self.info is None:
            return "-"
        return "none" if self.y_clip is None else f"y<={self.y_clip}"

    # ------------------------------------------------------------- overlays
    def open_overlay(self, overlay: Overlay) -> None:
        if self.overlays:
            self.overlays[-1].set_visible(False)
        self.overlays.append(overlay)

    def close_overlay(self, overlay: Overlay) -> None:
        if overlay in self.overlays:
            self.overlays.remove(overlay)
            overlay.delete()
            if self.overlays:
                self.overlays[-1].set_visible(True)
            if overlay.on_close:
                overlay.on_close()

    @property
    def overlay(self) -> Overlay | None:
        return self.overlays[-1] if self.overlays else None

    def show_message(self, title: str, text: str) -> None:
        self.open_overlay(Overlay(self, title, [], text=text))

    def show_help(self) -> None:
        if self.overlay is not None and self.overlay.tag == "help":
            self.overlay.close()            # F1 / H again: hide the help
            return
        self.open_overlay(Overlay(self, "Controls", [], text=HELP_TEXT.strip("\n"), tag="help"))

    def open_main_menu(self) -> None:
        items = []
        if self.info is not None:
            items.append(Entry("Resume", kind="back"))
        items.append(Entry("Open world file...", self.open_dialog))
        recent = [p for p in self.settings.get("recent_files", []) if Path(p).is_file()]
        if recent:
            items.append(Entry("Recent:", kind="title"))
            for p in recent[:5]:
                items.append(Entry(f"    {Path(p).name}", lambda p=p: (self.close_all_overlays(), self.load(p))))
        found = [p for p in self.find_world_files() if str(p) not in recent[:5]]
        if found:
            items.append(Entry("World files in the current directory:", kind="title"))
            for p in found:
                items.append(Entry(f"    {p.name}", lambda p=p: (self.close_all_overlays(), self.load(str(p)))))
        items.append(Entry("Generate a new world...  (G)", self.open_generate_menu))
        if self.info is not None and self.info.rules_raw is not None:
            items.append(Entry("Generate again with a new seed (same rules and size)", self.regenerate))
        if self.info is not None:
            items.append(Entry("World statistics  (I)", self.show_stats))
        items.append(Entry("Delete a world file...", self.open_delete_menu))
        items.append(Entry("Structures...  (create, open, save)", self.open_structure_menu))
        items.append(Entry("Settings...", self.open_settings))
        items.append(Entry("Help", self.show_help))
        items.append(Entry("Quit", self.quit))
        self.open_overlay(Overlay(self, "World viewer", items, tag="menu"))

    # ---------------------------------------------------------- generation
    def _gen_defaults(self, spec: str) -> bool:
        """Fill the size fields from a rule set; False if it cannot be loaded."""
        from world_generator.glmesh import rules_summary

        g = self.gen
        if spec == "legacy":
            g.update(kind="legacy", x="11", y="11", z="11")
            self._gen_info = "The original growth model (single value per cell, 'height' view)."
            return True
        try:
            name, description, (x, y, z), base = rules_summary(spec)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._gen_info = f"cannot load rules: {exc}"
            return False
        g.update(kind="rules", rules=spec, x=str(x), y=str(y), z=str(z))
        self._gen_info = f"{name}: {description}  (height must be > {base})"
        return True

    def open_generate_menu(self) -> None:
        """Form with everything the console can generate: rule set (built-in
        or a custom file), size, seed, or the legacy growth model."""
        g = self.gen
        specs = list(builtin_rules()) + ["custom file...", "legacy"]

        def rules_label() -> str:
            if g["kind"] == "legacy":
                return "Rule set: legacy growth model  (Enter: next)"
            name = g["rules"] if g["rules"] in builtin_rules() else Path(g["rules"]).name
            return f"Rule set: {name}  (Enter: next)"

        def next_rules() -> None:
            current = "legacy" if g["kind"] == "legacy" else (g["rules"] if g["rules"] in builtin_rules()
                                                               else "custom file...")
            spec = specs[(specs.index(current) + 1) % len(specs)]
            if spec == "custom file...":
                path = self.ask_file("Open rule file")
                if not path:                                  # cancelled: skip to the next option
                    spec = specs[(specs.index(spec) + 1) % len(specs)]
                elif self._gen_defaults(path):
                    self.open_generate_menu_refresh()
                    return
                else:
                    self.show_message("Rule file", self._gen_info)
                    spec = "overworld"
            self._gen_defaults(spec)
            self.open_generate_menu_refresh()


        def edit(key, label, allowed="0123456789"):
            return Entry(lambda: f"{label}: [{g[key] or ('random' if key == 'seed' else '')}]",
                         kind="edit", get=lambda: g[key], set_=lambda v: g.__setitem__(key, v), allowed=allowed)

        items = [
            Entry(rules_label, next_rules),
            Entry(lambda: self._gen_info[:90], kind="title"),
            edit("x", "Width  x  (type digits)"),
            edit("y", "Height y"),
            edit("z", "Depth  z"),
            edit("seed", "Seed (empty = random)"),
        ]
        if g["kind"] == "legacy":
            items.append(edit("randomise", "Randomise passes"))
            items.append(edit("offset", "Randomise offset"))
        items.append(Entry("Generate  (saved to generated_worlds/, then opened)", self.generate_from_form))
        items.append(Entry("Back", kind="back"))
        self.open_overlay(Overlay(self, "Generate a world", items, tag="generate"))

    def open_generate_menu_refresh(self) -> None:
        """Rebuild the form (the legacy model has extra fields) keeping the selection."""
        ov = self.overlay
        if ov is not None and ov.tag == "generate":
            selected = ov.selected
            self.close_overlay(ov)
            self.open_generate_menu()
            self.overlay.selected = min(selected, len(self.overlay.items) - 1)
            self.overlay.update_highlight()

    def generate_from_form(self) -> None:
        from world_generator.glmesh import GenerateRequest

        g = self.gen

        def num(key, default=None):
            return int(g[key]) if g[key].strip() else default

        try:
            request = GenerateRequest(kind=g["kind"], rules=g["rules"], x=num("x"), y=num("y"), z=num("z"),
                                      seed=num("seed"), randomise=num("randomise", 0) or 0,
                                      offset=num("offset", 1) or 0)
            request.validate()
        except ValueError as exc:
            self.show_message("Generate", f"Invalid input: {exc}")
            return
        self.generate(request)

    def generate(self, request) -> None:
        from world_generator import glmesh

        if isinstance(request, str):                      # rule set name (menu shortcut)
            request = glmesh.GenerateRequest("rules", request)
        if not self.confirm_discard(lambda: self.generate(request)):
            return
        self._last_generate = request
        self.close_all_overlays()
        what = "legacy" if request.kind == "legacy" else Path(request.rules).stem
        self.status_note = f"Generating a {what} world ..."
        self.generate_future = self.workers.submit(glmesh.worker_generate, request, None,
                                                   (None, None, None), str(GENERATED_DIR))

    def ask_file(self, title: str, patterns=(("JSON files", "*.json"), ("All files", "*"))) -> str | None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            self.show_message("Open", "tkinter is not available: pass the file on the command line,\n"
                                      "or put it in the current directory so it appears in the menu.")
            return None
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except tk.TclError:
            pass
        path = filedialog.askopenfilename(title=title, parent=root, filetypes=list(patterns))
        root.destroy()
        return path or None

    def open_settings(self) -> None:
        s = self.settings

        def toggle(key):
            def run():
                s[key] = not s[key]
                viewer_settings.save_settings(s)
                if key == "shading":
                    self.request_rebuild()
            return run

        def cycle(key):
            def run():
                options = CHOICES[key]
                s[key] = options[(options.index(s[key]) + 1) % len(options)]
                viewer_settings.save_settings(s)
                if key == "quality":
                    self.request_rebuild()
            return run

        def onoff(key):
            return lambda: f"{LABELS[key]}: {'on' if s[key] else 'off'}"

        def choice(key):
            return lambda: f"{LABELS[key]}: {s[key]}  (Enter: next)"

        LABELS = {
            "invert_rotate_x": "Invert horizontal rotation", "invert_rotate_y": "Invert vertical rotation",
            "invert_pan_x": "Invert horizontal panning", "invert_pan_y": "Invert vertical panning",
            "invert_zoom": "Invert mouse-wheel zoom", "swap_buttons": "Swap buttons (left = pan, right = rotate)",
            "zoom_to_cursor": "Zoom towards the mouse pointer", "rotate_speed": "Mouse rotation speed",
            "invert_arrows": "Invert arrow keys", "invert_forward": "Invert W/S (forward/back)",
            "screenshot_world_only": "Screenshots show the world only (Shift+F12: with interface)",
            "arrow_step": "Arrow-key rotation speed", "move_step": "Movement speed (WASD / RF)",
            "quality": "Visual quality", "shading": "Face shading",
        }
        items = [Entry("Mouse", kind="title")]
        for key in ("invert_rotate_x", "invert_rotate_y", "invert_pan_x", "invert_pan_y",
                    "invert_zoom", "swap_buttons", "zoom_to_cursor"):
            items.append(Entry(onoff(key), toggle(key)))
        items.append(Entry(choice("rotate_speed"), cycle("rotate_speed")))
        items.append(Entry("Keyboard", kind="title"))
        for key in ("invert_arrows", "invert_forward"):
            items.append(Entry(onoff(key), toggle(key)))
        for key in ("arrow_step", "move_step"):
            items.append(Entry(choice(key), cycle(key)))
        items.append(Entry("Display", kind="title"))
        items.append(Entry(choice("quality"), cycle("quality")))
        items.append(Entry(onoff("shading"), toggle("shading")))
        items.append(Entry(onoff("screenshot_world_only"), toggle("screenshot_world_only")))
        items.append(Entry("Reset all settings to defaults", self.reset_settings))
        items.append(Entry("Back", kind="back"))
        self.open_overlay(Overlay(self, "Settings", items, tag="settings"))

    def reset_settings(self) -> None:
        self.settings.update(DEFAULT_SETTINGS)
        viewer_settings.save_settings(self.settings)
        self.request_rebuild()

    def close_all_overlays(self) -> None:
        while self.overlays:
            self.close_overlay(self.overlays[-1])

    def confirm_discard(self, then) -> bool:
        """If there are unsaved edits, ask before running ``then``; returns
        True when ``then`` may run immediately."""
        if not self.editor or not self.editor.dirty:
            return True

        def discard():
            self.editor.dirty = False
            self.close_all_overlays()
            then()

        def save_first():
            if self.structure is not None:
                self.save_structure()
            else:
                self.save_world()
            self.close_all_overlays()
            then()
        self.open_overlay(Overlay(self, "Unsaved edits", [
            Entry("Save (Ctrl+S) and continue", save_first),
            Entry("Discard the edits and continue", discard),
            Entry("Cancel", kind="back"),
        ], tag="confirm"))
        return False

    def quit(self) -> None:
        if self.confirm_discard(self.window.close):
            self.window.close()

    # --------------------------------------------------------------- files
    @staticmethod
    def find_world_files(limit: int = 8) -> list[Path]:
        out = []
        for folder in (Path.cwd(), GENERATED_DIR):
            if not folder.is_dir():
                continue
            for p in sorted(folder.glob("*.json")):
                try:
                    with open(p, "rb") as fh:
                        head = fh.read(120)
                except OSError:
                    continue
                if b"world-generator-world" in head or (b'"dimensions"' in head and b'"world"' in head):
                    out.append(p)
                if len(out) >= limit:
                    return out
        return out

    def open_dialog(self) -> None:
        path = self.ask_file("Open world")
        if path:
            self.close_all_overlays()
            self.load(path)

    def load(self, path: str, keep_structure: bool = False) -> None:
        from world_generator import glmesh

        if not self.confirm_discard(lambda: self.load(path, keep_structure)):
            return
        if not keep_structure:
            self.structure = None
        self._last_load_path = str(path)
        self.status_note = f"Loading {Path(path).name} ..."
        self.load_future = self.workers.submit(glmesh.worker_load, str(path))

    def _retry_with_threads(self, exc: Exception) -> bool:
        """Worker processes can fail for environment reasons (no spawnable main
        module, sandboxing, a crashed worker). Switch to in-process threads
        once and let the caller retry; genuine errors (bad file, ...) are
        not retried."""
        if self.workers.kind != "processes" or isinstance(exc, (ValueError, OSError)):
            return False
        self.workers.use_threads()
        self.status_note = "worker processes unavailable - using threads"
        return True

    def _loaded(self, info) -> None:
        self.info = info
        if self.structure is None:                # structure sessions use a temporary world file
            viewer_settings.remember_file(self.settings, str(Path(info.path).resolve()))
            viewer_settings.save_settings(self.settings)
        self.editor, self.edit_mode, self.pick_grid, self.last_hit = None, False, None, None
        self.highlight.count = 0
        dims = info.dimensions
        rules = parse_rules(info.rules_raw) if info.rules_raw is not None else None
        self.scene_meta = Scene(dims, {}, rules, info.title)
        if self.view not in info.views:
            self.view = info.views[0]
        self.y_clip = None
        self.window.set_caption(f"World Generator - 3-D viewer - {info.title}")
        if self.cut_slider is not None:
            self.cut_slider.delete()
        Y = dims[1]
        self.cut_slider = Slider(self, lambda: f"cut: {self.cut_text()}",
                                 lambda: Y - 1 if self.y_clip is None else self.y_clip,
                                 self.set_clip, Y - 1)
        self.fit()
        self._build_toolbar()
        self._build_legend()
        self.status_note = ""
        self.request_rebuild(now=True)
        if self.structure is not None:            # structure session: edit immediately
            self.enter_edit_mode()

    # ---------------------------------------------------------------- mesh
    def request_rebuild(self, now: bool = False) -> None:
        """Debounced: the mesh is rebuilt 0.15 s after the last change."""
        if self.info is None:
            return
        self.rebuild_at = time.perf_counter() + (0.0 if now else 0.15)

    def start_rebuild(self) -> None:
        from world_generator import glmesh

        self.rebuild_at = None
        self.mesh_request += 1
        request = self.mesh_request
        lod = 1 if self.settings["quality"] == "high" else self.info.low_quality_lod
        self.mesh_started = time.perf_counter()
        edits = tuple(self.editor.log) if self.editor is not None else ()
        self.mesh_futures = [(request, self.workers.submit(
            glmesh.worker_faces, self.info.path, self.view, self.y_clip, self.settings["shading"], lod, True, d,
            edits)) for d in range(6)]

    def poll_workers(self) -> None:
        from world_generator.glmesh import GLMeshData

        if self.load_future is not None and self.load_future.done():
            fut, self.load_future = self.load_future, None
            try:
                self._loaded(fut.result())
            except Exception as exc:  # noqa: BLE001 - report any failure to the user
                if self._retry_with_threads(exc):
                    self.load(self._last_load_path)
                else:
                    self.status_note = ""
                    self.show_message("Cannot open world", str(exc))
        if self.channels_future is not None and self.channels_future.done():
            fut, self.channels_future = self.channels_future, None
            try:
                self._channels_loaded(*fut.result())
            except Exception as exc:  # noqa: BLE001
                if self._retry_with_threads(exc):
                    self.enter_edit_mode()
                else:
                    self.status_note = ""
                    self.show_message("Edit mode", f"Cannot load the world for editing: {exc}")
        if self.stats_future is not None and self.stats_future.done():
            fut, self.stats_future = self.stats_future, None
            self.status_note = ""
            try:
                self.show_message("World statistics", fut.result())
            except Exception as exc:  # noqa: BLE001
                self.show_message("World statistics", f"failed: {exc}")
        if self.generate_future is not None and self.generate_future.done():
            fut, self.generate_future = self.generate_future, None
            try:
                path = fut.result()
            except Exception as exc:  # noqa: BLE001
                if self._retry_with_threads(exc):
                    self.generate(self._last_generate)
                else:
                    self.status_note = ""
                    self.show_message("Generation failed", str(exc))
            else:
                self.status_note = f"Saved {path}"
                self.load(path)
        if self.mesh_futures and all(f.done() for _, f in self.mesh_futures):
            futures, self.mesh_futures = self.mesh_futures, []
            if futures[0][0] != self.mesh_request:
                return                                   # stale: a newer build is running
            try:
                parts = [f.result() for _, f in futures]
            except Exception as exc:  # noqa: BLE001
                if self._retry_with_threads(exc):
                    self.start_rebuild()
                else:
                    self.show_message("Mesh build failed", str(exc))
                return
            data = GLMeshData.concat(parts)
            self.mesh.upload(data)
            self.face_count, self.vertex_count = data.face_count, data.vertex_count
            self.build_time = time.perf_counter() - self.mesh_started
            self._build_legend()

    # ------------------------------------------------------- structures
    def open_structure_menu(self) -> None:
        items = [Entry("New structure...", self.open_new_structure_form),
                 Entry("Open structure file...", self.open_structure_dialog)]
        if self.structure is not None:
            name = self.structure["name"]
            items.append(Entry(f"Editing '{name}': save structure  (Ctrl+S)", self.save_structure))
            items.append(Entry("Save structure as...", self.save_structure_as))
            items.append(Entry(f"Set anchor to the hovered cell  (K)  - now {self.structure['anchor']}",
                               kind="title"))
        items.append(Entry("Back", kind="back"))
        self.open_overlay(Overlay(self, "Structures", items, tag="structures"))

    def open_new_structure_form(self, path: str | None = None) -> None:
        g = self.gen_structure
        if path:
            g["path"] = path
            g["name"] = Path(path).stem
        specs = list(builtin_rules()) + ["custom file..."]

        def rules_label() -> str:
            r = g["rules"]
            return f"Materials from rule set: {r if r in builtin_rules() else Path(r).name}  (Enter: next)"

        def next_rules() -> None:
            current = g["rules"] if g["rules"] in builtin_rules() else "custom file..."
            spec = specs[(specs.index(current) + 1) % len(specs)]
            if spec == "custom file...":
                chosen = self.ask_file("Open rule file")
                spec = chosen or specs[0]
            g["rules"] = spec

        def edit(key, label, allowed="0123456789"):
            return Entry(lambda: f"{label}: [{g[key]}]", kind="edit", get=lambda: g[key],
                         set_=lambda v: g.__setitem__(key, v), allowed=allowed)

        items = [
            edit("name", "Name (type letters)", "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"),
            Entry(rules_label, next_rules),
            edit("x", "Width  x"), edit("y", "Height y"), edit("z", "Depth  z"),
            Entry("Create  (an empty structure opens in edit mode)", self.create_structure_from_form),
            Entry("Back", kind="back"),
        ]
        self.open_overlay(Overlay(self, "New structure", items, tag="structure_form"))

    def create_structure_from_form(self) -> None:
        from world_generator.rules import RulesError, load_rules

        g = self.gen_structure
        try:
            size = tuple(int(g[k]) for k in ("x", "y", "z"))
            if min(size) < 1 or max(size) > 256:
                raise ValueError("size must be between 1 and 256 cells per axis")
            if not g["name"].strip():
                raise ValueError("a name is required")
            rules = load_rules(g["rules"])
        except (ValueError, RulesError) as exc:
            self.show_message("New structure", f"Invalid input: {exc}")
            return
        self.close_all_overlays()
        self.new_structure_world(g["name"].strip(), size, rules, g["rules"], g["path"] or None)

    def new_structure_world(self, name: str, size, rules, rules_spec: str, path: str | None,
                            structure=None, description: str = "") -> None:
        """Start a structure-editing session: a small empty world with the
        rule set's materials, optionally pre-filled with ``structure``."""
        import tempfile

        from world_generator.structures import MaterialIds, stamp
        from world_generator.world import World

        world = World(rules, *size, seed=0, validate_terrain=False)
        anchor = (size[0] // 2, 0, size[2] // 2)
        if structure is not None:
            stamp(world.channels, world.dimensions, structure, MaterialIds(rules, structure),
                  structure.anchor, 1)
            anchor = structure.anchor
        temp = Path(tempfile.gettempdir()) / f"world_viewer_structure_{os.getpid()}.json"
        world.save(temp)
        self.structure = {"name": name, "description": description, "path": path, "rules": rules_spec,
                          "anchor": anchor, "temp": str(temp)}
        self.load(str(temp), keep_structure=True)

    def open_structure_dialog(self) -> None:
        path = self.ask_file("Open structure file")
        if path:
            self.close_all_overlays()
            self.open_structure(path, None)

    def open_structure(self, path: str, rules_spec: str | None) -> None:
        """Open a structure file for editing. Materials come from ``rules_spec``
        (built-in name or rule file) or, without one, from the structure's
        own palette."""
        from world_generator.rules import RulesError, load_rules, parse_rules
        from world_generator.structures import (
            Structure,
            StructureError,
            rules_document_for,
        )

        try:
            structure = Structure.load(path)
            if rules_spec:
                rules = load_rules(rules_spec)
            else:
                rules = parse_rules(rules_document_for(structure))
                rules_spec = ""
            self.new_structure_world(structure.name, structure.size, rules, rules_spec, path, structure,
                                     structure.description)
        except (StructureError, RulesError, ValueError, OSError) as exc:
            self.show_message("Open structure", str(exc))

    def save_structure(self, path: str | None = None) -> None:
        from world_generator.structures import structure_from_world

        if self.structure is None or self.editor is None:
            return
        path = path or self.structure["path"]
        if not path:
            self.save_structure_as()
            return
        st = structure_from_world(self.editor.world, self.structure["name"], self.structure["description"],
                                  self.structure["anchor"])
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            st.save(path)
        except OSError as exc:
            self.show_message("Save structure", str(exc))
            return
        self.structure["path"] = path
        self.editor.dirty = False
        self.status_note = f"Saved structure {path} ({st.cell_count} cells)"

    def save_structure_as(self) -> None:
        if self.structure is None:
            return
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            self.show_message("Save structure", "tkinter is not available; start the viewer with "
                                                "--structure FILE to choose the file name.")
            return
        root = tk.Tk()
        root.withdraw()
        initial = Path(self.structure["path"]).name if self.structure["path"] else f"{self.structure['name']}.json"
        path = filedialog.asksaveasfilename(title="Save structure as", parent=root, defaultextension=".json",
                                            initialfile=initial, initialdir=str(Path.cwd() / "structures"),
                                            filetypes=[("Structure files", "*.json")])
        root.destroy()
        if path:
            self.save_structure(path)

    def set_anchor(self) -> None:
        if self.structure is None or self.last_hit is None:
            return
        self.structure["anchor"] = self.last_hit.cell
        if self.editor is not None:
            self.editor.dirty = True
        self.status_note = f"anchor set to {self.last_hit.cell}"
        self._update_highlight()

    # ---------------------------------------------------- files & extras
    def open_delete_menu(self) -> None:
        candidates = []
        if self.info is not None and Path(self.info.path).is_file():
            candidates.append(Path(self.info.path))
        for p in self.find_world_files(limit=12) + [Path(p) for p in self.settings.get("recent_files", [])]:
            if p.is_file() and p not in candidates:
                candidates.append(p)
        items = [Entry("Choose a world file to delete (asks for confirmation):", kind="title")]
        for p in candidates:
            size = p.stat().st_size / 1048576
            items.append(Entry(f"    {p.name}  ({size:.1f} MB)", lambda p=p: self.confirm_delete(p)))
        if not candidates:
            items.append(Entry("(no world files found)", kind="title"))
        items.append(Entry("Back", kind="back"))
        self.open_overlay(Overlay(self, "Delete a world file", items, tag="delete"))

    def confirm_delete(self, path: Path) -> None:
        def do_delete():
            try:
                path.unlink()
            except OSError as exc:
                self.show_message("Delete", f"Cannot delete {path}: {exc}")
                return
            self.settings["recent_files"] = [p for p in self.settings.get("recent_files", []) if p != str(path)]
            viewer_settings.save_settings(self.settings)
            self.close_all_overlays()
            if self.info is not None and Path(self.info.path) == path:
                self.unload_world()
                self.open_main_menu()
            self.status_note = f"Deleted {path.name}"
        self.open_overlay(Overlay(self, "Delete?", [
            Entry(f"Delete {path.name} permanently", do_delete),
            Entry("Cancel", kind="back"),
        ], tag="confirm"))

    def unload_world(self) -> None:
        self.info, self.scene_meta, self.editor, self.edit_mode = None, None, None, False
        self.mesh.count = 0
        self.highlight.count = 0
        self.face_count = self.vertex_count = 0
        if self.cut_slider is not None:
            self.cut_slider.delete()
            self.cut_slider = None
        self.window.set_caption("World Generator - 3-D viewer")
        self._build_toolbar()
        self._build_legend()

    def regenerate(self) -> None:
        """Generate a new world with the current world's embedded rules and size."""
        from world_generator.glmesh import GenerateRequest

        if self.info is None or self.info.rules_raw is None:
            return
        folder = GENERATED_DIR
        folder.mkdir(parents=True, exist_ok=True)
        rules_path = folder / f"rules_of_{Path(self.info.path).stem}.json"
        rules_path.write_text(json.dumps(self.info.rules_raw, indent=2), encoding="utf-8")
        x, y, z = self.info.dimensions
        self.generate(GenerateRequest("rules", str(rules_path), x, y, z))

    def show_stats(self) -> None:
        from world_generator import glmesh

        if self.info is None or self.stats_future is not None:
            return
        self.close_all_overlays()
        edits = tuple(self.editor.log) if self.editor is not None else ()
        self.status_note = "Computing statistics ..."
        self.stats_future = self.workers.submit(glmesh.worker_stats, self.info.path, edits)

    def screenshot(self, with_interface: bool | None = None) -> None:
        """Save the window as PNG; by default (setting) only the world is drawn."""
        if with_interface is None:
            with_interface = not self.settings["screenshot_world_only"]
        folder = Path.cwd() / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        name = Path(self.info.path).stem if self.info is not None else "viewer"
        path = folder / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        try:
            self.window.switch_to()
            self.draw_frame(with_interface)
            self.pyglet.image.get_buffer_manager().get_color_buffer().save(str(path))
        except Exception as exc:  # noqa: BLE001 - report, never crash the viewer
            self.status_note = f"screenshot failed: {exc}"
            return
        self.status_note = f"Saved {path}"

    def toggle_camera_mode(self) -> None:
        if self.cam.mode == "orbit":
            self.cam.mode = "fly"
            self._orbit_projection = self.cam.perspective
            self.cam.perspective = True                # fly mode only makes sense in perspective
        else:
            self.cam.mode = "orbit"
            self.cam.perspective = self._orbit_projection

    # ------------------------------------------------------------- editing
    def toggle_edit_mode(self) -> None:
        if self.info is None:
            return
        if self.edit_mode:
            self.edit_mode = False
            self.last_hit = None
            self.highlight.count = 0
            return
        if self.info.rules_raw is None:
            self.show_message("Edit mode", "Editing legacy growth-model worlds is not supported.")
            return
        if self.editor is None:
            self.enter_edit_mode()
        else:
            self.edit_mode = True

    def enter_edit_mode(self) -> None:
        from world_generator import glmesh

        if self.channels_future is None:
            self.status_note = "Loading cells for editing ..."
            self.channels_future = self.workers.submit(glmesh.worker_channels, self.info.path)

    def _channels_loaded(self, dims, rules_raw, seed, heightmap, channels) -> None:
        from world_generator.editing import WorldEditor
        from world_generator.world import World

        world = World(parse_rules(rules_raw), *dims, seed=seed, validate_terrain=False)
        world.heightmap = heightmap
        world.channels = dict(channels)
        world.generated = True
        self.editor = WorldEditor(world, structure_mode=self.structure is not None)
        self.edit_mode = True
        self.pick_grid = None
        self.status_note = ""
        if self.brush[0] in ("air", "erase") or self.structure is not None:
            brushes = self.editor.brushes()
            label, brush, _ = next(((lb, br, c) for lb, br, c in brushes if br[0] == "depth"), brushes[0])
            self.brush, self.brush_label = brush, label

    def open_brush_menu(self) -> None:
        if self.editor is None:
            if self.info is not None and not self.edit_mode:
                self.toggle_edit_mode()
            return
        items = []
        for label, brush, _color in self.editor.brushes():
            def choose(brush=brush, label=label):
                self.brush, self.brush_label = brush, label
                self.close_all_overlays()
            items.append(Entry(("> " if brush == self.brush else "   ") + label, choose))
        items.append(Entry("Back", kind="back"))
        self.open_overlay(Overlay(self, "Brush", items, tag="brush"))

    def _pick_grid(self):
        """Flat grid of the cells drawn in the current view (for picking)."""
        if self.pick_grid is None:
            from world_generator.glmesh import material_grid
            from world_generator.viewer3d import Scene

            scene = Scene.from_world(self.editor.world)
            self.pick_grid = material_grid(scene, self.view, self.y_clip)[0].ravel()
        return self.pick_grid

    def mouse_ray(self, x: float, y: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """World-space ray through window pixel (x, y) for the current camera
        (inverse of :func:`camera_matrix`)."""
        r, u, f = self.cam.basis()
        W, H = self.window.get_size()
        sx, sy = x - W / 2, y - H / 2
        if self.cam.perspective:
            k = 1.0 / (self.cam.zoom * self.cam.distance)
            direction = tuple(f[i] + sx * k * r[i] + sy * k * u[i] for i in range(3))
            return self.cam.position(), direction
        dist = 2 * self.diagonal + 1
        t = self.cam.target
        origin = tuple(t[i] + (sx / self.cam.zoom) * r[i] + (sy / self.cam.zoom) * u[i] - f[i] * dist
                       for i in range(3))
        return origin, f

    def edit_click(self, x: float, y: float, button: int, modifiers: int) -> bool:
        """Apply the brush where the user clicked; True if the world changed."""
        if self.editor is None or not self.edit_mode:
            return False
        mouse, key = self.pyglet.window.mouse, self.pyglet.window.key
        hit = self.pick_at(x, y)
        self.last_hit = hit
        self._update_highlight()
        if hit is None:
            return False
        if hit.y < 0:                                        # floor: only placing on top of it works
            if button == mouse.RIGHT or modifiers & (key.MOD_CTRL | key.MOD_COMMAND):
                return False
            changed = self.editor.paint_cube(hit.adjacent, self.brush_size, self.brush, None)
            if changed:
                self._after_edit()
            return bool(changed)
        if button == mouse.RIGHT:
            remove = ("void", 0) if hit.y <= self.editor.world.height_at(hit.x, hit.z) else ("air", 0)
            changed = self.editor.paint_cube(hit.cell, self.brush_size, remove)
        elif modifiers & (key.MOD_CTRL | key.MOD_COMMAND):
            changed = self.editor.paint_cube(hit.cell, self.brush_size, self.brush, hit.cell)
        else:
            if not self.editor.world.in_bounds(*hit.adjacent):
                self.status_note = "cannot place outside the world (Ctrl+click replaces the clicked cell)"
                return False
            changed = self.editor.paint_cube(hit.adjacent, self.brush_size, self.brush, hit.cell)
        if changed:
            self.status_note = ""
            self._after_edit()
        return bool(changed)

    def _after_edit(self) -> None:
        self.pick_grid = None
        self.request_rebuild(now=True)
        if self.last_hit is not None and self.last_hit.y >= 0:   # the cell under the pointer may have changed
            self.hover_info = self.describe_cell(self.last_hit.cell)

    def undo_edit(self) -> None:
        if self.editor is not None and self.editor.undo():
            self._after_edit()

    def save_world(self, path: str | None = None) -> None:
        if self.editor is None:
            return
        path = path or self.info.path
        try:
            self.editor.save(path)
        except OSError as exc:
            self.show_message("Save", str(exc))
            return
        self.status_note = f"Saved {path}"
        if path != self.info.path:
            self.info.path = path
            self.window.set_caption(f"World Generator - 3-D viewer - {Path(path).name}")
            viewer_settings.remember_file(self.settings, str(Path(path).resolve()))
            viewer_settings.save_settings(self.settings)
        self.request_rebuild(now=True)       # workers reload the saved file

    def save_world_as(self) -> None:
        if self.editor is None:
            return
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            self.show_message("Save as", "tkinter is not available; Ctrl+S saves to the current file.")
            return
        root = tk.Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(title="Save world as", parent=root, defaultextension=".json",
                                            initialfile=Path(self.info.path).name,
                                            filetypes=[("World files", "*.json")])
        root.destroy()
        if path:
            self.save_world(path)

    def _update_highlight(self) -> None:
        """Wireframe boxes: hovered cell (white), brush extent (white), placement
        target (yellow), structure anchor (cyan) and structure bounds (grey)."""
        import numpy as np

        from world_generator.glmesh import GLMeshData

        hit = self.last_hit
        if (hit is None and self.structure is None) or not self.edit_mode:
            self.highlight.count = 0
            return
        edges = np.array([0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7], np.uint32)
        positions, colors, indices = [], [], []

        def add_box(lo, size, e, color):
            """Outline of the box from ``lo`` spanning ``size`` cells, grown by ``e``."""
            x, y, z = lo
            sx, sy, sz = size
            base = 8 * len(positions)
            positions.append(np.array([[x - e, y - e, z - e], [x + sx + e, y - e, z - e],
                                       [x + sx + e, y + sy + e, z - e], [x - e, y + sy + e, z - e],
                                       [x - e, y - e, z + sz + e], [x + sx + e, y - e, z + sz + e],
                                       [x + sx + e, y + sy + e, z + sz + e], [x - e, y + sy + e, z + sz + e]],
                                      np.float32))
            colors.append(np.tile(np.array(color, np.uint8), (8, 1)))
            indices.append(edges + base)

        def brush_cube(cell):
            size = self.brush_size
            lo = -((size - 1) // 2)
            return (cell[0] + lo, cell[1] + lo, cell[2] + lo), (size, size, size)

        if hit is not None and hit.y >= 0:
            add_box(hit.cell, (1, 1, 1), 0.02, (255, 255, 255))
            if self.brush_size > 1:
                add_box(*brush_cube(hit.cell), 0.04, (255, 255, 255))
        if hit is not None and self.editor.world.in_bounds(*hit.adjacent):
            add_box(*brush_cube(hit.adjacent), -0.05, (255, 220, 60))
        if self.structure is not None:
            add_box(self.structure["anchor"], (1, 1, 1), 0.08, (80, 230, 255))
            add_box((0, 0, 0), self.editor.world.dimensions, 0.0, (150, 150, 160))
        if not positions:
            self.highlight.count = 0
            return
        self.highlight.upload(GLMeshData(np.concatenate(positions), np.concatenate(colors),
                                         np.concatenate(indices).astype(np.uint32), 12 * len(positions)))

    # ------------------------------------------------------------ controls
    def set_view(self, name: str) -> None:
        if self.info is not None and name in self.info.views and name != self.view:
            self.view = name
            self.pick_grid = None
            self._build_legend()
            self.request_rebuild(now=True)

    def cycle_view(self) -> None:
        if self.info is not None:
            views = self.info.views
            self.set_view(views[(views.index(self.view) + 1) % len(views)])

    def toggle_shading(self) -> None:
        self.settings["shading"] = not self.settings["shading"]
        viewer_settings.save_settings(self.settings)
        self.request_rebuild(now=True)

    def toggle_quality(self) -> None:
        self.settings["quality"] = "low" if self.settings["quality"] == "high" else "high"
        viewer_settings.save_settings(self.settings)
        self.request_rebuild(now=True)

    def toggle_perspective(self) -> None:
        self.cam.perspective = not self.cam.perspective

    def change_clip(self, delta: int) -> None:
        if self.info is None:
            return
        Y = self.info.dimensions[1]
        cur = Y - 1 if self.y_clip is None else self.y_clip
        self.set_clip(cur + delta)

    def set_clip(self, y: int) -> None:
        """Hide every cell above ``y`` (``y >= Y - 1`` shows everything)."""
        if self.info is None:
            return
        Y = self.info.dimensions[1]
        new = max(0, min(Y - 1, int(y)))
        new_clip = None if new >= Y - 1 else new
        if new_clip != self.y_clip:
            self.y_clip = new_clip
            self.pick_grid = None
            if self.cut_slider is not None:
                self.cut_slider.refresh()
            self.request_rebuild()

    def fit(self) -> None:
        if self.info is None:
            return
        if self.cam.mode == "fly":
            self.toggle_camera_mode()
        self.cam.yaw, self.cam.pitch = 35.0, 30.0
        W, H = self.window.get_size()
        self.cam.fit(self.info.dimensions, W, H - self.toolbar.height - LINE)

    def zoom(self, factor: float, at: tuple[float, float] | None = None) -> None:
        if at is not None and self.settings["zoom_to_cursor"]:
            W, H = self.window.get_size()
            self.cam.zoom_at(factor, at[0] - W / 2, (H / 2) - at[1])   # Camera uses y-down pixels
        else:
            self.cam.zoom_by(factor)

    @property
    def diagonal(self) -> float:
        if self.info is None:
            return 10.0
        X, Y, Z = self.info.dimensions
        return math.sqrt(X * X + Y * Y + Z * Z)

    # -------------------------------------------------------------- events
    def on_draw(self):
        t = time.perf_counter()
        self.draw_frame(True)
        self.frame_times.append(time.perf_counter() - t)
        if len(self.frame_times) > 60:
            del self.frame_times[:-60]

    def draw_frame(self, with_interface: bool) -> None:
        gl = self.gl
        self.window.clear()
        if self.info is not None and self.mesh.count:
            gl.glEnable(gl.GL_DEPTH_TEST)
            self.program.use()
            W, H = self.window.get_size()
            self.program["mvp"] = camera_matrix(self.cam, W, H, self.diagonal)
            self.mesh.draw()
            if self.edit_mode and self.highlight.count:
                gl.glDisable(gl.GL_DEPTH_TEST)
                self.highlight.draw(lines=True)
            self.program.stop()
            gl.glDisable(gl.GL_DEPTH_TEST)
        if with_interface:
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            self.ui_batch.draw()

    def update(self, dt: float) -> None:
        self.poll_workers()
        if self.rebuild_at is not None and time.perf_counter() >= self.rebuild_at:
            self.start_rebuild()
        if self.info is not None and self.overlay is None:
            self.apply_held_keys(dt)
        self.toolbar.refresh()
        now = time.perf_counter()
        if now - self.last_status > 0.1:
            self.last_status = now
            self.update_labels()

    def apply_held_keys(self, dt: float) -> None:
        key = self.pyglet.window.key
        k = self.keys
        s = self.settings
        factor = self.speed_factor()
        rate = ARROW_STEPS[s["arrow_step"]] * 10 * dt * (-1 if s["invert_arrows"] else 1)
        dyaw = (k[key.RIGHT] - k[key.LEFT]) * rate
        dpitch = (k[key.UP] - k[key.DOWN]) * rate
        if dyaw or dpitch:
            self.turn(dyaw, dpitch)
        step = max(1.0, MOVE_STEPS[s["move_step"]] * max(self.info.dimensions)) * 10 * dt * factor
        forward = (k[key.W] - k[key.S]) * (-1 if s["invert_forward"] else 1)
        right = k[key.D] - k[key.A]
        up = k[key.R] - k[key.F]
        if forward or right or up:
            if self.cam.mode == "fly":
                self.cam.fly(right * step, up * step, forward * step)
            else:
                self.cam.move(right * step, up * step, forward * step)

    def speed_factor(self) -> float:
        """Shift = swift (x4), Ctrl = precision (x0.2) while moving."""
        key, k = self.pyglet.window.key, self.keys
        if k[key.LSHIFT] or k[key.RSHIFT]:
            return 4.0
        if k[key.LCTRL] or k[key.RCTRL] or k[key.LCOMMAND] or k[key.RCOMMAND]:
            return 0.2
        return 1.0

    def turn(self, dyaw: float, dpitch: float) -> None:
        if self.cam.mode == "fly":
            self.cam.look(dyaw, dpitch)
        else:
            self.cam.orbit(dyaw, dpitch)

    def on_key_press(self, symbol, modifiers):
        key = self.pyglet.window.key
        ov = self.overlay
        if ov is not None:
            if symbol in (key.F1, key.H) and ov.tag == "help" or symbol == key.G and ov.tag == "generate":
                ov.close()
            elif ov.handles_text() and symbol == key.BACKSPACE:
                ov.backspace()
            elif symbol in (key.UP,):
                ov.move(-1)
            elif symbol in (key.DOWN,):
                ov.move(1)
            elif symbol in (key.ENTER, key.RETURN, key.RIGHT) or (symbol == key.SPACE and not ov.handles_text()):
                ov.activate()
            elif symbol == key.ESCAPE or (symbol in (key.BACKSPACE, key.LEFT) and not ov.handles_text()):
                ov.close()
            return self.pyglet.event.EVENT_HANDLED
        ctrl = modifiers & (key.MOD_CTRL | key.MOD_COMMAND)
        if ctrl and symbol == key.Z:
            self.undo_edit()
        elif ctrl and symbol == key.S:
            if self.structure is not None:
                self.save_structure_as() if modifiers & key.MOD_SHIFT else self.save_structure()
            elif modifiers & key.MOD_SHIFT:
                self.save_world_as()
            else:
                self.save_world()
        elif symbol == key.K and self.structure is not None:
            self.set_anchor()
        elif symbol == key.E:
            self.toggle_edit_mode()
        elif symbol == key.B:
            self.open_brush_menu()
        elif symbol == key.C:
            self.toggle_camera_mode()
        elif symbol == key.I:
            self.show_stats()
        elif symbol == key.F12:
            self.screenshot(with_interface=True if modifiers & key.MOD_SHIFT else None)
        elif symbol == key.COMMA and self.edit_mode:
            self.brush_size = max(1, self.brush_size - 1)
            self._update_highlight()
        elif symbol == key.PERIOD and self.edit_mode:
            self.brush_size = min(3, self.brush_size + 1)
            self._update_highlight()
        elif symbol == key.ESCAPE:
            self.open_main_menu()
        elif symbol in (key.F1, key.H):
            self.show_help()
        elif symbol == key.O:
            self.open_dialog()
        elif symbol == key.G:
            self.open_generate_menu()
        elif symbol == key.TAB:
            self.cycle_view()
        elif key._1 <= symbol <= key._6 and self.info is not None:
            n = symbol - key._1
            if n < len(self.info.views):
                self.set_view(self.info.views[n])
        elif symbol == key.L:
            self.toggle_shading()
        elif symbol == key.P:
            self.toggle_perspective()
        elif symbol == key.Q:
            self.toggle_quality()
        elif symbol == key.HOME:
            self.fit()
        elif symbol in (key.BRACKETLEFT, key.PAGEDOWN):
            self.change_clip(-1)
        elif symbol in (key.BRACKETRIGHT, key.PAGEUP):
            self.change_clip(1)
        elif symbol in (key.PLUS, key.EQUAL, key.NUM_ADD):
            self.zoom(ZOOM_STEP)
        elif symbol in (key.MINUS, key.NUM_SUBTRACT):
            self.zoom(1 / ZOOM_STEP)
        return self.pyglet.event.EVENT_HANDLED

    def on_mouse_press(self, x, y, button, modifiers):
        self._press = None
        ov = self.overlay
        if ov is not None:
            ov.click(x, y)
            return
        if self.toolbar.click(x, y):
            return
        if self.cut_slider is not None and self.cut_slider.hit(x, y):
            self.cut_slider.dragging = True
            self.cut_slider.set_from_x(x)
            return
        self._press = (button, int(x), int(y), modifiers)

    def on_mouse_release(self, x, y, button, modifiers):
        if self.cut_slider is not None:
            self.cut_slider.dragging = False
        press, self._press = self._press, None
        # A press and release within a few pixels is a click (drags rotate / pan).
        if press is not None and self.edit_mode and abs(press[1] - x) <= 4 and abs(press[2] - y) <= 4:
            self.edit_click(x, y, press[0], press[3])

    def on_text(self, text):
        ov = self.overlay
        if ov is not None and ov.handles_text():
            ov.on_text(text)

    def on_mouse_motion(self, x, y, dx, dy):
        if self.overlay is not None:
            self.overlay.hover(x, y)
        elif self.edit_mode and self.editor is not None:
            self.hover_cell(x, y)

    def pick_at(self, x: float, y: float):
        """The cell under window pixel (x, y); when no drawn cell is hit, the
        floor of the world box counts as a surface to place on (so empty
        structure worlds can be started)."""
        from world_generator.editing import Hit

        origin, direction = self.mouse_ray(x, y)
        hit = self.editor.pick(origin, direction, self._pick_grid())
        if hit is None and direction[1] < 0:
            t = -origin[1] / direction[1]                    # where the ray crosses y = 0
            fx, fz = origin[0] + direction[0] * t, origin[2] + direction[2] * t
            X, _, Z = self.editor.world.dimensions
            if 0 <= fx < X and 0 <= fz < Z:
                hit = Hit(int(fx), -1, int(fz), (0, 1, 0))   # "cell" below the floor
        return hit

    def hover_cell(self, x: float, y: float) -> None:
        """Outline the cell under the pointer and describe it in the status bar."""
        hit = self.pick_at(x, y)
        if hit != self.last_hit:
            self.last_hit = hit
            self._update_highlight()
        if hit is None:
            self.hover_info = ""
        elif hit.y < 0:
            self.hover_info = f"floor below ({hit.x}, 0, {hit.z})"
        else:
            self.hover_info = self.describe_cell(hit.cell)

    def describe_cell(self, cell: tuple[int, int, int]) -> str:
        w = self.editor.world
        c = w.cell(*cell)
        rules = w.rules
        if c["depth"] <= 0:
            what = "air"
        else:
            dt = rules.depth_type_by_id(c["depth"])
            what = f"{dt.name if dt else '?'}" + (" (void)" if c["cave"] and not c["liquid"] else "")
        if c["liquid"]:
            lq = rules.liquid_by_id(c["liquid"])
            what += f", {lq.name if lq else '?'}"
        if c["ore"]:
            ore = rules.ore_by_id(c["ore"])
            what += f", ore {ore.name if ore else '?'}"
        return f"({cell[0]}, {cell[1]}, {cell[2]}): {what}"

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.overlay is not None or self.info is None:
            return
        if self.cut_slider is not None and self.cut_slider.dragging:
            self.cut_slider.set_from_x(x)
            return
        mouse = self.pyglet.window.mouse
        s = self.settings
        rotate_button = mouse.RIGHT if s["swap_buttons"] else mouse.LEFT
        shift = bool(modifiers & self.pyglet.window.key.MOD_SHIFT)
        if buttons & rotate_button and not shift:
            speed = ROTATE_SPEEDS[s["rotate_speed"]]
            self.turn(dx * speed * (-1 if s["invert_rotate_x"] else 1),
                      -dy * speed * (-1 if s["invert_rotate_y"] else 1))
        else:
            self.cam.pan_pixels(dx * (-1 if s["invert_pan_x"] else 1),
                                -dy * (-1 if s["invert_pan_y"] else 1))

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if self.overlay is not None or self.info is None:
            return
        amount = scroll_y * (-1 if self.settings["invert_zoom"] else 1)
        amount = max(-3.0, min(3.0, amount))            # touchpads report fractional amounts
        if self.cam.mode == "fly":
            self.cam.dolly(amount * 0.05 * max(self.info.dimensions) * self.speed_factor())
        else:
            self.zoom(ZOOM_STEP ** amount, at=(x, y))

    def on_resize(self, width, height):
        self.status_bg.width = width
        self.status_label.y = (LINE + 4) / 2
        self.toolbar.layout()
        self.info_label.y = height - self.toolbar.height - 16
        self._build_legend()
        for ov in self.overlays:
            ov.layout()
            ov.set_visible(ov is self.overlays[-1])

    def on_close(self):
        if self.editor and self.editor.dirty and not self._closing:
            self._closing = True
            self.confirm_discard(self._force_close)
            self._closing = False
            return self.pyglet.event.EVENT_HANDLED
        self.workers.shutdown()

    def _force_close(self):
        if self.editor is not None:
            self.editor.dirty = False
        self.window.close()

    # ---------------------------------------------------------------- labels
    def update_labels(self) -> None:
        c = self.cam
        if self.frame_times:
            avg = sum(self.frame_times) / len(self.frame_times)
        else:
            avg = 0.0
        fps = self.pyglet.clock.get_frequency()
        building = self.mesh_futures and "  |  building mesh ..." or ""
        note = f"  |  {self.status_note}" if self.status_note else ""
        mode = ("fly" if c.mode == "fly" else "orbit") + (", perspective" if c.perspective else ", orthographic")
        if self.edit_mode and self.editor is not None:
            unsaved = " (unsaved)" if self.editor.dirty else ""
            hover = f"  |  {self.hover_info}" if self.hover_info else ""
            if self.structure is not None:
                text = (f"STRUCTURE '{self.structure['name']}' {self.info.dimensions[0]}x{self.info.dimensions[1]}x"
                        f"{self.info.dimensions[2]}  anchor {self.structure['anchor']}  brush: {self.brush_label} "
                        f"x{self.brush_size}{unsaved}{hover}  |  click: place  Ctrl+click: replace  right-click: "
                        f"remove  K: anchor  Ctrl+S: save structure  6: structure view{building}{note}")
            else:
                text = (f"EDIT  brush: {self.brush_label} x{self.brush_size}{unsaved}{hover}  |  click: place   "
                        f"Ctrl+click: replace   right-click: remove   ,/. size   Ctrl+Z undo   Ctrl+S save   E: leave"
                        f"{building}{note}")
        else:
            text = (f"yaw {c.yaw:6.1f}  pitch {c.pitch:5.1f}  zoom {c.zoom:5.2f} px/cell  "
                    f"target ({c.target[0]:.0f}, {c.target[1]:.0f}, {c.target[2]:.0f})  {mode}  |  "
                    f"{self.face_count:,} faces  draw {avg * 1000:.1f} ms  {fps:.0f} fps{building}{note}"
                    f"  |  Esc: menu  F1: help")
        if self.status_label.text != text:
            self.status_label.text = text
        if self.info is None:
            info = "No world loaded.\nEsc: menu"
        else:
            X, Y, Z = self.info.dimensions
            lod = 1 if self.settings["quality"] == "high" else self.info.low_quality_lod
            quality = "high" if lod == 1 else f"low ({lod}x{lod}x{lod} blocks)"
            info = (f"{self.info.title}\n{X} x {Y} x {Z} cells\nview: {self.view}\ncut: {self.cut_text()}\n"
                    f"quality: {quality}\nfaces: {self.face_count:,}  vertices: {self.vertex_count:,}\n"
                    f"mesh built in {self.build_time:.2f} s\nworkers: {self.workers.max_workers} "
                    f"{self.workers.kind}")
        if self.info_label.text != info:
            self.info_label.text = info


def fallback_to_tk(argv: list[str], reason: str) -> int:
    print(f"note: {reason}; starting the Tk viewer instead", file=sys.stderr)
    script = REPO_ROOT / "scripts" / "world_viewer_tk.py"
    args = [a for a in argv if not a.startswith("--workers")]
    if "--workers" in argv:                      # drop the value that followed it
        i = argv.index("--workers")
        if i + 1 < len(argv) and argv[i + 1] in args:
            args.remove(argv[i + 1])
    sys.argv = [str(script)] + args
    runpy.run_path(str(script), run_name="__main__")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description="3-D viewer for saved worlds (OpenGL).")
    p.add_argument("file", nargs="?", help="world file to open (JSON); omit for the main menu")
    p.add_argument("--view", choices=VIEWS, default="composite", help="initial channel")
    p.add_argument("--quality", choices=QUALITIES, default=None,
                   help="visual quality (default: the saved setting, initially high)")
    p.add_argument("--workers", type=int, default=None,
                   help="number of worker processes for meshing (default: up to 6)")
    p.add_argument("--backend", choices=("gl", "tk"), default="gl", help="force a viewer back-end")
    p.add_argument("--no-gl", action="store_true", help="do not use OpenGL: start the Tk viewer")
    p.add_argument("--generate", metavar="RULES", default=None,
                   help="generate a world with this rule set (built-in name or file) and open it")
    p.add_argument("--seed", type=int, default=None, help="seed for --generate (default: random)")
    p.add_argument("--structure", metavar="FILE", default=None,
                   help="open a structure file for editing (or create it if it does not exist)")
    p.add_argument("--rules", metavar="RULES", default=None,
                   help="rule set providing the materials for --structure (default: the structure's palette)")
    args = p.parse_args(argv)
    if args.backend == "tk" or args.no_gl:
        clean = [a for a in argv if a not in ("--backend", "tk", "gl", "--no-gl")]
        if args.generate or args.structure:
            print("note: --generate and --structure are only available in the OpenGL viewer", file=sys.stderr)
            clean = [a for a in clean if a not in ("--generate", args.generate, "--seed", str(args.seed),
                                                   "--structure", args.structure, "--rules", args.rules)]
        return fallback_to_tk(clean, "Tk back-end requested")
    try:
        import numpy
        import pyglet
        del numpy
    except ImportError as exc:
        return fallback_to_tk(argv, f"{exc}. Install the viewer requirements with "
                                    f"'pip install -r requirements-viewer.txt'")
    try:
        viewer = Viewer(args.file, args.view, args.quality, args.workers, args.generate, args.seed,
                        args.structure, args.rules)
    except Exception as exc:  # noqa: BLE001 - no usable OpenGL window
        return fallback_to_tk(argv, f"cannot create an OpenGL window ({exc})")
    pyglet.app.run(1 / 120)
    viewer.workers.shutdown()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
