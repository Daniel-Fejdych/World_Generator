#!/usr/bin/env python3
"""3-D viewer for saved worlds - tkinter fallback (no extra dependencies).

    python scripts/world_viewer_tk.py [WORLD.json] [--view composite|depth|cave|liquid|ore]
                                      [--quality high|low]

This is the software-rendered fallback for machines without OpenGL; the
main viewer is scripts/world_viewer.py (pyglet + numpy). On Windows the Tk
canvas repaints slowly (about one second per 10,000 polygons), so prefer the
main viewer there.

Open a world written by ``python -m world_generator --save FILE`` (or a
legacy growth-model file) and look at it from any angle:

    left-drag            rotate (orbit around the target point)
    right-drag / middle  pan (move the target in the view plane)
    mouse wheel, + / -   zoom in / out (towards the mouse pointer)
    arrow keys           rotate in steps
    W / S, A / D         move the target forward/back, left/right (horizontal)
    R / F                move the target up / down
    1 .. 6, Tab          switch the visible channel
    [ / ], PgDn / PgUp   lower / raise the horizontal cut (hide cells above it)
    L                    toggle face shading (flat single colours when off)
    P                    toggle perspective / orthographic projection
    Q                    toggle high / low visual quality
    Home                 fit the whole world into the window
    O                    open another world file
    F1 / H               show this help
    Esc                  quit

Mouse and keyboard directions, speeds and the quality mode can be changed in
the Settings menu; the choices are remembered in ~/.world_viewer_settings.json.

Each material (depth type, liquid, ore, void) is drawn in a single colour;
with shading on, the visible face directions of a block use fixed brightness
levels of that colour so the shape reads as 3-D.

Every frame is drawn completely before it is shown; there are no partial or
preview frames. The frame rate is whatever the machine manages: a 64x64x48
world takes roughly 60-150 ms per frame in high quality on a typical laptop
and a fraction of that in low quality (which views the world in 2x2x2 or
larger blocks).
"""

from __future__ import annotations

import argparse
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world_generator import viewer_settings
from world_generator.viewer3d import (
    BACKGROUND,
    VIEWS,
    Camera,
    Mesh,
    Scene,
    load_scene,
    render,
)
from world_generator.viewer_settings import (
    ARROW_STEPS,
    DEFAULT_SETTINGS,
    MOVE_STEPS,
    QUALITIES,
    ROTATE_SPEEDS,
    ZOOM_STEP,
)

HELP_TEXT = "Mouse and keys:\n" + __doc__.split("from any angle:\n", 1)[1].split("\nMouse and keyboard", 1)[0]


def load_settings() -> dict:
    return viewer_settings.load_settings(SETTINGS_FILE)


def save_settings(settings: dict) -> None:
    viewer_settings.save_settings(settings, SETTINGS_FILE)


SETTINGS_FILE = viewer_settings.SETTINGS_FILE   # tests may point this elsewhere


class PolygonPool:
    """Reuses canvas polygon items between frames.

    Creating and deleting thousands of canvas items every frame costs about
    twice as much as moving existing ones with ``coords`` and recolouring
    them with ``itemconfigure``. Items are created in order, so item ``i`` is
    stacked above item ``i - 1``; assigning the i-th polygon of a frame (in
    painter's order) to item ``i`` keeps the painter's order intact. Items
    not needed by a frame are hidden, not deleted.
    """

    def __init__(self, canvas: tk.Canvas):
        self.canvas = canvas
        self.ids: list[int] = []
        self.colors: list[str | None] = []
        self.visible = 0

    def reset(self) -> None:
        self.canvas.delete("all")
        self.ids = []
        self.colors = []
        self.visible = 0

    def draw(self, polys: list) -> None:
        canvas = self.canvas
        ids, colors = self.ids, self.colors
        coords, cfg, create = canvas.coords, canvas.itemconfigure, canvas.create_polygon
        n = len(polys)
        while len(ids) < n:
            ids.append(create(0, 0, 0, 0, 0, 0, 0, 0, fill="", outline=""))
            colors.append(None)
        for i in range(self.visible, n):          # items that were hidden last frame
            cfg(ids[i], state="normal")
        for i in range(n, self.visible):          # items no longer needed
            cfg(ids[i], state="hidden")
        self.visible = n
        for i, (pts, col) in enumerate(polys):
            item = ids[i]
            coords(item, *pts)
            if colors[i] != col:
                # Outline in the fill colour: Tk fills polygons on integer
                # pixels and would otherwise leave 1-px cracks between faces.
                cfg(item, fill=col, outline=col)
                colors[i] = col


class ViewerApp:
    def __init__(self, root: tk.Tk, path: str | None = None, view: str = "composite",
                 quality: str | None = None):
        self.root = root
        self.root.title("World Generator - 3-D viewer")
        self.settings = load_settings()
        if quality in QUALITIES:
            self.settings["quality"] = quality
        self.scene: Scene | None = None
        self.mesh: Mesh | None = None
        self.cam = Camera()
        self.view = view
        self.y_clip: int | None = None
        self.build_time = 0.0
        self.last_frame = 0.0
        self.last_polys = 0
        self._pending: str | None = None
        self._pending_rebuild: str | None = None
        self._legend_view: str | None = None
        self._drag: tuple[int, int, int] | None = None   # (button, x, y)
        self._fitted = False
        self._build_vars()
        self._build_ui()
        self._build_menu()
        self._bind()
        if path:
            self.root.after(50, lambda: self.open_file(path))
        else:
            self.set_status("No world loaded - press O or use File > Open to load a world file.")

    # ------------------------------------------------------------------ UI
    def _build_vars(self) -> None:
        s = self.settings
        self.view_var = tk.StringVar(value=self.view)
        self.clip_var = tk.IntVar(value=0)
        self.perspective = tk.BooleanVar(value=False)
        self.shaded = tk.BooleanVar(value=s["shading"])
        self.quality_var = tk.StringVar(value=s["quality"])
        self.bool_vars = {key: tk.BooleanVar(value=s[key]) for key in
                          ("invert_rotate_x", "invert_rotate_y", "invert_pan_x", "invert_pan_y",
                           "invert_zoom", "swap_buttons", "zoom_to_cursor", "invert_arrows",
                           "invert_forward")}
        self.choice_vars = {key: tk.StringVar(value=s[key]) for key in
                            ("rotate_speed", "arrow_step", "move_step")}

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(top, text="Open...", command=self.open_dialog).pack(side=tk.LEFT)
        ttk.Label(top, text="  Channel:").pack(side=tk.LEFT)
        self.view_buttons = ttk.Frame(top)
        self.view_buttons.pack(side=tk.LEFT)
        self._make_view_buttons(VIEWS)
        ttk.Checkbutton(top, text="Shading", variable=self.shaded,
                        command=self.on_shading).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Checkbutton(top, text="Perspective", variable=self.perspective,
                        command=self.toggle_perspective).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(top, text="  Quality:").pack(side=tk.LEFT)
        for q in QUALITIES:
            ttk.Radiobutton(top, text=q, value=q, variable=self.quality_var,
                            command=self.on_quality).pack(side=tk.LEFT)
        ttk.Button(top, text="Fit", command=self.fit).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(top, text="Help", command=self.show_help).pack(side=tk.LEFT, padx=(6, 0))

        # Pack order matters: Tk's packer gives space to widgets in packing
        # order, so the status bar and the side panel are packed *before* the
        # canvas. Otherwise they are squeezed out when the window is smaller
        # than the canvas's requested size (the status bar was invisible on
        # Linux and the panels were cut off after resizing).
        self.status = ttk.Label(self.root, text="", anchor=tk.W, padding=(6, 2))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)
        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        side = ttk.Frame(body, padding=6, width=200)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas = tk.Canvas(body, width=900, height=650, bg=BACKGROUND, highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.pool = PolygonPool(self.canvas)

        ttk.Label(side, text="Horizontal cut (max y shown)").pack(anchor=tk.W)
        self.clip_scale = tk.Scale(side, from_=0, to=1, orient=tk.HORIZONTAL, variable=self.clip_var,
                                   command=lambda _v: self.set_clip(self.clip_var.get()), length=180)
        self.clip_scale.pack(anchor=tk.W, fill=tk.X)
        ttk.Label(side, text="Legend").pack(anchor=tk.W, pady=(10, 2))
        self.legend = ttk.Frame(side)
        self.legend.pack(anchor=tk.W, fill=tk.X)
        self.info = ttk.Label(side, text="", justify=tk.LEFT, wraplength=190)
        self.info.pack(anchor=tk.W, pady=(12, 0))

    def _build_menu(self) -> None:
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open...", accelerator="O", command=self.open_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", accelerator="Esc", command=self.root.destroy)
        menubar.add_cascade(label="File", menu=file_menu)

        view_menu = tk.Menu(menubar, tearoff=False)
        view_menu.add_command(label="Fit world to window", accelerator="Home", command=self.fit)
        view_menu.add_checkbutton(label="Shading", variable=self.shaded, accelerator="L",
                                  command=self.on_shading)
        view_menu.add_checkbutton(label="Perspective projection", variable=self.perspective,
                                  accelerator="P", command=self.toggle_perspective)
        view_menu.add_separator()
        view_menu.add_radiobutton(label="High quality (every cell)", value="high",
                                  variable=self.quality_var, command=self.on_quality)
        view_menu.add_radiobutton(label="Low quality (blocks of cells, fastest)", value="low",
                                  variable=self.quality_var, command=self.on_quality)
        menubar.add_cascade(label="View", menu=view_menu)

        settings = tk.Menu(menubar, tearoff=False)
        mouse = tk.Menu(settings, tearoff=False)
        for key, label in (("invert_rotate_x", "Invert horizontal rotation"),
                           ("invert_rotate_y", "Invert vertical rotation"),
                           ("invert_pan_x", "Invert horizontal panning"),
                           ("invert_pan_y", "Invert vertical panning"),
                           ("invert_zoom", "Invert mouse-wheel zoom"),
                           ("swap_buttons", "Swap buttons (left = pan, right = rotate)"),
                           ("zoom_to_cursor", "Zoom towards the mouse pointer")):
            mouse.add_checkbutton(label=label, variable=self.bool_vars[key], command=self.on_setting)
        speed = tk.Menu(mouse, tearoff=False)
        for name in ROTATE_SPEEDS:
            speed.add_radiobutton(label=name, value=name, variable=self.choice_vars["rotate_speed"],
                                  command=self.on_setting)
        mouse.add_cascade(label="Rotation speed", menu=speed)
        settings.add_cascade(label="Mouse", menu=mouse)

        keys = tk.Menu(settings, tearoff=False)
        keys.add_checkbutton(label="Invert arrow keys", variable=self.bool_vars["invert_arrows"],
                             command=self.on_setting)
        keys.add_checkbutton(label="Invert W/S (forward/back)", variable=self.bool_vars["invert_forward"],
                             command=self.on_setting)
        arrow = tk.Menu(keys, tearoff=False)
        for name in ARROW_STEPS:
            arrow.add_radiobutton(label=name, value=name, variable=self.choice_vars["arrow_step"],
                                  command=self.on_setting)
        keys.add_cascade(label="Arrow-key rotation step", menu=arrow)
        move = tk.Menu(keys, tearoff=False)
        for name in MOVE_STEPS:
            move.add_radiobutton(label=name, value=name, variable=self.choice_vars["move_step"],
                                 command=self.on_setting)
        keys.add_cascade(label="Movement step (WASD / RF)", menu=move)
        settings.add_cascade(label="Keyboard", menu=keys)
        settings.add_separator()
        settings.add_command(label="Reset settings to defaults", command=self.reset_settings)
        menubar.add_cascade(label="Settings", menu=settings)

        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="Controls", accelerator="F1", command=self.show_help)
        menubar.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menubar)

    def _make_view_buttons(self, views: tuple[str, ...]) -> None:
        for child in self.view_buttons.winfo_children():
            child.destroy()
        for n, name in enumerate(views, 1):
            ttk.Radiobutton(self.view_buttons, text=f"{name} ({n})", value=name,
                            variable=self.view_var, command=self.change_view).pack(side=tk.LEFT)

    def _bind(self) -> None:
        c = self.canvas
        for button in (1, 2, 3):
            c.bind(f"<ButtonPress-{button}>", self.on_press)
            c.bind(f"<B{button}-Motion>", self.on_drag)
            c.bind(f"<ButtonRelease-{button}>", self.on_release)
        c.bind("<MouseWheel>", self.on_wheel)                       # Windows / macOS
        c.bind("<Button-4>", lambda e: self.on_wheel(e, 1))         # X11
        c.bind("<Button-5>", lambda e: self.on_wheel(e, -1))
        c.bind("<Configure>", self.on_resize)
        r = self.root
        r.bind("<Left>", lambda e: self.arrow(-1, 0))
        r.bind("<Right>", lambda e: self.arrow(1, 0))
        r.bind("<Up>", lambda e: self.arrow(0, 1))
        r.bind("<Down>", lambda e: self.arrow(0, -1))
        for key in ("plus", "equal", "KP_Add"):
            r.bind(f"<{key}>", lambda e: self.zoom(ZOOM_STEP))
        for key in ("minus", "KP_Subtract"):
            r.bind(f"<{key}>", lambda e: self.zoom(1 / ZOOM_STEP))
        r.bind("<Key>", self.on_key)
        r.bind("<Tab>", self.cycle_view)
        r.bind("<Home>", lambda e: self.fit())
        r.bind("<F1>", lambda e: self.show_help())
        r.bind("<Escape>", lambda e: self.root.destroy())

    # ------------------------------------------------------------- settings
    def on_setting(self) -> None:
        for key, var in self.bool_vars.items():
            self.settings[key] = bool(var.get())
        for key, var in self.choice_vars.items():
            self.settings[key] = var.get()
        save_settings(self.settings)

    def reset_settings(self) -> None:
        for key, value in DEFAULT_SETTINGS.items():
            self.settings[key] = value
        for key, var in self.bool_vars.items():
            var.set(self.settings[key])
        for key, var in self.choice_vars.items():
            var.set(self.settings[key])
        self.shaded.set(self.settings["shading"])
        self.quality_var.set(self.settings["quality"])
        save_settings(self.settings)
        self.rebuild()

    def on_quality(self) -> None:
        self.settings["quality"] = self.quality_var.get()
        save_settings(self.settings)
        self.rebuild()

    def on_shading(self) -> None:
        self.settings["shading"] = bool(self.shaded.get())
        save_settings(self.settings)
        self.rebuild()

    @property
    def lod(self) -> int:
        if self.scene is None or self.settings["quality"] == "high":
            return 1
        return self.scene.low_quality_lod()

    # -------------------------------------------------------------- loading
    def open_dialog(self) -> None:
        path = filedialog.askopenfilename(title="Open world",
                                          filetypes=[("World files", "*.json"), ("All files", "*")])
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        self.set_status(f"Loading {path} ...")
        self.root.update_idletasks()
        try:
            scene = load_scene(path)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot open world", str(exc))
            self.set_status(f"Failed to load {path}")
            return
        self.scene = scene
        self.mesh = None
        self.pool.reset()
        self._make_view_buttons(scene.views)
        if self.view not in scene.views:
            self.view = scene.views[0]
        self.view_var.set(self.view)
        self.y_clip = None
        Y = scene.dimensions[1]
        self.clip_scale.configure(to=Y - 1)
        self.clip_var.set(Y - 1)
        self.root.title(f"World Generator - 3-D viewer - {scene.title}")
        self._legend_view = None
        self._fitted = False
        self.fit(render_now=False)
        self.rebuild(delay=1)

    # ------------------------------------------------------------- controls
    def change_view(self) -> None:
        self.view = self.view_var.get()
        self.rebuild()

    def cycle_view(self, _event=None) -> str:
        if self.scene is not None:
            views = self.scene.views
            self.view = views[(views.index(self.view) + 1) % len(views)]
            self.view_var.set(self.view)
            self.rebuild()
        return "break"

    def set_clip(self, y: int) -> None:
        if self.scene is None:
            return
        Y = self.scene.dimensions[1]
        y = max(0, min(Y - 1, int(y)))
        new = None if y >= Y - 1 else y
        if new != self.y_clip:
            self.y_clip = new
            self.clip_var.set(y)
            self.rebuild()

    def toggle_perspective(self) -> None:
        self.cam.perspective = self.perspective.get()
        self.request_render()

    def arrow(self, dx: int, dy: int) -> None:
        step = ARROW_STEPS[self.settings["arrow_step"]]
        sign = -1 if self.settings["invert_arrows"] else 1
        self.cam.orbit(dx * step * sign, dy * step * sign)
        self.request_render()

    def zoom(self, factor: float, at: tuple[int, int] | None = None) -> None:
        if at is not None and self.settings["zoom_to_cursor"]:
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            if w <= 1 or h <= 1:
                w, h = self.canvas.winfo_reqwidth(), self.canvas.winfo_reqheight()
            cx, cy = w / 2, h / 2
            self.cam.zoom_at(factor, at[0] - cx, at[1] - cy)
        else:
            self.cam.zoom_by(factor)
        self.request_render()

    def move(self, dright: float, dup: float, dforward: float) -> None:
        if self.scene is None:
            return
        step = max(1.0, MOVE_STEPS[self.settings["move_step"]] * max(self.scene.dimensions))
        if self.settings["invert_forward"]:
            dforward = -dforward
        self.cam.move(dright * step, dup * step, dforward * step)
        self.request_render()

    def fit(self, render_now: bool = True) -> None:
        if self.scene is None:
            return
        self.cam.yaw, self.cam.pitch = 35.0, 30.0
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w > 1 and h > 1:
            self._fitted = True            # otherwise: window not mapped yet, redo on resize
        self.cam.fit(self.scene.dimensions, max(w, 200), max(h, 200))
        if render_now:
            self.request_render()

    def on_resize(self, _event: tk.Event) -> None:
        if self.scene is not None and not self._fitted:
            self.fit(render_now=False)
        self.request_render()

    def on_key(self, event: tk.Event) -> None:
        key = (event.keysym or "").lower()
        if key in ("1", "2", "3", "4", "5", "6") and self.scene is not None:
            n = int(key) - 1
            if n < len(self.scene.views):
                self.view = self.scene.views[n]
                self.view_var.set(self.view)
                self.rebuild()
        elif key == "w":
            self.move(0, 0, 1)
        elif key == "s":
            self.move(0, 0, -1)
        elif key == "a":
            self.move(-1, 0, 0)
        elif key == "d":
            self.move(1, 0, 0)
        elif key == "r":
            self.move(0, 1, 0)
        elif key == "f":
            self.move(0, -1, 0)
        elif key == "l":
            self.shaded.set(not self.shaded.get())
            self.on_shading()
        elif key == "p":
            self.perspective.set(not self.perspective.get())
            self.toggle_perspective()
        elif key == "q":
            self.quality_var.set("low" if self.quality_var.get() == "high" else "high")
            self.on_quality()
        elif key in ("bracketleft", "next") and self.scene is not None:     # [ or PageDown
            cur = self.y_clip if self.y_clip is not None else self.scene.dimensions[1] - 1
            self.set_clip(cur - 1)
        elif key in ("bracketright", "prior") and self.scene is not None:   # ] or PageUp
            cur = self.y_clip if self.y_clip is not None else self.scene.dimensions[1] - 1
            self.set_clip(cur + 1)
        elif key == "o":
            self.open_dialog()
        elif key == "h":
            self.show_help()

    # ---------------------------------------------------------------- mouse
    def on_press(self, event: tk.Event) -> None:
        self._drag = (event.num, event.x, event.y)
        self.canvas.focus_set()

    def on_drag(self, event: tk.Event) -> None:
        if self._drag is None:
            return
        button, x, y = self._drag
        dx, dy = event.x - x, event.y - y
        self._drag = (button, event.x, event.y)
        s = self.settings
        shift = bool(event.state & 0x0001)
        rotate_button = 3 if s["swap_buttons"] else 1
        if button == rotate_button and not shift:
            speed = ROTATE_SPEEDS[s["rotate_speed"]]
            self.cam.orbit(dx * speed * (-1 if s["invert_rotate_x"] else 1),
                           dy * speed * (-1 if s["invert_rotate_y"] else 1))
        else:
            self.cam.pan_pixels(dx * (-1 if s["invert_pan_x"] else 1),
                                dy * (-1 if s["invert_pan_y"] else 1))
        self.request_render()

    def on_release(self, _event: tk.Event) -> None:
        self._drag = None

    def on_wheel(self, event: tk.Event, direction: int | None = None) -> None:
        if direction is None:
            direction = 1 if event.delta > 0 else -1
        if self.settings["invert_zoom"]:
            direction = -direction
        self.zoom(ZOOM_STEP if direction > 0 else 1 / ZOOM_STEP, at=(event.x, event.y))

    # ------------------------------------------------------------ rendering
    def rebuild(self, delay: int = 60) -> None:
        """Schedule a mesh rebuild (after a view / cut / shading / quality change).

        Rebuilds are debounced: holding the cut key or dragging the slider
        fires many changes per second, but only the last state matters.
        """
        if self.scene is None:
            return
        if self._pending_rebuild is not None:
            self.root.after_cancel(self._pending_rebuild)
        self._pending_rebuild = self.root.after(delay, self._rebuild_now)

    def _rebuild_now(self) -> None:
        self._pending_rebuild = None
        if self.scene is None:
            return
        self.set_status(f"Building {self.view} mesh ...")
        self.root.update_idletasks()
        t = time.perf_counter()
        self.mesh = self.scene.build_mesh(self.view, self.y_clip, self.shaded.get(), lod=self.lod)
        self.build_time = time.perf_counter() - t
        if self._legend_view != self.view:
            self._update_legend()
        self._update_info()
        self.request_render()

    def request_render(self) -> None:
        """Coalesce redraw requests: at most one pending at a time, drawn
        as soon as the event loop is idle. Input events that arrive while a
        frame is being drawn are applied before the next frame, so the frame
        rate adapts to the machine automatically."""
        if self._pending is None:
            self._pending = self.root.after_idle(self._render_pending)

    def _render_pending(self) -> None:
        self._pending = None
        self.draw()

    def draw(self) -> int:
        """Render the current mesh completely and show it; returns the
        number of polygons drawn. Tk repaints only when the event loop is
        idle, so the screen never shows a half-updated frame."""
        if self.mesh is None:
            self.pool.reset()
            return 0
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1 or height <= 1:                 # not mapped yet: use the requested size
            width, height = canvas.winfo_reqwidth(), canvas.winfo_reqheight()
        t = time.perf_counter()
        polys = render(self.mesh, self.cam, width, height)
        self.pool.draw(polys)
        self.last_frame = time.perf_counter() - t
        self.last_polys = len(polys)
        self._update_status()
        return len(polys)

    # --------------------------------------------------------------- labels
    def _update_legend(self) -> None:
        for child in self.legend.winfo_children():
            child.destroy()
        if self.mesh is None:
            return
        self._legend_view = self.view
        for mat in self.mesh.materials:
            row = ttk.Frame(self.legend)
            row.pack(anchor=tk.W, fill=tk.X)
            tk.Label(row, bg=mat.color, width=2, relief=tk.SOLID, bd=1).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Label(row, text=mat.name).pack(side=tk.LEFT)

    def _update_info(self) -> None:
        X, Y, Z = self.scene.dimensions
        clip = "none" if self.y_clip is None else f"y <= {self.y_clip}"
        lod = self.mesh.scale
        quality = "high" if lod == 1 else f"low ({lod}x{lod}x{lod} blocks)"
        self.info.configure(text=(
            f"{self.scene.title}\n{X} x {Y} x {Z} cells\n"
            f"view: {self.view}\ncut: {clip}\nquality: {quality}\n"
            f"drawn cells: {self.mesh.cell_count:,}\nstrips: {self.mesh.strip_count:,}\n"
            f"faces: {self.mesh.face_count:,}\nmesh built in {self.build_time:.2f} s"))

    def _update_status(self) -> None:
        c = self.cam
        mode = "perspective" if c.perspective else "orthographic"
        ms = self.last_frame * 1000
        fps = f"{1 / self.last_frame:.0f} fps" if self.last_frame > 0 else ""
        self.set_status(
            f"yaw {c.yaw:6.1f}  pitch {c.pitch:5.1f}  zoom {c.zoom:5.2f} px/cell  "
            f"target ({c.target[0]:.0f}, {c.target[1]:.0f}, {c.target[2]:.0f})  {mode}  |  "
            f"{self.last_polys:,} polygons in {ms:.0f} ms ({fps})  |  F1: help")

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def show_help(self) -> None:
        """Scrollable help window (a message box gets cut off on small screens)."""
        win = tk.Toplevel(self.root)
        win.title("World viewer - help")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        win.geometry(f"{min(640, sw - 40)}x{min(520, sh - 80)}")
        text = tk.Text(win, wrap=tk.WORD, padx=8, pady=8)
        bar = ttk.Scrollbar(win, command=text.yview)
        text.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        text.insert("1.0", HELP_TEXT)
        text.configure(state=tk.DISABLED)
        win.bind("<Escape>", lambda e: win.destroy())
        text.focus_set()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="3-D viewer for saved worlds.")
    p.add_argument("file", nargs="?", help="world file to open (JSON)")
    p.add_argument("--view", choices=VIEWS, default="composite", help="initial channel")
    p.add_argument("--quality", choices=QUALITIES, default=None,
                   help="visual quality (default: the saved setting, initially high)")
    args = p.parse_args(argv)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a window ({exc}); is a display available?", file=sys.stderr)
        return 1
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(1200, sw - 80)}x{min(800, sh - 120)}")
    root.minsize(640, 420)
    ViewerApp(root, args.file, args.view, args.quality)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
