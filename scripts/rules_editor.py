#!/usr/bin/env python3
"""Rule-set editor: create and edit world generation rule files (tkinter).

    python scripts/rules_editor.py [RULES.json]
    ./rules_editor.sh [RULES.json]            (Windows: rules_editor.bat)

Every feature of a rule set can be edited: general settings and dimensions,
terrain, caves, and the lists of depth types, liquids, ores and structures
(add, remove, reorder, duplicate). The forms are generated from
``world_generator/rules_schema.py``, so new rule features only need a schema
entry. The document is validated by the rule parser after every change
("Problems" tab and status bar), a text preview of a small generated world
is one key press away (F5), "Open in 3-D viewer" generates a world with the
current rules and shows it in scripts/world_viewer.py, and a structure's
"Edit in 3-D editor" button opens or creates the structure file in the
viewer with this rule set's materials.

Keys: Ctrl+N new, Ctrl+O open, Ctrl+S save, Ctrl+Shift+S save as,
Ctrl+Z undo, Ctrl+Y redo, F5 preview, Ctrl+Q quit.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from world_generator import rules_schema as schema
from world_generator import views
from world_generator.rules import RulesError, builtin_rules, parse_rules
from world_generator.world import World

HELP_TEXT = """A rule set describes how worlds are generated.

General / Dimensions: the name and the default size (the viewer and the
command line can still choose another size; the height must be larger than
the terrain base height).

Terrain: the surface heightmap. 'noise' gives hills whose height varies by
+/- amplitude around the base height; 'flat' gives a plane at base height.

Caves: the 3-D noise used to hollow out every depth type that has a cave
density > 0.

Depth types: the layers below the surface, by depth (0 = the surface cell).
Bands must be contiguous from 0 and the last band must be open ('to' empty).
'Fix bands' repairs the starts automatically.

Liquids: sea (fills air up to a level), flood (fills voids up to a level),
pools (collect on cave floors in the listed depth types), pockets (blobs
encased in rock in the listed depth types).

Ores: veins in the listed depth types with a per-cell chance. The chances
of all ores sharing a depth type must add up to at most 1.

Structures: predefined groups of cells from structure files (built-in
names such as 'hut', or files relative to this rule file), placed on the
surface, inside rock or on cave floors. Materials marked 'structure-only'
(depth types, ores) or liquids with placement 'none' exist for structures.

Characters must be unique within the rule set (text renderings); colours
are used by the 3-D viewer. See the README section 'Rule files' for every
key."""

PREVIEW_MAX = 40   # preview worlds are capped to this size along x and z


class Tooltip:
    def __init__(self, widget, text: str):
        self.widget, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _e=None):
        if self.tip or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify=tk.LEFT, bg="#ffffe0", relief=tk.SOLID, bd=1,
                 wraplength=420, padx=6, pady=3).pack()

    def hide(self, _e=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class RulesEditor:
    def __init__(self, root: tk.Tk, path: str | None = None):
        self.root = root
        self.doc: dict = schema.new_document()
        self.path: str | None = None
        self.modified = False
        self._validate_job: str | None = None
        self._form_widgets: list = []
        self.selected: str = "general"
        self._undo: list[dict] = []          # document snapshots (deep copies), oldest first
        self._redo: list[dict] = []
        self._snapshot_job: str | None = None
        self._build_ui()
        self._bind_keys()
        if path:
            self.open_file(path)
        else:
            self.refresh_all()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(150, self._initial_sashes)

    def _initial_sashes(self) -> None:
        """Give the form most of the width and the upper half most of the height."""
        try:
            self.upper.sashpos(0, min(260, self.root.winfo_width() // 3))
            self.outer.sashpos(0, int(self.root.winfo_height() * 0.6))
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = self.root
        root.title("World Generator - rule-set editor")
        menubar = tk.Menu(root)
        fm = tk.Menu(menubar, tearoff=False)
        fm.add_command(label="New", accelerator="Ctrl+N", command=self.new_file)
        sub = tk.Menu(fm, tearoff=False)
        for name in builtin_rules():
            sub.add_command(label=name, command=lambda n=name: self.new_from_builtin(n))
        fm.add_cascade(label="New from built-in", menu=sub)
        fm.add_command(label="Open...", accelerator="Ctrl+O", command=self.open_dialog)
        fm.add_separator()
        fm.add_command(label="Save", accelerator="Ctrl+S", command=self.save)
        fm.add_command(label="Save as...", accelerator="Ctrl+Shift+S", command=self.save_as)
        fm.add_separator()
        fm.add_command(label="Quit", accelerator="Ctrl+Q", command=self.quit)
        menubar.add_cascade(label="File", menu=fm)
        em = tk.Menu(menubar, tearoff=False)
        em.add_command(label="Undo", accelerator="Ctrl+Z", command=self.undo)
        em.add_command(label="Redo", accelerator="Ctrl+Y", command=self.redo)
        menubar.add_cascade(label="Edit", menu=em)
        pm = tk.Menu(menubar, tearoff=False)
        pm.add_command(label="Generate text preview", accelerator="F5", command=self.preview)
        pm.add_command(label="Open in 3-D viewer", command=self.open_in_viewer)
        menubar.add_cascade(label="Preview", menu=pm)
        hm = tk.Menu(menubar, tearoff=False)
        hm.add_command(label="About rule sets", command=lambda: self.show_text_window("Rule sets", HELP_TEXT))
        menubar.add_cascade(label="Help", menu=hm)
        root.config(menu=menubar)

        self.status = ttk.Label(root, text="", anchor=tk.W, padding=(6, 3))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

        outer = self.outer = ttk.PanedWindow(root, orient=tk.VERTICAL)
        outer.pack(fill=tk.BOTH, expand=True)
        upper = self.upper = ttk.PanedWindow(outer, orient=tk.HORIZONTAL)
        outer.add(upper, weight=3)

        # left: tree + list buttons
        left = ttk.Frame(upper, padding=4)
        upper.add(left, weight=1)
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse")
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        btns = ttk.Frame(left)
        btns.pack(fill=tk.X, pady=(4, 0))
        for text, cmd in (("Add", self.list_add), ("Remove", self.list_remove), ("Up", lambda: self.list_move(-1)),
                          ("Down", lambda: self.list_move(1)), ("Duplicate", self.list_duplicate)):
            ttk.Button(btns, text=text, command=cmd, width=9).pack(side=tk.LEFT, padx=1, pady=1)
        ttk.Button(left, text="Fix depth bands (make contiguous)", command=self.fix_bands).pack(fill=tk.X, pady=(4, 0))

        # right: scrollable form
        right = ttk.Frame(upper, padding=4)
        upper.add(right, weight=3)
        self.form_canvas = tk.Canvas(right, highlightthickness=0)
        ybar = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self.form_canvas.yview)
        xbar = ttk.Scrollbar(right, orient=tk.HORIZONTAL, command=self.form_canvas.xview)
        self.form_canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        ybar.pack(side=tk.RIGHT, fill=tk.Y)
        xbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.form_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.form = ttk.Frame(self.form_canvas, padding=6)
        self.form_window = self.form_canvas.create_window((0, 0), window=self.form, anchor=tk.NW)
        self.form.bind("<Configure>", lambda e: self._fit_form())
        self.form_canvas.bind("<Configure>", lambda e: self._fit_form())
        self.form_canvas.bind("<Enter>", lambda e: self.form_canvas.bind_all("<MouseWheel>", self._wheel))
        self.form_canvas.bind("<Leave>", lambda e: self.form_canvas.unbind_all("<MouseWheel>"))

        # bottom: notebook
        self.notebook = ttk.Notebook(outer)
        outer.add(self.notebook, weight=2)
        self.problems = self._text_tab("Problems")
        preview_frame = ttk.Frame(self.notebook)
        self.notebook.add(preview_frame, text="Preview")
        top = ttk.Frame(preview_frame)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Seed:").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar(value="1")
        ttk.Entry(top, textvariable=self.seed_var, width=10).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(top, text="Channel:").pack(side=tk.LEFT)
        self.preview_channel = tk.StringVar(value="composite")
        ttk.Combobox(top, textvariable=self.preview_channel, values=list(views.CHANNEL_VIEWS), state="readonly",
                     width=10).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Button(top, text="Generate text preview (F5)", command=self.preview).pack(side=tk.LEFT)
        ttk.Button(top, text="Open in 3-D viewer", command=self.open_in_viewer).pack(side=tk.LEFT, padx=6)
        body = ttk.Frame(preview_frame)
        body.pack(fill=tk.BOTH, expand=True)
        self.preview_text = self._scrolled_text(body, wrap=tk.NONE, height=12)
        self.json_text = self._text_tab("JSON", wrap=tk.NONE)

    def _fit_form(self) -> None:
        """The form is as wide as the canvas, or wider when its contents need
        it (then the horizontal scrollbar takes over)."""
        width = max(self.form_canvas.winfo_width(), self.form.winfo_reqwidth())
        self.form_canvas.itemconfigure(self.form_window, width=width)
        self.form_canvas.configure(scrollregion=self.form_canvas.bbox("all"))

    def _wheel(self, event) -> None:
        self.form_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _text_tab(self, title: str, wrap=tk.WORD) -> tk.Text:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        return self._scrolled_text(frame, wrap)

    @staticmethod
    def _scrolled_text(frame, wrap=tk.WORD, height: int = 8) -> tk.Text:
        text = tk.Text(frame, wrap=wrap, height=height, font=("Courier", 9))
        ybar = ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=ybar.set)
        ybar.pack(side=tk.RIGHT, fill=tk.Y)
        if wrap == tk.NONE:
            xbar = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=text.xview)
            text.configure(xscrollcommand=xbar.set)
            xbar.pack(side=tk.BOTTOM, fill=tk.X)
        text.pack(fill=tk.BOTH, expand=True)
        return text

    def _bind_keys(self) -> None:
        r = self.root
        r.bind("<Control-n>", lambda e: self.new_file())
        r.bind("<Control-o>", lambda e: self.open_dialog())
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Control-S>", lambda e: self.save_as())
        r.bind("<Control-q>", lambda e: self.quit())
        r.bind("<F5>", lambda e: self.preview())
        r.bind("<Control-z>", self._key_undo)
        r.bind("<Control-y>", self._key_redo)

    # ----------------------------------------------------------------- tree
    def refresh_tree(self) -> None:
        tree = self.tree
        tree.delete(*tree.get_children())
        for key, label in (("general", "General"), ("dimensions", "Dimensions"), ("terrain", "Terrain"),
                           ("caves", "Caves")):
            tree.insert("", tk.END, iid=key, text=label)
        for spec in schema.LISTS:
            items = self.doc.get(spec.key, [])
            node = tree.insert("", tk.END, iid=spec.key, text=f"{spec.label} ({len(items)})", open=True)
            for n, item in enumerate(items):
                tree.insert(node, tk.END, iid=f"{spec.key}:{n}", text=f"  {item.get('name', '?')}")
        if tree.exists(self.selected):
            tree.selection_set(self.selected)
            tree.see(self.selected)
        else:
            self.selected = "general"
            tree.selection_set("general")

    def on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel:
            self.selected = sel[0]
            self.build_form()

    def current_list(self) -> tuple[schema.ListSpec | None, int | None]:
        key, _, index = self.selected.partition(":")
        for spec in schema.LISTS:
            if spec.key == key:
                return spec, (int(index) if index else None)
        return None, None

    # ----------------------------------------------------------------- form
    def build_form(self) -> None:
        for w in self.form.winfo_children():
            w.destroy()
        self._form_widgets = []
        spec, index = self.current_list()
        if spec is None:
            section = self.selected
            title = {"general": "General", "dimensions": "Default dimensions", "terrain": "Terrain (surface)",
                     "caves": "Caves (3-D noise shared by all cavern bands)"}[section]
            obj = self.doc if section == "general" else self.doc.setdefault(section, {})
            self._form_title(title)
            self._rows(schema.SECTIONS[section], obj)
            if section == "dimensions":
                ttk.Label(self.form, foreground="#555",
                          text="Tip: the height must be larger than the terrain base height.").grid(
                    column=0, columnspan=3, sticky=tk.W, pady=(8, 0))
        elif index is None:
            self._form_title(spec.label)
            ttk.Label(self.form, text=f"{len(self.doc.get(spec.key, []))} {spec.label.lower()}. "
                                      f"Select one in the tree or press Add.").grid(column=0, sticky=tk.W)
            if spec.key == "depth_types":
                ttk.Label(self.form, foreground="#555", wraplength=520, justify=tk.LEFT, text=(
                    "Bands are depth ranges below the surface (0 = surface cell). They must be contiguous "
                    "from 0 and the last one open-ended. Use 'Fix depth bands' after reordering.")).grid(
                    column=0, columnspan=3, sticky=tk.W, pady=(8, 0))
        else:
            item = self.doc[spec.key][index]
            self._form_title(f"{spec.item_label.capitalize()} {index + 1}: {item.get('name', '')}")
            self._rows(spec.fields, item, item_spec=spec)
        self.form.columnconfigure(1, weight=1, minsize=280)
        self.form.columnconfigure(2, weight=1)

    def _form_title(self, text: str) -> None:
        ttk.Label(self.form, text=text, font=("TkDefaultFont", 11, "bold")).grid(
            column=0, columnspan=3, sticky=tk.W, pady=(0, 8))

    def _rows(self, fields: tuple[schema.Field, ...], obj: dict, item_spec=None) -> None:
        for f in fields:
            if item_spec is not None and not schema.field_applies(f, obj):
                continue
            row = self.form.grid_size()[1]
            ttk.Label(self.form, text=f.label + (" *" if f.required else "")).grid(
                row=row, column=0, sticky=tk.NW, padx=(0, 8), pady=2)
            widget = self._widget(f, obj, item_spec)
            widget.grid(row=row, column=1, sticky=tk.EW, pady=2)
            ttk.Label(self.form, text=f.help, foreground="#555", wraplength=300, justify=tk.LEFT).grid(
                row=row, column=2, sticky=tk.W, padx=(8, 0), pady=2)

    def _widget(self, f: schema.Field, obj: dict, item_spec) -> tk.Widget:
        value = obj.get(f.key, f.default)
        if f.kind in ("str", "int", "float", "char", "int_or_null"):
            var = tk.StringVar(value="" if value is None else str(value))
            entry = ttk.Entry(self.form, textvariable=var, width=8 if f.kind != "str" else 30)

            def write(*_a, f=f, var=var, obj=obj, entry=entry):
                text = var.get()
                ok, parsed = self._parse_scalar(f, text)
                entry.configure(foreground="black" if ok else "red")
                if ok:
                    if f.required or parsed is not None and parsed != "":
                        obj[f.key] = parsed
                    else:
                        obj.pop(f.key, None)
                    self.changed(name_changed=(f.key == "name"))
            var.trace_add("write", write)
            return entry
        if f.kind == "text":
            text = tk.Text(self.form, height=3, width=40, wrap=tk.WORD)
            text.insert("1.0", str(value or ""))

            def write_text(_e=None, f=f, text=text, obj=obj):
                obj[f.key] = text.get("1.0", "end-1c")
                self.changed()
            text.bind("<KeyRelease>", write_text)
            return text
        if f.kind == "choice":
            var = tk.StringVar(value=str(value))
            box = ttk.Combobox(self.form, textvariable=var, values=list(f.choices), state="readonly", width=12)

            def choose(_e=None, f=f, var=var, obj=obj):
                obj[f.key] = var.get()
                self.changed()
                self.build_form()            # fields that apply may have changed
            box.bind("<<ComboboxSelected>>", choose)
            return box
        if f.kind == "color":
            frame = ttk.Frame(self.form)
            var = tk.StringVar(value=str(value or ""))
            entry = ttk.Entry(frame, textvariable=var, width=9)
            entry.pack(side=tk.LEFT)
            swatch = tk.Label(frame, width=3, relief=tk.SOLID, bd=1, bg=value if value else "#ffffff")
            swatch.pack(side=tk.LEFT, padx=4)

            def write_color(*_a, f=f, var=var, obj=obj, swatch=swatch, entry=entry):
                text = var.get().strip().lower()
                ok = text == "" or (len(text) == 7 and text[0] == "#" and all(c in "0123456789abcdef" for c in text[1:]))
                entry.configure(foreground="black" if ok else "red")
                if ok:
                    if text:
                        obj[f.key] = text
                        swatch.configure(bg=text)
                    else:
                        obj.pop(f.key, None)
                        swatch.configure(bg="#ffffff")
                    self.changed()
            var.trace_add("write", write_color)

            def pick(var=var):
                chosen = colorchooser.askcolor(color=var.get() or None, parent=self.root)
                if chosen and chosen[1]:
                    var.set(chosen[1])
            ttk.Button(frame, text="Pick...", command=pick, width=7).pack(side=tk.LEFT)
            return frame
        if f.kind == "depth_range":
            frame = ttk.Frame(self.form)
            rng = value if isinstance(value, list) and len(value) == 2 else [None, None]
            lo_var = tk.StringVar(value="" if rng[0] is None else str(rng[0]))
            hi_var = tk.StringVar(value="" if rng[1] is None else str(rng[1]))
            ttk.Label(frame, text="from").pack(side=tk.LEFT)
            lo_e = ttk.Entry(frame, textvariable=lo_var, width=6)
            lo_e.pack(side=tk.LEFT, padx=(2, 8))
            ttk.Label(frame, text="to").pack(side=tk.LEFT)
            hi_e = ttk.Entry(frame, textvariable=hi_var, width=6)
            hi_e.pack(side=tk.LEFT, padx=2)
            ttk.Label(frame, text="(empty = open)").pack(side=tk.LEFT, padx=(4, 0))

            def write_range(*_a, f=f, obj=obj):
                vals = []
                ok = True
                for var, entry in ((lo_var, lo_e), (hi_var, hi_e)):
                    t = var.get().strip()
                    if t == "":
                        vals.append(None)
                        entry.configure(foreground="black")
                    elif t.isdigit():
                        vals.append(int(t))
                        entry.configure(foreground="black")
                    else:
                        ok = False
                        entry.configure(foreground="red")
                if ok:
                    if vals == [None, None] and not f.required:
                        obj.pop(f.key, None)
                    else:
                        obj[f.key] = vals
                    self.changed()
            lo_var.trace_add("write", write_range)
            hi_var.trace_add("write", write_range)
            return frame
        if f.kind == "bool":
            var = tk.BooleanVar(value=bool(value))

            def toggle_bool(f=f, var=var, obj=obj):
                obj[f.key] = bool(var.get())
                self.changed()
                self.build_form()            # fields hidden by not_when may have changed
            return ttk.Checkbutton(self.form, variable=var, command=toggle_bool)
        if f.kind == "file":
            frame = ttk.Frame(self.form)
            var = tk.StringVar(value=str(value or ""))
            entry = ttk.Entry(frame, textvariable=var, width=28)
            entry.pack(side=tk.LEFT)

            def write_file(*_a, f=f, var=var, obj=obj):
                obj[f.key] = var.get().strip()
                self.changed()
            var.trace_add("write", write_file)

            def browse(var=var):
                chosen = filedialog.askopenfilename(title="Choose a structure file", parent=self.root,
                                                    filetypes=[("Structure files", "*.json"), ("All files", "*")])
                if chosen:
                    var.set(self._relative_path(chosen))
            ttk.Button(frame, text="Browse...", command=browse, width=9).pack(side=tk.LEFT, padx=(4, 0))
            ttk.Button(frame, text="Edit in 3-D editor", command=lambda var=var, obj=obj: self.edit_structure(var, obj),
                       width=17).pack(side=tk.LEFT, padx=(4, 0))
            return frame
        if f.kind == "name_list":
            frame = ttk.Frame(self.form)
            names = [dt.get("name", "") for dt in self.doc.get("depth_types", [])]
            chosen = set(value or [])
            if not names:
                ttk.Label(frame, text="(define depth types first)").pack(anchor=tk.W)
            vars_ = {}
            for n, name in enumerate(names):
                v = tk.BooleanVar(value=name in chosen)
                vars_[name] = v

                def toggle(f=f, obj=obj, vars_=vars_):
                    obj[f.key] = [nm for nm, var in vars_.items() if var.get()]
                    self.changed()
                ttk.Checkbutton(frame, text=name, variable=v, command=toggle).grid(
                    row=n // 3, column=n % 3, sticky=tk.W, padx=(0, 10))
            return frame
        raise ValueError(f"unknown field kind {f.kind}")

    def _relative_path(self, path: str) -> str:
        """Paths inside the rule file's directory are stored relative to it."""
        if self.path:
            try:
                return str(Path(path).resolve().relative_to(Path(self.path).resolve().parent))
            except ValueError:
                pass
        return path

    def edit_structure(self, var: tk.StringVar, item: dict) -> None:
        """Open (or create) the item's structure file in the 3-D editor with
        this rule set's materials."""
        from world_generator.structures import StructureError, resolve_structure_path

        spec = var.get().strip()
        base_dir = Path(self.path).parent if self.path else Path.cwd()
        if not spec:
            name = item.get("name", "structure") or "structure"
            spec = str(Path("structures") / f"{name}.json")
            var.set(spec)
        try:
            target = resolve_structure_path(spec, base_dir)      # existing file or built-in name
        except StructureError:
            target = Path(spec) if Path(spec).is_absolute() else base_dir / spec   # to be created
        folder = Path(tempfile.gettempdir())
        rules_path = folder / f"rules_editor_{os.getpid()}.json"
        schema.save_document(self.doc, str(rules_path), base_dir=str(Path(self.path).parent) if self.path else None,
                             inline_structures=True, skip_missing_structures=True)
        viewer = REPO_ROOT / "scripts" / "world_viewer.py"
        try:
            subprocess.Popen([sys.executable, str(viewer), "--structure", str(target), "--rules", str(rules_path)],
                             cwd=str(Path(self.path).parent if self.path else Path.cwd()))
        except OSError as exc:
            messagebox.showerror("3-D editor", str(exc), parent=self.root)
            return
        self.set_status(f"Started the 3-D editor for {target} (save it there, then re-validate here)")

    @staticmethod
    def _parse_scalar(f: schema.Field, text: str):
        """(ok, value) for a scalar field's text; value None means 'unset'."""
        text = text.strip()
        if f.kind == "str":
            return True, text
        if f.kind == "char":
            return (len(text) == 1 and not text.isspace()) or (text == "" and not f.required), (text or None)
        if text == "":
            return (not f.required), None
        try:
            value = int(text) if f.kind in ("int", "int_or_null") else float(text)
        except ValueError:
            return False, None
        if f.lo is not None and value < f.lo:
            return False, None
        if f.hi is not None and value > f.hi:
            return False, None
        return True, value

    # ------------------------------------------------------------- list ops
    def list_add(self) -> None:
        spec, _index = self.current_list()
        if spec is None:
            messagebox.showinfo("Add", "Select 'Depth types', 'Liquids' or 'Ores' in the tree first.")
            return
        items = self.doc.setdefault(spec.key, [])
        item = copy.deepcopy(spec.template)
        if "char" in item:
            item["char"] = self._free_char(item["char"])
        used = {i.get("name") for i in items}
        base = item["name"]
        n = 2
        while item["name"] in used:
            item["name"] = f"{base}{n}"
            n += 1
        if spec.key == "depth_types" and items:
            prev = items[-1].get("depth", [0, 0])
            start = (prev[1] + 1) if prev[1] is not None else prev[0] + 1
            items[-1]["depth"] = [prev[0], start - 1]
            item["depth"] = [start, None]
        items.append(item)
        self.selected = f"{spec.key}:{len(items) - 1}"
        self.changed(structure=True)

    def list_remove(self) -> None:
        spec, index = self.current_list()
        if spec is None or index is None:
            return
        items = self.doc[spec.key]
        del items[index]
        if spec.key == "depth_types" and items:
            schema.make_bands_contiguous(items)
        self.selected = f"{spec.key}:{min(index, len(items) - 1)}" if items else spec.key
        self.changed(structure=True)

    def list_move(self, delta: int) -> None:
        spec, index = self.current_list()
        if spec is None or index is None:
            return
        items = self.doc[spec.key]
        j = index + delta
        if 0 <= j < len(items):
            items[index], items[j] = items[j], items[index]
            self.selected = f"{spec.key}:{j}"
            self.changed(structure=True)

    def list_duplicate(self) -> None:
        spec, index = self.current_list()
        if spec is None or index is None:
            return
        items = self.doc[spec.key]
        item = copy.deepcopy(items[index])
        item["name"] = f"{item.get('name', 'item')}_copy"
        item.pop("id", None)
        if "char" in item:
            item["char"] = self._free_char(item["char"])
        items.insert(index + 1, item)
        self.selected = f"{spec.key}:{index + 1}"
        self.changed(structure=True)

    def _free_char(self, current: str) -> str:
        used = {self.doc.get("caves", {}).get("char", ".")}
        for spec in schema.LISTS:
            used |= {i.get("char") for i in self.doc.get(spec.key, [])}
        for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!$%&*+-/=?@^_|":
            if c not in used:
                return c
        return current

    def fix_bands(self) -> None:
        schema.make_bands_contiguous(self.doc.get("depth_types", []))
        self.changed(structure=True)

    # ---------------------------------------------------------- undo / redo
    def _key_undo(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return None                       # let the widget handle its own undo / typing
        self.undo()
        return "break"

    def _key_redo(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return None
        self.redo()
        return "break"

    def _schedule_snapshot(self) -> None:
        """Record the state *before* a burst of edits (debounced so typing a
        number is one undo step)."""
        if self._snapshot_job is None:
            self._pending_snapshot = copy.deepcopy(self._last_committed) if hasattr(self, "_last_committed") else None
            self._snapshot_job = self.root.after(600, self._commit_snapshot)

    def _commit_snapshot(self) -> None:
        self._snapshot_job = None
        before = getattr(self, "_pending_snapshot", None)
        if before is not None and before != self.doc:
            self._undo.append(before)
            del self._undo[:-50]
            self._redo.clear()
        self._last_committed = copy.deepcopy(self.doc)

    def undo(self) -> None:
        if self._snapshot_job is not None:
            self.root.after_cancel(self._snapshot_job)
            self._commit_snapshot()
        if not self._undo:
            self.set_status("Nothing to undo.")
            return
        self._redo.append(copy.deepcopy(self.doc))
        self.doc = self._undo.pop()
        self._last_committed = copy.deepcopy(self.doc)
        self.modified = True
        self.refresh_all()

    def redo(self) -> None:
        if not self._redo:
            self.set_status("Nothing to redo.")
            return
        self._undo.append(copy.deepcopy(self.doc))
        self.doc = self._redo.pop()
        self._last_committed = copy.deepcopy(self.doc)
        self.modified = True
        self.refresh_all()

    # ------------------------------------------------------------ document
    def changed(self, structure: bool = False, name_changed: bool = False) -> None:
        self.modified = True
        self._schedule_snapshot()
        if structure:
            self.refresh_tree()
            self.build_form()
        elif name_changed:
            spec, index = self.current_list()
            if spec is not None and index is not None:
                self.tree.item(self.selected, text=f"  {self.doc[spec.key][index].get('name', '?')}")
        self.schedule_validation()
        self.update_title()

    def schedule_validation(self) -> None:
        if self._validate_job is not None:
            self.root.after_cancel(self._validate_job)
        self._validate_job = self.root.after(250, self.validate)

    def validate(self) -> str | None:
        self._validate_job = None
        error = schema.validate_document(self.doc, str(Path(self.path).parent) if self.path else None)
        self.problems.configure(state=tk.NORMAL)
        self.problems.delete("1.0", tk.END)
        self.problems.insert("1.0", error or "No problems: the rule set is valid.")
        self.problems.configure(state=tk.DISABLED)
        self.json_text.configure(state=tk.NORMAL)
        self.json_text.delete("1.0", tk.END)
        self.json_text.insert("1.0", json.dumps(schema.clean_document(self.doc), indent=2))
        self.json_text.configure(state=tk.DISABLED)
        self.set_status(("INVALID: " + error) if error else "Valid rule set.")
        return error

    def refresh_all(self) -> None:
        if not hasattr(self, "_last_committed"):
            self._last_committed = copy.deepcopy(self.doc)
        self.refresh_tree()
        self.build_form()
        self.validate()
        self.update_title()

    def _reset_history(self) -> None:
        if self._snapshot_job is not None:
            self.root.after_cancel(self._snapshot_job)
            self._snapshot_job = None
        self._pending_snapshot = None
        self._undo, self._redo = [], []
        self._last_committed = copy.deepcopy(self.doc)

    def update_title(self) -> None:
        name = Path(self.path).name if self.path else "untitled"
        self.root.title(f"World Generator - rule-set editor - {name}{' *' if self.modified else ''}")

    def set_status(self, text: str) -> None:
        self.status.configure(text=text, foreground="#a00000" if text.startswith("INVALID") else "black")

    # ------------------------------------------------------------------ file
    def confirm_discard(self) -> bool:
        if not self.modified:
            return True
        answer = messagebox.askyesnocancel("Unsaved changes", "Save the current rule set first?", parent=self.root)
        if answer is None:
            return False
        if answer:
            return self.save()
        return True

    def new_file(self) -> None:
        if not self.confirm_discard():
            return
        self.doc, self.path, self.modified, self.selected = schema.new_document(), None, False, "general"
        self._reset_history()
        self.refresh_all()

    def new_from_builtin(self, name: str) -> None:
        if not self.confirm_discard():
            return
        self.doc, self.path, self.modified, self.selected = schema.document_from_builtin(name), None, True, "general"
        self._reset_history()
        self.refresh_all()

    def open_dialog(self) -> None:
        if not self.confirm_discard():
            return
        path = filedialog.askopenfilename(title="Open rule file", parent=self.root,
                                          filetypes=[("Rule files", "*.json"), ("All files", "*")])
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        try:
            doc = schema.load_document(path)
        except (OSError, ValueError, RulesError) as exc:
            messagebox.showerror("Open", f"Cannot open {path}:\n{exc}", parent=self.root)
            return
        self.doc, self.path, self.modified, self.selected = doc, path, False, "general"
        self._reset_history()
        self.refresh_all()
        error = self.validate()
        if error:
            self.set_status(f"Opened with problems: {error}")

    def save(self) -> bool:
        if not self.path:
            return self.save_as()
        return self._write(self.path)

    def save_as(self) -> bool:
        path = filedialog.asksaveasfilename(title="Save rule file", parent=self.root, defaultextension=".json",
                                            initialfile=f"{self.doc.get('name', 'rules') or 'rules'}.json",
                                            filetypes=[("Rule files", "*.json")])
        if not path:
            return False
        return self._write(path)

    def _write(self, path: str) -> bool:
        error = schema.validate_document(self.doc, str(Path(path).parent))
        if error and not messagebox.askyesno("Save", f"The rule set is not valid:\n{error}\n\nSave anyway?",
                                             parent=self.root):
            return False
        try:
            schema.save_document(self.doc, path)
        except OSError as exc:
            messagebox.showerror("Save", str(exc), parent=self.root)
            return False
        self.path, self.modified = path, False
        self.update_title()
        self.set_status(f"Saved {path}")
        return True

    def quit(self) -> None:
        if self.confirm_discard():
            self.root.destroy()

    # --------------------------------------------------------------- preview
    def preview(self) -> None:
        error = schema.validate_document(self.doc, str(Path(self.path).parent) if self.path else None)
        self.notebook.select(1)
        if error:
            self._set_preview(f"Cannot preview: {error}")
            return
        try:
            seed = int(self.seed_var.get() or 1)
        except ValueError:
            seed = 1
        rules = parse_rules(schema.clean_document(self.doc), base_dir=str(Path(self.path).parent) if self.path else None)
        x, y, z = rules.dimensions
        world = World(rules, min(x, PREVIEW_MAX), y, min(z, PREVIEW_MAX), seed=seed)
        stats = world.generate()
        channel = self.preview_channel.get() or "composite"
        text = (f"Preview: {world.x}x{world.y}x{world.z} (x/z capped at {PREVIEW_MAX}), seed {seed}, "
                f"channel {channel}\n\n" + views.render_side(world, world.z // 2, channel) + "\n\n"
                + views.legend(rules) + "\n\n" + stats.format())
        self._set_preview(text)

    def _set_preview(self, text: str) -> None:
        self.preview_text.configure(state=tk.NORMAL)
        self.preview_text.delete("1.0", tk.END)
        self.preview_text.insert("1.0", text)
        self.preview_text.configure(state=tk.DISABLED)

    def open_in_viewer(self) -> None:
        error = schema.validate_document(self.doc, str(Path(self.path).parent) if self.path else None)
        if error:
            messagebox.showerror("3-D viewer", f"The rule set is not valid:\n{error}", parent=self.root)
            return
        folder = Path(tempfile.gettempdir())
        path = folder / f"rules_editor_{os.getpid()}.json"
        schema.save_document(self.doc, str(path), base_dir=str(Path(self.path).parent) if self.path else None,
                             inline_structures=True)
        viewer = REPO_ROOT / "scripts" / "world_viewer.py"
        try:
            subprocess.Popen([sys.executable, str(viewer), "--generate", str(path),
                              "--seed", self.seed_var.get() or "1"], cwd=str(REPO_ROOT))
        except OSError as exc:
            messagebox.showerror("3-D viewer", str(exc), parent=self.root)
            return
        self.set_status(f"Started the 3-D viewer with {path}")

    def show_text_window(self, title: str, text: str) -> None:
        win = tk.Toplevel(self.root)
        win.title(title)
        box = tk.Text(win, wrap=tk.WORD, padx=8, pady=8, width=80, height=28)
        box.insert("1.0", text)
        box.configure(state=tk.DISABLED)
        box.pack(fill=tk.BOTH, expand=True)
        win.bind("<Escape>", lambda e: win.destroy())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rule-set editor for the world generator.")
    p.add_argument("file", nargs="?", help="rule file to open")
    args = p.parse_args(argv)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a window ({exc}); is a display available?", file=sys.stderr)
        return 1
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(1100, sw - 80)}x{min(760, sh - 120)}")
    root.minsize(720, 480)
    RulesEditor(root, args.file)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
