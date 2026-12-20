"""Structures: predefined collections of cells placed into generated worlds.

A structure is a small sparse grid of cells, each referring to a *material*
of the rule set that places it (a depth type for solid blocks, a liquid, an
ore inside a host block, explicit air to carve space, or a void). Cells not
listed leave the world untouched, so structures can be hollow or irregular.

File format (``world-generator-structure/1``)::

    {
      "format": "world-generator-structure/1",
      "name": "hut",
      "description": "A small wooden hut.",
      "size": [7, 5, 7],                      # x, y, z extent
      "anchor": [3, 0, 3],                    # cell placed on the target position
      "palette": [
        {"kind": "depth", "name": "planks", "char": "w", "color": "#a0703c"},
        {"kind": "liquid", "name": "water", "char": "~", "color": "#3b7dd8"},
        {"kind": "ore", "name": "gold", "host": "stone_bricks", "char": "g"},
        {"kind": "air"},                      # carve: the cell becomes empty air
        {"kind": "void"}                      # the cell becomes an empty cave cell
      ],
      "cells": [[x, y, z, palette_index], ...]
    }

The palette carries characters and colours so a structure file can be
viewed on its own (:func:`rules_document_for`), but when a rule set places
the structure, materials are matched *by kind and name* against that rule
set; unknown names are an error (:class:`StructureError`).

Structure files are resolved by :func:`resolve_structure_path`: an absolute
path, a path relative to the rule file's directory, relative to the current
directory, or the name of a built-in structure in ``world_generator/structures``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_TAG = "world-generator-structure/1"
BUILTIN_DIR = Path(__file__).parent / "structures"
KINDS = ("depth", "liquid", "ore", "air", "void")


class StructureError(ValueError):
    """Raised for malformed structure files or unknown materials."""


@dataclass(frozen=True)
class PaletteEntry:
    kind: str
    name: str = ""
    char: str = "?"
    color: str | None = None
    host: str | None = None          # ore: depth type the ore sits in

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"kind": self.kind}
        if self.kind not in ("air", "void"):
            out["name"] = self.name
            out["char"] = self.char
            if self.color:
                out["color"] = self.color
        if self.kind == "ore" and self.host:
            out["host"] = self.host
        return out


@dataclass(frozen=True)
class Structure:
    name: str
    description: str
    size: tuple[int, int, int]
    anchor: tuple[int, int, int]
    palette: tuple[PaletteEntry, ...]
    cells: dict[tuple[int, int, int], int]     # (x, y, z) -> palette index

    # -- construction / IO -------------------------------------------------
    @classmethod
    def from_dict(cls, data: Any) -> Structure:
        if not isinstance(data, dict):
            raise StructureError("structure file must contain a JSON object")
        if data.get("format") != FORMAT_TAG:
            raise StructureError(f"'format' must be {FORMAT_TAG!r}, got {data.get('format')!r}")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise StructureError("'name' must be a non-empty string")
        description = data.get("description", "")
        if not isinstance(description, str):
            raise StructureError("'description' must be a string")
        size = _triple(data.get("size"), "size", minimum=1)
        anchor = _triple(data.get("anchor", [size[0] // 2, 0, size[2] // 2]), "anchor", minimum=0)
        for a, s, axis in zip(anchor, size, "xyz"):
            if a >= s:
                raise StructureError(f"anchor {axis}={a} lies outside the size {size}")
        raw_palette = data.get("palette")
        if not isinstance(raw_palette, list) or not raw_palette:
            raise StructureError("'palette' must be a non-empty list")
        palette = []
        for n, item in enumerate(raw_palette):
            if not isinstance(item, dict) or item.get("kind") not in KINDS:
                raise StructureError(f"palette[{n}]: 'kind' must be one of {KINDS}")
            kind = item["kind"]
            entry_name = item.get("name", "")
            if kind not in ("air", "void") and (not isinstance(entry_name, str) or not entry_name):
                raise StructureError(f"palette[{n}]: 'name' is required for kind {kind!r}")
            host = item.get("host")
            if kind == "ore" and (not isinstance(host, str) or not host):
                raise StructureError(f"palette[{n}]: ore entries need a 'host' depth type")
            char = item.get("char", "?")
            if not isinstance(char, str) or len(char) != 1:
                raise StructureError(f"palette[{n}]: 'char' must be a single character")
            color = item.get("color")
            if color is not None and (not isinstance(color, str) or len(color) != 7 or color[0] != "#"):
                raise StructureError(f"palette[{n}]: 'color' must be like \"#rrggbb\"")
            palette.append(PaletteEntry(kind, entry_name, char, color, host if kind == "ore" else None))
        raw_cells = data.get("cells")
        if not isinstance(raw_cells, list):
            raise StructureError("'cells' must be a list of [x, y, z, palette_index]")
        cells: dict[tuple[int, int, int], int] = {}
        for n, cell in enumerate(raw_cells):
            if (not isinstance(cell, list) or len(cell) != 4
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in cell)):
                raise StructureError(f"cells[{n}] must be [x, y, z, palette_index]")
            x, y, z, idx = cell
            if not (0 <= x < size[0] and 0 <= y < size[1] and 0 <= z < size[2]):
                raise StructureError(f"cells[{n}]: ({x}, {y}, {z}) lies outside the size {size}")
            if not 0 <= idx < len(palette):
                raise StructureError(f"cells[{n}]: palette index {idx} out of range")
            cells[(x, y, z)] = idx
        return cls(name, description, size, anchor, tuple(palette), cells)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT_TAG,
            "name": self.name,
            "description": self.description,
            "size": list(self.size),
            "anchor": list(self.anchor),
            "palette": [p.to_dict() for p in self.palette],
            "cells": [[x, y, z, idx] for (x, y, z), idx in sorted(self.cells.items())],
        }

    @classmethod
    def load(cls, path: str | Path) -> Structure:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise StructureError(f"cannot read {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise StructureError(f"{path} is not valid JSON: {exc}") from exc
        try:
            return cls.from_dict(data)
        except StructureError as exc:
            raise StructureError(f"{path}: {exc}") from exc

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    # -- queries ------------------------------------------------------------
    @property
    def cell_count(self) -> int:
        return len(self.cells)

    def materials(self) -> set[tuple[str, str]]:
        """``(kind, name)`` of every material used (ore hosts included)."""
        used = set()
        for idx in set(self.cells.values()):
            p = self.palette[idx]
            if p.kind in ("depth", "liquid", "ore"):
                used.add((p.kind, p.name))
            if p.kind == "ore" and p.host:
                used.add(("depth", p.host))
        return used

    def rotated(self, quarter_turns: int) -> Structure:
        """The structure turned ``quarter_turns`` x 90 degrees around the y axis."""
        quarter_turns %= 4
        if quarter_turns == 0:
            return self
        sx, sy, sz = self.size
        ax, ay, az = self.anchor
        cells = self.cells
        for _ in range(quarter_turns):
            # 90 degrees about y: (x, z) -> (sz - 1 - z, x); the size becomes (sz, sy, sx)
            cells = {(sz - 1 - z, y, x): idx for (x, y, z), idx in cells.items()}
            ax, az = sz - 1 - az, ax
            sx, sz = sz, sx
        return Structure(self.name, self.description, (sx, sy, sz), (ax, ay, az), self.palette, cells)


def _triple(value: Any, key: str, minimum: int) -> tuple[int, int, int]:
    if (not isinstance(value, list) or len(value) != 3
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= minimum for v in value)):
        raise StructureError(f"'{key}' must be a list of three integers >= {minimum}")
    return value[0], value[1], value[2]


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------
def builtin_structures() -> dict[str, Path]:
    if not BUILTIN_DIR.is_dir():
        return {}
    return {p.stem: p for p in sorted(BUILTIN_DIR.glob("*.json"))}


def resolve_structure_path(spec: str | Path, base_dir: str | Path | None = None) -> Path:
    """Find a structure file: absolute, relative to ``base_dir``, relative to
    the current directory, or a built-in name / file name."""
    spec = str(spec)
    candidates = [Path(spec)]
    if base_dir is not None:
        candidates.append(Path(base_dir) / spec)
    candidates.append(Path.cwd() / spec)
    candidates.append(BUILTIN_DIR / spec)
    if not spec.endswith(".json"):
        candidates.append(BUILTIN_DIR / f"{spec}.json")
    for c in candidates:
        if c.is_file():
            return c
    available = ", ".join(builtin_structures()) or "(none)"
    raise StructureError(f"structure file not found: {spec!r} (built-in structures: {available})")


def load_structure(spec: str | Path, base_dir: str | Path | None = None) -> Structure:
    return Structure.load(resolve_structure_path(spec, base_dir))


# --------------------------------------------------------------------------
# stamping into a world / extracting from a world
# --------------------------------------------------------------------------
class MaterialIds:
    """Resolves a structure's palette against a rule set (ids per entry)."""

    def __init__(self, rules, structure: Structure):
        self.entries: list[tuple[str, int, int]] = []     # (kind, id, host id) per palette entry
        missing = []
        for p in structure.palette:
            if p.kind == "depth":
                dt = _by_name(rules.depth_types, p.name)
                if dt is None:
                    missing.append(f"depth type '{p.name}'")
                self.entries.append(("depth", dt.id if dt else 0, 0))
            elif p.kind == "liquid":
                lq = _by_name(rules.liquids, p.name)
                if lq is None:
                    missing.append(f"liquid '{p.name}'")
                self.entries.append(("liquid", lq.id if lq else 0, 0))
            elif p.kind == "ore":
                ore = _by_name(rules.ores, p.name)
                host = _by_name(rules.depth_types, p.host or "")
                if ore is None:
                    missing.append(f"ore '{p.name}'")
                if host is None:
                    missing.append(f"depth type '{p.host}' (host of ore '{p.name}')")
                self.entries.append(("ore", ore.id if ore else 0, host.id if host else 0))
            else:
                self.entries.append((p.kind, 0, 0))
        if missing:
            raise StructureError(f"structure '{structure.name}' uses materials the rule set does not "
                                 f"define: {', '.join(sorted(set(missing)))}")


def _by_name(items, name: str):
    for item in items:
        if item.name == name:
            return item
    return None


def stamp(channels: dict, dimensions: tuple[int, int, int], structure: Structure, ids: MaterialIds,
          origin: tuple[int, int, int], structure_id: int) -> int:
    """Write the structure into flat channel arrays with its anchor at
    ``origin``. Cells outside the world are skipped. Returns the number of
    cells written; every written cell gets ``structure_id`` in the
    ``structure`` channel."""
    X, Y, Z = dimensions
    ox, oy, oz = (origin[i] - structure.anchor[i] for i in range(3))
    depth, cave, liquid, ore, struct = (channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    written = 0
    for (sx, sy, sz), idx in structure.cells.items():
        x, y, z = ox + sx, oy + sy, oz + sz
        if not (0 <= x < X and 0 <= y < Y and 0 <= z < Z):
            continue
        i = (x * Y + y) * Z + z
        kind, id_, host = ids.entries[idx]
        if kind == "depth":
            depth[i], cave[i], liquid[i], ore[i] = id_, 0, 0, 0
        elif kind == "liquid":
            if depth[i] > 0:
                cave[i] = 1
            liquid[i], ore[i] = id_, 0
        elif kind == "ore":
            depth[i], cave[i], liquid[i], ore[i] = host, 0, 0, id_
        elif kind == "air":
            depth[i], cave[i], liquid[i], ore[i] = 0, 0, 0, 0
        else:  # void
            if depth[i] > 0:
                cave[i] = 1
            liquid[i], ore[i] = 0, 0
        struct[i] = structure_id
        written += 1
    return written


def structure_from_world(world, name: str, description: str = "",
                         anchor: tuple[int, int, int] | None = None) -> Structure:
    """Build a structure from every cell of ``world`` whose ``structure``
    channel is non-zero (the viewer's structure-editing worlds)."""
    rules = world.rules
    X, Y, Z = world.dimensions
    depth, cave, liquid, ore, struct = (world.channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    palette: list[PaletteEntry] = []
    index: dict[tuple, int] = {}

    def entry(key: tuple, make) -> int:
        if key not in index:
            index[key] = len(palette)
            palette.append(make())
        return index[key]

    cells: dict[tuple[int, int, int], int] = {}
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                i = (x * Y + y) * Z + z
                if not struct[i]:
                    continue
                if ore[i]:
                    o = rules.ore_by_id(ore[i])
                    host = rules.depth_type_by_id(depth[i]) or rules.depth_types[0]
                    idx = entry(("ore", o.name, host.name),
                                lambda o=o, host=host: PaletteEntry("ore", o.name, o.char, o.color, host.name))
                elif liquid[i]:
                    lq = rules.liquid_by_id(liquid[i])
                    idx = entry(("liquid", lq.name), lambda lq=lq: PaletteEntry("liquid", lq.name, lq.char, lq.color))
                elif depth[i] > 0 and not cave[i]:
                    dt = rules.depth_type_by_id(depth[i])
                    idx = entry(("depth", dt.name), lambda dt=dt: PaletteEntry("depth", dt.name, dt.char, dt.color))
                elif depth[i] > 0:
                    idx = entry(("void",), lambda: PaletteEntry("void", char="."))
                else:
                    idx = entry(("air",), lambda: PaletteEntry("air", char=" "))
                cells[(x, y, z)] = idx
    if not palette:
        palette.append(PaletteEntry("air", char=" "))
    if anchor is None:
        anchor = (X // 2, 0, Z // 2)
    return Structure(name, description, (X, Y, Z), anchor, tuple(palette), cells)


def rules_document_for(structure: Structure) -> dict:
    """A minimal rule document whose materials are the structure's palette,
    so a structure can be viewed and edited without its rule set."""
    depth_types = [{"name": "ground", "char": "#", "depth": [0, None], "color": "#8c8c8c"}]
    liquids, ores = [], []
    used_chars = {"#", "."}
    seen = set()

    def free_char(wanted: str) -> str:
        if wanted not in used_chars and not wanted.isspace():
            used_chars.add(wanted)
            return wanted
        for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!$%&*+-/=?@^_|":
            if c not in used_chars:
                used_chars.add(c)
                return c
        raise StructureError("too many materials for a text palette")

    for p in structure.palette:
        key = (p.kind, p.name, p.host)
        if p.kind in ("air", "void") or key in seen:
            continue
        seen.add(key)
        if p.kind == "depth":
            if p.name != "ground":
                depth_types.append({"name": p.name, "char": free_char(p.char), "structure_only": True,
                                    **({"color": p.color} if p.color else {})})
        elif p.kind == "liquid":
            liquids.append({"name": p.name, "char": free_char(p.char), "placement": "none",
                            **({"color": p.color} if p.color else {})})
        else:
            if p.host and p.host != "ground" and ("depth", p.host, None) not in seen:
                seen.add(("depth", p.host, None))
                depth_types.append({"name": p.host, "char": free_char("H"), "structure_only": True})
            ores.append({"name": p.name, "char": free_char(p.char), "depth_types": [], "chance": 0,
                         "structure_only": True, **({"color": p.color} if p.color else {})})
    return {
        "format": "world-generator-rules/2",
        "name": f"structure {structure.name}",
        "description": f"Materials of the structure '{structure.name}'.",
        "dimensions": {"x": structure.size[0], "y": max(2, structure.size[1]), "z": structure.size[2]},
        "terrain": {"generator": "flat", "base_height": 0},
        "depth_types": depth_types,
        "liquids": liquids,
        "ores": ores,
    }
