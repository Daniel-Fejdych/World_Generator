"""Cell-by-cell editing of a loaded world (the viewer's edit mode).

The viewer keeps the world's channels in its own process through a
:class:`WorldEditor`; mesh building stays in the worker processes, which
receive the editor's append-only :attr:`WorldEditor.log` and replay the
entries they have not applied yet (see ``glmesh.worker_faces``). Undo
appends the inverse entries, so the log never shrinks until the world is
saved (then the workers reload the file and the log starts over).

Brushes
-------
A brush is ``(kind, id)``:

``("air", 0)``      the cell becomes empty air (above or below ground)
``("void", 0)``     the cell becomes an empty cave cell (air if above ground)
``("depth", id)``   solid rock of that depth type (clears liquid, ore, void)
``("liquid", id)``  the cell is filled with that liquid (a void below ground,
                    plain air above)
``("ore", id)``     that ore inside solid rock; a non-solid target is first
                    turned into rock of the neighbouring depth type
``("erase", 0)``    structure editing: the cell is no longer part of the
                    structure (all channels cleared)

In *structure mode* (``WorldEditor(world, structure_mode=True)``) every
painted cell is flagged in the ``structure`` channel, including cells
painted with air ("carve"); :func:`world_generator.structures.structure_from_world`
turns such a world into a structure file.

Picking uses a voxel ray walk (Amanatides & Woo) through the grid of cells
that are *drawn* in the current view, so what you click is what you see.
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from pathlib import Path

from .rules import AIR_ID, NO_LIQUID
from .world import CHANNELS, World

FACE_NEIGHBOURS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True)
class Hit:
    """Result of :meth:`WorldEditor.pick`: the hit cell and the face normal
    through which the ray entered it (``(0, 0, 0)`` when the ray started
    inside the cell)."""

    x: int
    y: int
    z: int
    normal: tuple[int, int, int]

    @property
    def cell(self) -> tuple[int, int, int]:
        return self.x, self.y, self.z

    @property
    def adjacent(self) -> tuple[int, int, int]:
        """The empty cell in front of the hit face (where a block is placed)."""
        return self.x + self.normal[0], self.y + self.normal[1], self.z + self.normal[2]


class WorldEditor:
    """Applies brushes to a :class:`~world_generator.world.World` and keeps
    the append-only edit log plus an undo stack."""

    def __init__(self, world: World, structure_mode: bool = False):
        self.world = world
        self.structure_mode = structure_mode
        self.log: list[tuple[int, str, int]] = []        # (cell index, channel, new value), append-only
        self._undo: list[list[tuple[int, str, int, int]]] = []   # groups of (index, channel, old, new)
        self.dirty = False

    # ------------------------------------------------------------ brushes
    def brushes(self) -> list[tuple[str, tuple[str, int], str | None]]:
        """``(label, brush, colour)`` for every brush the world's rules allow."""
        rules = self.world.rules
        if self.structure_mode:
            out: list[tuple[str, tuple[str, int], str | None]] = [
                ("air (carve: the structure clears this cell)", ("air", 0), None),
                ("erase (not part of the structure)", ("erase", 0), None),
                ("empty void (cave)", ("void", 0), None)]
        else:
            out = [("air (remove)", ("air", 0), None), ("empty void (cave)", ("void", 0), None)]
        out += [(f"rock: {dt.name}", ("depth", dt.id), dt.color) for dt in rules.depth_types]
        out += [(f"liquid: {lq.name}", ("liquid", lq.id), lq.color) for lq in rules.liquids]
        out += [(f"ore: {ore.name}", ("ore", ore.id), ore.color) for ore in rules.ores]
        return out

    def _set(self, group: list, index: int, channel: str, value: int) -> None:
        grid = self.world.channels[channel]
        old = grid[index]
        if old != value:
            grid[index] = value
            group.append((index, channel, old, value))
            self.log.append((index, channel, value))

    def paint(self, cell: tuple[int, int, int], brush: tuple[str, int],
              reference: tuple[int, int, int] | None = None) -> int:
        """Apply ``brush`` to ``cell``; returns the number of channel values
        changed (0 when nothing changed). ``reference`` is the hit cell next
        to ``cell`` (used to pick a rock type when ore needs solid ground)."""
        w = self.world
        if not w.in_bounds(*cell):
            return 0
        i = w.index(*cell)
        ch = w.channels
        kind, id_ = brush
        group: list[tuple[int, str, int, int]] = []
        if kind in ("air", "erase"):
            for name in CHANNELS:
                self._set(group, i, name, 0)
        elif kind == "void":
            if ch["depth"][i] > AIR_ID:
                self._set(group, i, "cave", 1)
            self._set(group, i, "liquid", NO_LIQUID)
            self._set(group, i, "ore", 0)
        elif kind == "depth":
            self._set(group, i, "depth", id_)
            self._set(group, i, "cave", 0)
            self._set(group, i, "liquid", NO_LIQUID)
            self._set(group, i, "ore", 0)
        elif kind == "liquid":
            if ch["depth"][i] > AIR_ID:
                self._set(group, i, "cave", 1)
            self._set(group, i, "liquid", id_)
            self._set(group, i, "ore", 0)
        elif kind == "ore":
            if ch["depth"][i] <= AIR_ID:
                # Air: make rock of the neighbouring (reference) stratum first.
                depth = 0
                if reference is not None and w.in_bounds(*reference):
                    depth = ch["depth"][w.index(*reference)]
                if depth <= AIR_ID:
                    depth = w.rules.depth_types[0].id
                self._set(group, i, "depth", depth)
            self._set(group, i, "cave", 0)             # a void keeps its own stratum, just filled in
            self._set(group, i, "liquid", NO_LIQUID)
            self._set(group, i, "ore", id_)
        else:
            raise ValueError(f"unknown brush kind {kind!r}")
        if self.structure_mode and kind != "erase":
            self._set(group, i, "structure", 1)
        if group:
            self._undo.append(group)
            self.dirty = True
        return len(group)

    def paint_cube(self, cell: tuple[int, int, int], size: int, brush: tuple[str, int],
                   reference: tuple[int, int, int] | None = None) -> int:
        """Apply ``brush`` to a ``size``-cell cube around ``cell`` as one undo
        step; returns the number of channel values changed."""
        if size <= 1:
            return self.paint(cell, brush, reference)
        lo = -((size - 1) // 2)
        offsets = range(lo, lo + size)
        groups_before = len(self._undo)
        total = 0
        for dx in offsets:
            for dy in offsets:
                for dz in offsets:
                    total += self.paint((cell[0] + dx, cell[1] + dy, cell[2] + dz), brush, reference)
        merged = [entry for group in self._undo[groups_before:] for entry in group]
        del self._undo[groups_before:]
        if merged:
            self._undo.append(merged)
        return total

    def undo(self) -> int:
        """Revert the last paint; returns the number of values restored."""
        if not self._undo:
            return 0
        group = self._undo.pop()
        for index, channel, old, _new in reversed(group):
            self.world.channels[channel][index] = old
            self.log.append((index, channel, old))
        self.dirty = True
        return len(group)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    # ------------------------------------------------------------- picking
    def pick(self, origin: tuple[float, float, float], direction: tuple[float, float, float],
             drawn, max_steps: int | None = None) -> Hit | None:
        """First cell along the ray whose ``drawn[index]`` is non-zero.

        ``drawn`` is any flat sequence indexed like the world's channels
        (for example the viewer's material grid for the current view).
        """
        X, Y, Z = self.world.dimensions
        dx, dy, dz = direction
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm == 0:
            return None
        dx, dy, dz = dx / norm, dy / norm, dz / norm
        ox, oy, oz = origin
        # Advance the origin to the world's bounding box if it starts outside,
        # remembering which face it enters through.
        t_enter, enter_axis = 0.0, None
        for axis, (o, d, size) in enumerate(((ox, dx, X), (oy, dy, Y), (oz, dz, Z))):
            if abs(d) < 1e-12:
                if not 0 <= o <= size:
                    return None
                continue
            t0, t1 = (0 - o) / d, (size - o) / d
            lo, hi = min(t0, t1), max(t0, t1)
            if lo > t_enter:
                t_enter, enter_axis = lo, axis
            if hi < t_enter:
                return None
        normal = (0, 0, 0)
        if t_enter > 0:
            ox, oy, oz = ox + dx * t_enter, oy + dy * t_enter, oz + dz * t_enter
            normal = tuple((-1 if d > 0 else 1) if i == enter_axis else 0 for i, d in enumerate((dx, dy, dz)))
        eps = 1e-7
        x = math.floor(min(max(ox, 0), X - eps))
        y = math.floor(min(max(oy, 0), Y - eps))
        z = math.floor(min(max(oz, 0), Z - eps))
        step = [1 if d > 0 else -1 for d in (dx, dy, dz)]
        pos, d_ = [x, y, z], (dx, dy, dz)
        t_max, t_delta = [math.inf] * 3, [math.inf] * 3
        for a, (o, d) in enumerate(zip((ox, oy, oz), d_)):
            if abs(d) > 1e-12:
                boundary = pos[a] + (1 if d > 0 else 0)
                t_max[a] = (boundary - o) / d
                t_delta[a] = abs(1.0 / d)
        steps = 0
        limit = max_steps or (X + Y + Z + 3)
        while 0 <= pos[0] < X and 0 <= pos[1] < Y and 0 <= pos[2] < Z and steps <= limit:
            if drawn[(pos[0] * Y + pos[1]) * Z + pos[2]]:
                return Hit(pos[0], pos[1], pos[2], normal)
            a = min(range(3), key=lambda i: t_max[i])
            pos[a] += step[a]
            t_max[a] += t_delta[a]
            normal = tuple(-step[a] if i == a else 0 for i in range(3))
            steps += 1
        return None

    # ---------------------------------------------------------------- save
    def recompute_heightmap(self) -> None:
        """Heightmap = highest cell with a depth type in each column (0 if none)."""
        w = self.world
        X, Y, Z = w.dimensions
        depth = w.channels["depth"]
        try:
            import numpy as np
        except ImportError:
            np = None
        if np is not None:
            solid = np.frombuffer(depth, dtype=np.int16).reshape(X, Y, Z) > AIR_ID
            top = Y - 1 - np.argmax(solid[:, ::-1, :], axis=1)      # highest y with a depth type
            top[~solid.any(axis=1)] = 0
            w.heightmap = array("h", top.astype(np.int16).ravel().tolist())
            return
        hm = array("h", [0]) * (X * Z)
        for x in range(X):
            for z in range(Z):
                base = x * Y * Z + z
                for y in range(Y - 1, -1, -1):
                    if depth[base + y * Z] > AIR_ID:
                        hm[x * Z + z] = y
                        break
        w.heightmap = hm

    def save(self, path: str | Path) -> None:
        self.recompute_heightmap()
        self.world.save(path)
        self.dirty = False
        self.log = []
        self._undo = []
