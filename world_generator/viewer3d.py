"""Geometry and colours for the 3-D world viewer (``scripts/world_viewer.py``).

Nothing in this module touches Tk, so it can be unit-tested headlessly. The
GUI only has to call :func:`load_scene`, :meth:`Scene.build_mesh` and
:func:`render` and draw the polygons it gets back.

How a world becomes polygons
----------------------------
1. **Materials.** For the chosen *view* every cell gets a material index
   (0 = not drawn). ``composite`` draws solid rock by depth type and voids
   that hold a liquid by liquid; ``depth`` draws every cell below the surface
   by depth type; ``cave`` draws only voids (one colour); ``liquid`` only
   liquid cells; ``ore`` only ore cells. One colour per material - colours
   come from the rule set (``"color"`` keys) or from a default palette.
2. **Strips.** Only faces between a drawn cell and *see-through* space are
   visible: a non-drawn cell that is connected to the outside of the world
   (found with a flood fill from the world boundary, see
   :func:`exterior_empty`) or the world boundary itself. Faces lining fully
   enclosed cavities can never be seen and are dropped. Runs of consecutive
   cells along ``z`` with the same material are merged into one
   :class:`Strip` whose side faces are drawn wherever *any* cell of the run
   exposes them. Drawing the covered part of such a face is harmless: the
   neighbour covering it is nearer to the camera on that axis, so it is
   drawn later and hides it exactly. This cuts the polygon count by a large
   factor on flat ground and walls. Merging is restricted to ``z`` on
   purpose: see the ordering argument below.
3. **Painter's order.** Instead of a z-buffer, strips are drawn back to
   front. For unit cubes on a grid, drawing in lexicographic order of the
   per-axis distance to the camera (farthest ``x`` slab first, then ``y``,
   then ``z``) is a correct painter's order, for both orthographic and
   perspective cameras: a cube can only occlude another if it is no farther
   from the camera on *every* axis. A strip is a run of cubes that are
   consecutive in that order (same ``x`` and ``y``, adjacent ``z``), so a
   strip may be drawn as one unit without breaking the order.
4. **Projection.** The camera orbits a target point (yaw/pitch), zooms, and
   the target can be moved along all three axes. Orthographic projection is
   the default; perspective is available.
5. **Level of detail.** For the low-quality mode :func:`downsample` merges
   ``f x f x f`` blocks of cells into one (majority material) before meshing,
   which divides the polygon count by roughly ``f²``; the mesh remembers the
   block size so the world keeps its real size on screen.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from .rules import RuleSet
from .storage import read_json
from .world import World
from .worldmap import WorldMap

VIEWS = ("composite", "depth", "cave", "liquid", "ore", "structure")
LEGACY_VIEWS = ("height",)
CARVED_COLOR = "#d8dce8"      # explicit air cells of a structure (structure view)

# Face directions, indexed PX .. NZ, with their unit normals.
PX, NX, PY, NY, PZ, NZ = range(6)
FACE_NORMALS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
FACE_BITS = tuple(1 << i for i in range(6))
#: Brightness of each face direction under a fixed "sun" (top brightest).
FACE_SHADE = (0.82, 0.70, 1.00, 0.45, 0.76, 0.60)

BACKGROUND = "#2b2f3a"
VOID_COLOR = "#9fb8c8"

# Default colours when a rule set does not declare any.
DEPTH_GRADIENT = ("#5c9e47", "#8a6a45", "#8c8c8c", "#6b6b78", "#5a5a60", "#4a4a55",
                  "#3f3f48", "#35353c", "#2c2c31")
NAME_COLORS = {
    "water": "#3b7dd8", "brine": "#4aa3a3", "lava": "#ff5a1f", "magma": "#d93a00",
    "oil": "#141414", "tar": "#202020", "mercury": "#c0c0d0", "acid": "#7fff00",
    "coal": "#2a2a2a", "iron": "#b07050", "gold": "#ffd700", "diamond": "#5fe0ff",
    "copper": "#c87533", "tin": "#a8a9ad", "silver": "#e6e6e6", "mithril": "#7fffd4",
    "crystal": "#e0b0ff", "glowstone": "#ffe066", "obsidian": "#3d1a5a", "sulphur": "#e6e600",
    "sand": "#e2cf8a", "ash": "#9a9a9a", "snow": "#f4f4ff", "peak": "#e8e8ec",
}
PALETTE = ("#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
           "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8",
           "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#808080")
LEGACY_COLORS = ("#3b7dd8", "#5c9e47", "#a8b548", "#c88a3a", "#b04a3a", "#e8e8ec")


@dataclass(frozen=True)
class Material:
    name: str
    color: str      # "#rrggbb"


def shade(color: str, factor: float) -> str:
    """Scale an ``#rrggbb`` colour's brightness by ``factor`` (clamped)."""
    r, g, b = (min(255, max(0, round(int(color[i:i + 2], 16) * factor))) for i in (1, 3, 5))
    return f"#{r:02x}{g:02x}{b:02x}"


def default_color(kind: str, name: str, index: int) -> str:
    """Colour for an entry without an explicit ``color`` in the rules."""
    lname = name.lower()
    for key, col in NAME_COLORS.items():
        if key in lname:
            return col
    if kind == "depth_type":
        return DEPTH_GRADIENT[min(index, len(DEPTH_GRADIENT) - 1)]
    return PALETTE[index % len(PALETTE)]


# --------------------------------------------------------------------------
# Scene: a loaded world plus per-view material assignment
# --------------------------------------------------------------------------
class Scene:
    """A world prepared for viewing.

    ``channels`` maps channel name -> flat ``array`` indexed like
    :class:`~world_generator.world.World` (``(x * Y + y) * Z + z``). For
    rule-based worlds the channels are ``depth``, ``cave``, ``liquid`` and
    ``ore``; for legacy growth-model worlds there is a single ``height``
    channel and a single view.
    """

    def __init__(self, dimensions: tuple[int, int, int], channels: dict[str, array],
                 rules: RuleSet | None, title: str, heightmap: array | None = None):
        self.dimensions = dimensions
        self.channels = channels
        self.rules = rules
        self.title = title
        self.heightmap = heightmap
        self.views: tuple[str, ...] = VIEWS if rules is not None else LEGACY_VIEWS
        self._materials: dict[str, tuple[list[Material], dict[str, dict[int, int]]]] = {}

    # -- construction ------------------------------------------------------
    @classmethod
    def from_world(cls, world: World, title: str = "") -> Scene:
        return cls(world.dimensions, dict(world.channels), world.rules,
                   title or f"{world.rules.name} {world.x}x{world.y}x{world.z} seed {world.seed}",
                   world.heightmap)

    @classmethod
    def from_worldmap(cls, wm: WorldMap, title: str = "") -> Scene:
        """Legacy growth-model world: value > 0 is drawn, coloured by value."""
        X, Y, Z = wm.x, wm.y, wm.z
        flat = array("h", [0]) * (X * Y * Z)
        for i in range(X):
            for j in range(Y):
                base = (i * Y + j) * Z
                flat[base:base + Z] = array("h", wm.world[i][j])
        return cls((X, Y, Z), {"height": flat}, None,
                   title or f"legacy growth model {X}x{Y}x{Z} seed {wm.seed}")

    @property
    def cell_count(self) -> int:
        x, y, z = self.dimensions
        return x * y * z

    # -- materials ---------------------------------------------------------
    def materials(self, view: str) -> tuple[list[Material], dict[str, dict[int, int]]]:
        """Materials of a view and, per channel, the id -> material-index map.

        Material indices start at 1; 0 means "not drawn".
        """
        if view in self._materials:
            return self._materials[view]
        if view not in self.views:
            raise ValueError(f"unknown view {view!r} (expected one of {self.views})")
        mats: list[Material] = []
        maps: dict[str, dict[int, int]] = {}

        def add(channel: str, id_: int, name: str, color: str) -> None:
            mats.append(Material(name, color))
            maps.setdefault(channel, {})[id_] = len(mats)

        rules = self.rules
        if rules is None:
            for v, col in enumerate(LEGACY_COLORS):
                if v > 0:
                    add("height", v, f"height {v}" if v < 5 else "height 5+", col)
        else:
            if view in ("composite", "depth"):
                for n, dt in enumerate(rules.depth_types):
                    add("depth", dt.id, dt.name, dt.color or default_color("depth_type", dt.name, n))
            if view == "cave":
                add("cave", 1, "void (cave or pocket)", VOID_COLOR)
            if view in ("composite", "liquid"):
                for n, lq in enumerate(rules.liquids):
                    add("liquid", lq.id, lq.name, lq.color or default_color("liquid", lq.name, n))
            if view == "ore":
                for n, ore in enumerate(rules.ores):
                    add("ore", ore.id, ore.name, ore.color or default_color("ore", ore.name, n))
            if view == "structure":
                for n, st in enumerate(rules.structures):
                    add("structure", st.id, st.name, st.color or default_color("structure", st.name, n))
                if not rules.structures:
                    add("structure", 1, "structure cells", PALETTE[3])
                add("carved", 1, "carved air (structure)", CARVED_COLOR)
        self._materials[view] = (mats, maps)
        return mats, maps

    def cell_materials(self, view: str, y_clip: int | None = None) -> tuple[bytearray, list[Material]]:
        """Per-cell material index (0 = not drawn) for ``view``.

        ``y_clip`` hides every cell with ``y > y_clip`` (a horizontal cut).
        """
        mats, maps = self.materials(view)
        n = self.cell_count
        out = bytearray(n)
        if self.rules is None:
            # Legacy: material index == min(value, 5); values <= 0 are not drawn.
            out[:] = bytes(min(v, 5) if v > 0 else 0 for v in self.channels["height"])
        else:
            depth, cave, liquid, ore = (self.channels[c] for c in ("depth", "cave", "liquid", "ore"))
            dmap, lmap, omap = maps.get("depth", {}), maps.get("liquid", {}), maps.get("ore", {})
            if view == "structure":
                smap, carved = maps.get("structure", {}), maps["carved"][1]
                out[:] = bytes(0 if not st else (carved if (d <= 0 and not lq) else smap.get(st, 0))
                               for d, lq, st in zip(depth, liquid, self.channels["structure"]))
            elif view == "composite":
                out[:] = bytes(lmap.get(lq, 0) if lq else (0 if cv else dmap.get(d, 0))
                               for d, cv, lq in zip(depth, cave, liquid))
            elif view == "depth":
                out[:] = bytes(dmap.get(d, 0) for d in depth)
            elif view == "cave":
                out[:] = bytes(1 if cv else 0 for cv in cave)
            elif view == "liquid":
                out[:] = bytes(lmap.get(lq, 0) for lq in liquid)
            elif view == "ore":
                out[:] = bytes(omap.get(o, 0) for o in ore)
        if y_clip is not None:
            X, Y, Z = self.dimensions
            if y_clip < Y - 1:
                zeros = bytes(Z)
                for x in range(X):
                    for y in range(max(0, y_clip + 1), Y):
                        start = (x * Y + y) * Z
                        out[start:start + Z] = zeros
        return out, mats

    def build_mesh(self, view: str, y_clip: int | None = None, shaded: bool = True,
                   cull_enclosed: bool = True, lod: int = 1) -> Mesh:
        """Mesh for ``view``; ``lod > 1`` downsamples by that factor first."""
        cells, mats = self.cell_materials(view, y_clip)
        dims = self.dimensions
        if lod > 1:
            dims, cells = downsample(dims, cells, lod)
        return build_mesh(dims, cells, mats, shaded, cull_enclosed, lod)

    def low_quality_lod(self) -> int:
        """Block size used by the viewer's low-quality mode: 2 for ordinary
        worlds, more for very large ones (keeps the mesh near 10^5 cells)."""
        return max(2, round((self.cell_count / 100_000) ** (1 / 3)))


def load_scene(path: str | Path) -> Scene:
    """Load a rule-based world file or a legacy growth-model file."""
    data = read_json(path)
    fmt = data.get("format") if isinstance(data, dict) else None
    name = Path(path).name
    if fmt == "world-generator-world/2":
        return Scene.from_world(World.from_dict(data), title=name)
    if isinstance(data, dict) and "world" in data and "dimensions" in data and "channels" not in data:
        return Scene.from_worldmap(WorldMap.load(path), title=f"{name} (legacy)")
    if fmt == "world-generator-world/1":
        raise ValueError(f"{name}: version-2.0 world files cannot be loaded; regenerate the world")
    raise ValueError(f"{name}: not a world file (unknown format {fmt!r})")


# --------------------------------------------------------------------------
# Mesh: visible faces merged into strips along z
# --------------------------------------------------------------------------
class Strip(NamedTuple):
    """A run of drawn cells ``(x, y, z0..z1)`` sharing one material."""

    x: int
    y: int
    z0: int
    z1: int          # inclusive
    mat: int         # material index (1-based)
    faces: int       # bitmask over FACE_BITS of faces to draw


@dataclass
class Mesh:
    dimensions: tuple[int, int, int]            # in mesh cells (after downsampling)
    materials: list[Material]
    scale: int = 1                              # world cells per mesh cell
    columns: list[list[list[Strip] | None]] = field(default_factory=list)  # columns[x][y], sorted by z0
    face_colors: list[tuple[str, ...]] = field(default_factory=list)  # [mat][face] -> colour
    strip_count: int = 0
    face_count: int = 0
    cell_count: int = 0          # drawn cells (with at least one face)

    @property
    def empty(self) -> bool:
        return self.strip_count == 0

    def strips(self) -> Iterator[Strip]:
        for plane in self.columns:
            for col in plane:
                if col:
                    yield from col


def _bit_mask(dimensions: tuple[int, int, int], axis: int, exclude_first: bool) -> int:
    """Integer with one bit per cell, set where the cell's coordinate on
    ``axis`` is not the first (``exclude_first``) or not the last one."""
    X, Y, Z = dimensions
    if axis == 2:                                   # z: pattern repeats every row
        row = ["1"] * Z
        row[Z - 1 if exclude_first else 0] = "0"    # string index 0 is the highest bit
        return int("".join(row) * (X * Y), 2)
    if axis == 1:                                   # y: whole rows
        rows = ["1" * Z] * Y
        rows[Y - 1 if exclude_first else 0] = "0" * Z
        return int("".join(rows) * X, 2)
    raise ValueError("axis must be 1 or 2")


def exterior_empty(dimensions: tuple[int, int, int], cells: bytearray) -> bytearray:
    """1 for every non-drawn cell that can be reached from outside the world
    through non-drawn cells (6-connectivity), else 0.

    Implemented as a parallel flood fill on Python integers: one bit per
    cell, expanded by one layer per iteration with six shifts. A few hundred
    iterations of big-integer arithmetic are far faster than a cell-by-cell
    search in Python.
    """
    X, Y, Z = dimensions
    n = X * Y * Z
    YZ = Y * Z
    # Bit i <-> cell i; int("...", 2) reads the highest bit first, so reverse.
    empty = int(bytes(cells).translate(_EMPTY_TABLE)[::-1].decode("ascii"), 2)
    if empty == 0:
        return bytearray(n)
    all_bits = (1 << n) - 1
    not_first_z = _bit_mask(dimensions, 2, True)
    not_last_z = _bit_mask(dimensions, 2, False)
    not_first_y = _bit_mask(dimensions, 1, True)
    not_last_y = _bit_mask(dimensions, 1, False)
    # Seeds: empty cells on the six faces of the world box.
    boundary = ((all_bits ^ (not_first_z & not_last_z & not_first_y & not_last_y))
                | ((1 << YZ) - 1) | (((1 << YZ) - 1) << (n - YZ)))
    reach = empty & boundary
    while True:
        grown = (reach
                 | ((reach << 1) & not_first_z) | ((reach >> 1) & not_last_z)
                 | ((reach << Z) & not_first_y) | ((reach >> Z) & not_last_y)
                 | ((reach << YZ) & all_bits) | (reach >> YZ)) & empty
        if grown == reach:
            break
        reach = grown
    bits = format(reach, f"0{n}b")[::-1].encode("ascii")   # cell i at index i
    return bytearray(bits.translate(_BIT_TABLE))


_EMPTY_TABLE = bytes.maketrans(bytes(range(256)), b"1" + b"0" * 255)   # 0 -> "1", else "0"
_BIT_TABLE = bytes.maketrans(b"01", b"\x00\x01")
_SEE_TABLE = bytes.maketrans(bytes(range(256)), b"\x01" + b"\x00" * 255)   # 0 -> 1, else 0
_POPCOUNT = [sum((i >> b) & 1 for b in range(6)) for i in range(64)]   # int.bit_count needs 3.10


def downsample(dimensions: tuple[int, int, int], cells: bytearray,
               factor: int) -> tuple[tuple[int, int, int], bytearray]:
    """Merge ``factor³`` blocks into single cells (majority non-empty material).

    A block is drawn if at least one of its cells is drawn, so thin features
    survive (they get thicker) rather than vanish.
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    X, Y, Z = dimensions
    if factor == 1:
        return dimensions, bytearray(cells)
    X2, Y2, Z2 = (-(-X // factor), -(-Y // factor), -(-Z // factor))
    out = bytearray(X2 * Y2 * Z2)
    for bx in range(X2):
        xs = range(bx * factor, min(X, bx * factor + factor))
        for by in range(Y2):
            ys = range(by * factor, min(Y, by * factor + factor))
            rows = [cells[(x * Y + y) * Z:(x * Y + y) * Z + Z] for x in xs for y in ys]
            if not any(rows):
                continue
            obase = (bx * Y2 + by) * Z2
            for bz in range(Z2):
                z0 = bz * factor
                z1 = min(Z, z0 + factor)
                values = [v for row in rows for v in row[z0:z1] if v]
                if values:
                    out[obase + bz] = max(sorted(set(values)), key=values.count)   # ties: lowest id
    return (X2, Y2, Z2), out


def build_mesh(dimensions: tuple[int, int, int], cells: bytearray, materials: list[Material],
               shaded: bool = True, cull_enclosed: bool = True, scale: int = 1) -> Mesh:
    """Merge the faces of the drawn cells into z-strips.

    ``cull_enclosed`` drops faces that border empty space not connected to
    the outside of the world (they can never be seen). ``scale`` is recorded
    as the world size of one cell (see :func:`downsample`).
    """
    X, Y, Z = dimensions
    YZ = Y * Z
    mesh = Mesh(dimensions, materials, scale)
    mesh.face_colors = [()] + [
        tuple(shade(m.color, FACE_SHADE[f]) if shaded else m.color for f in range(6))
        for m in materials
    ]
    # see[i] == 1 when cell i is see-through (exposes the faces next to it).
    if cull_enclosed:
        see = exterior_empty(dimensions, cells)
    else:
        see = bytearray(bytes(cells).translate(_SEE_TABLE))
    full_row = bytes([1]) * Z         # outside the world: everything is see-through
    empty_row = bytes(Z)
    bit_px, bit_nx, bit_py, bit_ny, bit_pz, bit_nz = FACE_BITS
    columns: list[list[list[Strip] | None]] = [[None] * Y for _ in range(X)]
    mesh.columns = columns
    strips = faces = drawn = 0

    for x in range(X):
        plane = columns[x]
        for y in range(Y):
            base = (x * Y + y) * Z
            row = cells[base:base + Z]
            if row == empty_row:
                continue
            see_px = see[base + YZ:base + YZ + Z] if x + 1 < X else full_row
            see_nx = see[base - YZ:base - YZ + Z] if x > 0 else full_row
            see_py = see[base + Z:base + 2 * Z] if y + 1 < Y else full_row
            see_ny = see[base - Z:base] if y > 0 else full_row
            see_row = see[base:base + Z]
            col: list[Strip] = []
            z = 0
            while z < Z:
                m = row[z]
                if not m:
                    z += 1
                    continue
                z0 = z
                z += 1
                while z < Z and row[z] == m:
                    z += 1
                z1 = z - 1
                # A side face is drawn if any cell of the run exposes it.
                f = 0
                if any(see_px[z0:z]):
                    f |= bit_px
                if any(see_nx[z0:z]):
                    f |= bit_nx
                if any(see_py[z0:z]):
                    f |= bit_py
                if any(see_ny[z0:z]):
                    f |= bit_ny
                if z1 == Z - 1 or see_row[z1 + 1]:
                    f |= bit_pz
                if z0 == 0 or see_row[z0 - 1]:
                    f |= bit_nz
                if not f:
                    continue                      # fully enclosed run: nothing to draw
                col.append(Strip(x, y, z0, z1, m, f))
                strips += 1
                faces += _POPCOUNT[f]
                drawn += z1 - z0 + 1
            if col:
                plane[y] = col
    mesh.strip_count, mesh.face_count, mesh.cell_count = strips, faces, drawn
    return mesh


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
@dataclass
class Camera:
    """Orbit / fly camera.

    ``yaw`` rotates around the vertical axis (degrees, any value), ``pitch``
    is the angle above the horizon (degrees, clamped to +-89; positive looks
    down onto the world), ``zoom`` is pixels per world cell at the target,
    and ``target`` is the world point shown at the screen centre. In
    perspective mode the camera sits ``distance`` cells away from the target.

    In *fly* mode (``mode == "fly"``, perspective only) the same state is
    interpreted from the camera's point of view: :meth:`look` turns the
    camera in place (the target moves), :meth:`fly` moves the camera along
    its own axes, and the mouse wheel moves it forward / back.
    """

    yaw: float = 35.0
    pitch: float = 30.0
    zoom: float = 8.0
    target: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    perspective: bool = False
    distance: float = 120.0
    mode: str = "orbit"

    MIN_ZOOM = 0.25
    MAX_ZOOM = 200.0

    def clamp(self) -> None:
        self.pitch = max(-89.0, min(89.0, self.pitch))
        self.yaw %= 360.0
        self.zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom))
        self.distance = max(1.0, self.distance)

    def basis(self) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        """Unit vectors ``(right, up, forward)`` in world coordinates."""
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        forward = (-cp * sy, -sp, -cp * cy)          # from the camera towards the target
        right = (cy, 0.0, -sy)
        up = (right[1] * forward[2] - right[2] * forward[1],
              right[2] * forward[0] - right[0] * forward[2],
              right[0] * forward[1] - right[1] * forward[0])
        return right, up, forward

    def position(self) -> tuple[float, float, float]:
        """Camera position (perspective); for orthographic ordering a point
        very far behind the target along the view direction is used."""
        _, _, f = self.basis()
        d = self.distance if self.perspective else 1.0e7
        tx, ty, tz = self.target
        return tx - f[0] * d, ty - f[1] * d, tz - f[2] * d

    # -- interaction helpers ------------------------------------------------
    def orbit(self, dyaw: float, dpitch: float) -> None:
        self.yaw += dyaw
        self.pitch += dpitch
        self.clamp()

    def zoom_by(self, factor: float) -> None:
        self.zoom *= factor
        self.clamp()

    def zoom_at(self, factor: float, dx: float, dy: float) -> None:
        """Zoom by ``factor`` keeping the world point that is ``(dx, dy)``
        pixels from the screen centre fixed on screen."""
        before = self.zoom
        self.zoom_by(factor)
        k = self.zoom / before
        self.pan_pixels((1 - k) * dx, (1 - k) * dy)

    def move(self, dright: float, dup: float, dforward: float) -> None:
        """Move the target by camera-relative amounts (in cells). ``dforward``
        moves along the horizontal projection of the view direction so that
        W/S walk across the world rather than into the ground."""
        r, _, f = self.basis()
        hx, hz = f[0], f[2]
        n = math.hypot(hx, hz) or 1.0
        hx, hz = hx / n, hz / n
        self.target[0] += r[0] * dright + hx * dforward
        self.target[1] += dup
        self.target[2] += r[2] * dright + hz * dforward

    # -- fly mode --------------------------------------------------------
    def look(self, dyaw: float, dpitch: float) -> None:
        """Turn the camera in place (fly mode): the eye stays, the target moves."""
        eye = self.position()
        self.yaw += dyaw
        self.pitch += dpitch
        self.clamp()
        _, _, f = self.basis()
        d = self.distance if self.perspective else 1.0e7
        self.target = [eye[i] + f[i] * d for i in range(3)]

    def fly(self, dright: float, dup: float, dforward: float) -> None:
        """Move the camera (and its target) along its own right / up-axis /
        forward directions, including the vertical part of 'forward'."""
        r, _, f = self.basis()
        for i in range(3):
            self.target[i] += r[i] * dright + f[i] * dforward
        self.target[1] += dup

    def dolly(self, amount: float) -> None:
        """Move forward (positive) or back along the view direction."""
        self.fly(0.0, 0.0, amount)

    def pan_pixels(self, dx: float, dy: float) -> None:
        """Drag the world by screen pixels (moves the target in the view plane)."""
        r, u, _ = self.basis()
        s = 1.0 / self.zoom
        self.target[0] -= (r[0] * dx - u[0] * dy) * s
        self.target[1] -= (r[1] * dx - u[1] * dy) * s
        self.target[2] -= (r[2] * dx - u[2] * dy) * s

    def fit(self, dimensions: tuple[int, int, int], width: int, height: int) -> None:
        """Centre the world and choose a zoom that shows all of it."""
        X, Y, Z = dimensions
        self.target = [X / 2.0, Y / 2.0, Z / 2.0]
        diagonal = math.sqrt(X * X + Y * Y + Z * Z)
        self.zoom = max(self.MIN_ZOOM, 1.0 * min(width, height) / max(diagonal, 1.0))
        self.distance = 1.8 * diagonal
        self.clamp()


# --------------------------------------------------------------------------
# Rendering: mesh + camera -> polygons in painter's order
# --------------------------------------------------------------------------
Polygon = tuple  # (points: list[float] of 8 numbers, color: str)


def _axis_order(size: int, cam_coord: float) -> list[int]:
    """Slab indices sorted farthest-first by distance of the slab centre to
    the camera coordinate on that axis."""
    return sorted(range(size), key=lambda i: -abs(i + 0.5 - cam_coord))


def _column_order(col: list[Strip], czp: float) -> list[Strip]:
    """Strips of one column farthest-first along z (see module docstring)."""
    if czp <= col[0][2]:
        return col[::-1]                  # camera below every strip: high z is far
    if czp >= col[-1][3] + 1:
        return col                        # camera above every strip
    return sorted(col, key=lambda s: -(0.0 if s[2] + 0.5 <= czp <= s[3] + 0.5 else
                                       min(abs(s[2] + 0.5 - czp), abs(s[3] + 0.5 - czp))))


def render(mesh: Mesh, cam: Camera, width: int, height: int) -> list[Polygon]:
    """Project the mesh for ``cam`` into a ``width x height`` screen.

    Returns ``(points, colour)`` tuples in back-to-front order. All geometry
    is done in *mesh cell* units; the camera (which works in world cells) is
    converted with ``mesh.scale``.
    """
    X, Y, Z = mesh.dimensions
    scale = mesh.scale
    r, u, f = cam.basis()
    cxp, cyp, czp = (c / scale for c in cam.position())
    tx, ty, tz = (c / scale for c in cam.target)
    zoom = cam.zoom * scale
    half_w, half_h = width / 2.0, height / 2.0
    perspective = cam.perspective
    focal = cam.zoom * cam.distance          # scale-invariant
    near = 0.05 / scale
    face_colors = mesh.face_colors
    polys: list[Polygon] = []
    append = polys.append
    bit_px, bit_nx, bit_py, bit_ny, bit_pz, bit_nz = FACE_BITS

    # Orthographic projection is affine: screen = o + a*x + b*y + c*z.
    ax, ay, az = zoom * r[0], zoom * r[1], zoom * r[2]
    bx, by, bz = -zoom * u[0], -zoom * u[1], -zoom * u[2]
    ox = half_w - (ax * tx + ay * ty + az * tz)
    oy = half_h - (bx * tx + by * ty + bz * tz)

    rx, ry, rz = r
    ux, uy, uz = u
    fx, fy, fz = f

    # Per-polygon screen culling only pays off when the world does not fit
    # on screen; decide once per frame from the world's bounding box.
    cull = True
    if not perspective:
        box = [(ox + ax * px + ay * py + az * pz, oy + bx * px + by * py + bz * pz)
               for px in (0, X) for py in (0, Y) for pz in (0, Z)]
        cull = not all(0 <= sx <= width and 0 <= sy <= height for sx, sy in box)

    order_y = _axis_order(Y, cyp)
    columns = mesh.columns
    for x in _axis_order(X, cxp):
        plane = columns[x]
        x1 = x + 1
        vis_px = cxp > x1        # +x face visible when the camera is beyond it
        vis_nx = cxp < x
        oxx, oyx = ox + ax * x, oy + bx * x
        for y in order_y:
            col = plane[y]
            if col is None:
                continue
            y1 = y + 1
            vis_py = cyp > y1
            vis_ny = cyp < y
            oxy, oyy = oxx + ay * y, oyx + by * y
            if len(col) > 1:
                col = _column_order(col, czp)
            for _, _, z0, z1, mat, fb in col:
                z1 += 1
                colors = face_colors[mat]
                if perspective:
                    # Depth and the two screen-axis dot products are affine in
                    # the corner offsets, so compute them for the base corner
                    # and add per-axis deltas; then one division per corner.
                    qx, qy, qz = x - cxp, y - cyp, z0 - czp
                    d0 = qx * fx + qy * fy + qz * fz
                    r0 = qx * rx + qy * ry + qz * rz
                    u0 = qx * ux + qy * uy + qz * uz
                    length = z1 - z0
                    fl, rl, ul = fz * length, rz * length, uz * length
                    d000, d100, d010, d110 = d0, d0 + fx, d0 + fy, d0 + fx + fy
                    d001, d101, d011, d111 = d000 + fl, d100 + fl, d010 + fl, d110 + fl
                    if min(d000, d100, d010, d110, d001, d101, d011, d111) < near:
                        continue                      # (partly) behind the camera
                    s000, s100, s010, s110 = focal / d000, focal / d100, focal / d010, focal / d110
                    s001, s101, s011, s111 = focal / d001, focal / d101, focal / d011, focal / d111
                    r100, r010, r110 = r0 + rx, r0 + ry, r0 + rx + ry
                    u100, u010, u110 = u0 + ux, u0 + uy, u0 + ux + uy
                    c000 = (half_w + s000 * r0, half_h - s000 * u0)
                    c100 = (half_w + s100 * r100, half_h - s100 * u100)
                    c010 = (half_w + s010 * r010, half_h - s010 * u010)
                    c110 = (half_w + s110 * r110, half_h - s110 * u110)
                    c001 = (half_w + s001 * (r0 + rl), half_h - s001 * (u0 + ul))
                    c101 = (half_w + s101 * (r100 + rl), half_h - s101 * (u100 + ul))
                    c011 = (half_w + s011 * (r010 + rl), half_h - s011 * (u010 + ul))
                    c111 = (half_w + s111 * (r110 + rl), half_h - s111 * (u110 + ul))
                else:
                    sx, sy = oxy + az * z0, oyy + bz * z0
                    dzx, dzy = az * (z1 - z0), bz * (z1 - z0)
                    c000 = (sx, sy)
                    c100 = (sx + ax, sy + bx)
                    c010 = (sx + ay, sy + by)
                    c110 = (sx + ax + ay, sy + bx + by)
                    c001 = (sx + dzx, sy + dzy)
                    c101 = (sx + ax + dzx, sy + bx + dzy)
                    c011 = (sx + ay + dzx, sy + by + dzy)
                    c111 = (sx + ax + ay + dzx, sy + bx + by + dzy)
                quads = []
                if fb & bit_py and vis_py:
                    quads.append((PY, c010, c110, c111, c011))
                if fb & bit_ny and vis_ny:
                    quads.append((NY, c000, c001, c101, c100))
                if fb & bit_px and vis_px:
                    quads.append((PX, c100, c101, c111, c110))
                if fb & bit_nx and vis_nx:
                    quads.append((NX, c000, c010, c011, c001))
                if fb & bit_pz and czp > z1:
                    quads.append((PZ, c001, c011, c111, c101))
                if fb & bit_nz and czp < z0:
                    quads.append((NZ, c000, c100, c110, c010))
                for direction, (x0s, y0s), (x1s, y1s), (x2s, y2s), (x3s, y3s) in quads:
                    if cull:
                        if max(x0s, x1s, x2s, x3s) < 0 or min(x0s, x1s, x2s, x3s) > width:
                            continue
                        if max(y0s, y1s, y2s, y3s) < 0 or min(y0s, y1s, y2s, y3s) > height:
                            continue
                    append(([x0s, y0s, x1s, y1s, x2s, y2s, x3s, y3s], colors[direction]))
    return polys
