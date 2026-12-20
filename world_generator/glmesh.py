"""numpy mesh generation for the OpenGL viewer (``scripts/world_viewer.py``).

The Tk viewer (:mod:`world_generator.viewer3d`) has to keep polygon counts
low and draw them back to front in Python. A GPU needs neither: it wants
*all* visible faces as one big vertex buffer and sorts them itself with a
depth buffer. This module produces exactly that, with numpy and no Python
loop over cells:

1. :func:`material_grid` - the per-cell material index as a 3-D ``uint8``
   array (same meaning as :meth:`Scene.cell_materials`, but vectorised).
2. :func:`downsample_grid` - the low-quality level of detail (majority
   material per block).
3. :func:`build_arrays` - for each of the six face directions, the faces
   between a drawn cell and see-through space are found with array shifts,
   runs of equal faces along one axis are merged into single rectangles
   (run-length encoding with ``diff``), and the rectangles become four
   vertices + six indices each.

Worker entry points (:func:`worker_load`, :func:`worker_faces`,
:func:`worker_generate`) take a *file path* rather than objects so the viewer
can run them in separate processes: each worker loads and caches the world
itself, and several workers can build different face directions of the same
mesh at the same time.

Requires numpy; the rest of the package does not.
"""

from __future__ import annotations

import os
import random
import tempfile
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rules import RuleSet, load_rules
from .storage import read_json
from .viewer3d import FACE_SHADE, Material, Scene, exterior_empty, load_scene, shade
from .world import World
from .worldmap import WorldMap

# Per direction: axis of the normal, plane offset (1 for +, 0 for -), the
# axis along which equal faces are merged, and the remaining in-plane axis.
_DIRECTIONS = (
    (0, 1, 2, 1),   # +x: normal x, plane x+1, runs along z, other axis y
    (0, 0, 2, 1),   # -x
    (1, 1, 2, 0),   # +y: runs along z, other axis x
    (1, 0, 2, 0),   # -y
    (2, 1, 1, 0),   # +z: runs along y, other axis x
    (2, 0, 1, 0),   # -z
)
_SHIFT = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass
class GLMeshData:
    """Vertex data ready for upload: ``positions`` (n, 3) float32 in world
    cells, ``colors`` (n, 3) uint8, ``indices`` (m,) uint32 (triangles)."""

    positions: np.ndarray
    colors: np.ndarray
    indices: np.ndarray
    face_count: int
    scale: int = 1

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    @classmethod
    def empty(cls, scale: int = 1) -> GLMeshData:
        return cls(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                   np.zeros((0,), np.uint32), 0, scale)

    @classmethod
    def concat(cls, parts: list[GLMeshData]) -> GLMeshData:
        parts = [p for p in parts if p.face_count]
        if not parts:
            return cls.empty()
        offsets = np.cumsum([0] + [p.vertex_count for p in parts[:-1]])
        return cls(np.concatenate([p.positions for p in parts]),
                   np.concatenate([p.colors for p in parts]),
                   np.concatenate([p.indices + o for p, o in zip(parts, offsets)]).astype(np.uint32),
                   sum(p.face_count for p in parts), parts[0].scale)


# --------------------------------------------------------------------------
# grids
# --------------------------------------------------------------------------
def _lut(mapping: dict[int, int], size: int) -> np.ndarray:
    table = np.zeros(max(size, 1), np.uint8)
    for k, v in mapping.items():
        if 0 <= k < size:
            table[k] = v
    return table


def material_grid(scene: Scene, view: str, y_clip: int | None = None) -> tuple[np.ndarray, list[Material]]:
    """Material index per cell as a ``(X, Y, Z)`` uint8 array (0 = not drawn)."""
    mats, maps = scene.materials(view)
    X, Y, Z = scene.dimensions

    def channel(name: str) -> np.ndarray:
        return np.frombuffer(scene.channels[name], dtype=np.int16).reshape(X, Y, Z)

    if scene.rules is None:
        h = channel("height").astype(np.int32)
        grid = np.clip(h, 0, 5).astype(np.uint8)
    else:
        depth, cave, liquid, ore, structure = (channel(c) for c in ("depth", "cave", "liquid", "ore", "structure"))
        size = int(max(depth.max(initial=0), liquid.max(initial=0), ore.max(initial=0),
                       structure.max(initial=0))) + 1
        dlut = _lut(maps.get("depth", {}), size)
        llut = _lut(maps.get("liquid", {}), size)
        olut = _lut(maps.get("ore", {}), size)
        dep = np.clip(depth, 0, size - 1)
        liq = np.clip(liquid, 0, size - 1)
        if view == "composite":
            grid = np.where(liq > 0, llut[liq], np.where(cave > 0, 0, dlut[dep])).astype(np.uint8)
        elif view == "depth":
            grid = dlut[dep]
        elif view == "cave":
            grid = (cave > 0).astype(np.uint8)
        elif view == "liquid":
            grid = llut[liq]
        elif view == "ore":
            grid = olut[np.clip(ore, 0, size - 1)]
        elif view == "structure":
            slut = _lut(maps.get("structure", {}), size)
            carved = maps["carved"][1]
            st = np.clip(structure, 0, size - 1)
            grid = np.where(st > 0, np.where((depth <= 0) & (liquid == 0), carved, slut[st]), 0).astype(np.uint8)
        else:
            raise ValueError(f"unknown view {view!r}")
    grid = np.ascontiguousarray(grid, dtype=np.uint8)
    if y_clip is not None and y_clip < Y - 1:
        grid = grid.copy()
        grid[:, max(0, y_clip + 1):, :] = 0
    return grid, mats


def downsample_grid(grid: np.ndarray, factor: int) -> np.ndarray:
    """Majority non-empty material per ``factor³`` block (same rule as
    :func:`world_generator.viewer3d.downsample`)."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return grid
    X, Y, Z = grid.shape
    X2, Y2, Z2 = (-(-X // factor), -(-Y // factor), -(-Z // factor))
    padded = np.zeros((X2 * factor, Y2 * factor, Z2 * factor), np.uint8)
    padded[:X, :Y, :Z] = grid
    blocks = padded.reshape(X2, factor, Y2, factor, Z2, factor).transpose(0, 2, 4, 1, 3, 5)
    blocks = blocks.reshape(X2, Y2, Z2, factor ** 3)
    materials = [int(m) for m in np.unique(blocks) if m]
    if not materials:
        return np.zeros((X2, Y2, Z2), np.uint8)
    counts = np.stack([(blocks == m).sum(axis=-1) for m in materials])      # (K, X2, Y2, Z2)
    best = np.argmax(counts, axis=0)
    out = np.array(materials, np.uint8)[best]
    out[counts.max(axis=0) == 0] = 0
    return out


def face_colors(mats: list[Material], shaded: bool) -> np.ndarray:
    """``(K + 1, 6, 3)`` uint8 colour per material and face direction."""
    table = np.zeros((len(mats) + 1, 6, 3), np.uint8)
    for i, m in enumerate(mats, 1):
        for d in range(6):
            c = shade(m.color, FACE_SHADE[d]) if shaded else m.color
            table[i, d] = [int(c[j:j + 2], 16) for j in (1, 3, 5)]
    return table


def see_through(grid: np.ndarray, cull_enclosed: bool) -> np.ndarray:
    """Boolean grid of see-through cells (see :func:`viewer3d.exterior_empty`)."""
    if cull_enclosed:
        flat = exterior_empty(grid.shape, bytearray(grid.tobytes()))
        return np.frombuffer(bytes(flat), np.uint8).reshape(grid.shape).astype(bool)
    return grid == 0


# --------------------------------------------------------------------------
# faces -> vertex arrays
# --------------------------------------------------------------------------
def _runs(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encode non-zero values along the last axis.

    Returns ``(starts, ends, values)`` where ``starts``/``ends`` are ``(n, 3)``
    index arrays (``ends`` inclusive) in matching order."""
    nz = arr != 0
    same_prev = np.zeros_like(nz)
    same_prev[..., 1:] = arr[..., 1:] == arr[..., :-1]
    start = nz & ~same_prev
    same_next = np.zeros_like(nz)
    same_next[..., :-1] = same_prev[..., 1:]
    end = nz & ~same_next
    starts = np.argwhere(start)
    ends = np.argwhere(end)
    return starts, ends, arr[start]


def build_direction(grid: np.ndarray, see: np.ndarray, colors: np.ndarray, direction: int,
                    scale: int = 1) -> GLMeshData:
    """Faces of one direction as merged rectangles."""
    X, Y, Z = grid.shape
    normal, plane_offset, run_axis, other_axis = _DIRECTIONS[direction]
    dx, dy, dz = _SHIFT[direction]
    # Neighbour see-through grid; outside the world counts as see-through.
    padded = np.ones((X + 2, Y + 2, Z + 2), bool)
    padded[1:-1, 1:-1, 1:-1] = see
    neighbour = padded[1 + dx:X + 1 + dx, 1 + dy:Y + 1 + dy, 1 + dz:Z + 1 + dz]
    faces = np.where((grid != 0) & neighbour, grid, 0).astype(np.uint8)
    if not faces.any():
        return GLMeshData.empty(scale)

    arranged = np.moveaxis(faces, run_axis, -1)                # run axis last
    starts, ends, mats = _runs(np.ascontiguousarray(arranged))
    axes = [a for a in range(3) if a != run_axis] + [run_axis]
    n = len(starts)
    lo = np.empty((n, 3), np.float32)
    length = np.empty(n, np.float32)
    for col, axis in enumerate(axes):
        lo[:, axis] = starts[:, col]
    length[:] = ends[:, 2] - starts[:, 2] + 1
    lo[:, normal] += plane_offset

    e_run = np.zeros((n, 3), np.float32)
    e_run[:, run_axis] = length
    e_other = np.zeros((1, 3), np.float32)
    e_other[0, other_axis] = 1.0
    corners = np.stack([lo, lo + e_other, lo + e_other + e_run, lo + e_run], axis=1)   # (n, 4, 3)
    positions = (corners.reshape(-1, 3) * scale).astype(np.float32)
    cols = np.repeat(colors[mats, direction], 4, axis=0).astype(np.uint8)
    indices = (np.arange(n, dtype=np.uint32)[:, None] * 4
               + np.array([0, 1, 2, 0, 2, 3], np.uint32)).ravel()
    return GLMeshData(positions, cols, indices, n, scale)


def build_arrays(grid: np.ndarray, mats: list[Material], shaded: bool = True,
                 cull_enclosed: bool = True, scale: int = 1,
                 directions: tuple[int, ...] = tuple(range(6))) -> GLMeshData:
    """Vertex data for the drawn cells of ``grid`` (all six directions)."""
    colors = face_colors(mats, shaded)
    see = see_through(grid, cull_enclosed)
    parts = [build_direction(grid, see, colors, d, scale) for d in directions]
    out = GLMeshData.concat(parts)
    out.scale = scale
    return out


def build_gl_mesh(scene: Scene, view: str, y_clip: int | None = None, shaded: bool = True,
                  lod: int = 1, cull_enclosed: bool = True) -> GLMeshData:
    """Convenience: grid -> (downsample) -> arrays, in this process."""
    grid, mats = material_grid(scene, view, y_clip)
    if lod > 1:
        grid = downsample_grid(grid, lod)
    return build_arrays(grid, mats, shaded, cull_enclosed, lod)


# --------------------------------------------------------------------------
# worker-process entry points (path based, cached per process)
# --------------------------------------------------------------------------
_scene_cache: dict[str, list] = {}       # path -> [file key, Scene, number of edit-log entries applied]
_grid_cache: dict[tuple, tuple[np.ndarray, list[Material], np.ndarray]] = {}


def _cached_scene(path: str, edits: tuple = ()) -> Scene:
    """The world at ``path`` (loaded once per process) with the viewer's
    edit log replayed. ``edits`` is append-only; only new entries are
    applied. A changed file (saved world) discards everything."""
    st = os.stat(path)
    key = (st.st_mtime, st.st_size)
    cached = _scene_cache.get(path)
    if cached is None or cached[0] != key:
        _scene_cache.clear()              # one world per worker is plenty
        _grid_cache.clear()
        cached = _scene_cache[path] = [key, load_scene(path), 0]
    applied = cached[2]
    if len(edits) < applied:              # log restarted without a file change: replay from scratch
        cached[1] = load_scene(path)
        applied = 0
    if len(edits) > applied:
        channels = cached[1].channels
        for index, channel, value in edits[applied:]:
            channels[channel][index] = value
        cached[2] = len(edits)
        _grid_cache.clear()
    return cached[1]


def worker_channels(path: str) -> tuple[tuple[int, int, int], dict | None, int | None, array, dict[str, array]]:
    """Everything needed to edit the world in another process: dimensions,
    the raw rules, the seed, the heightmap and the channel arrays."""
    scene = _cached_scene(path)
    rules_raw = scene.rules.raw if scene.rules is not None else None
    seed = None
    if rules_raw is not None:
        try:
            seed = read_json(path).get("seed")
        except ValueError:
            seed = None
    return scene.dimensions, rules_raw, seed, scene.heightmap, scene.channels


@dataclass
class SceneInfo:
    """What the viewer's main process needs to know about a world."""

    path: str
    title: str
    dimensions: tuple[int, int, int]
    views: tuple[str, ...]
    rules_raw: dict | None
    cell_count: int
    low_quality_lod: int


def worker_load(path: str) -> SceneInfo:
    scene = _cached_scene(path)
    return SceneInfo(path, scene.title, scene.dimensions, scene.views,
                     scene.rules.raw if scene.rules is not None else None,
                     scene.cell_count, scene.low_quality_lod())


def worker_stats(path: str, edits: tuple = ()) -> str:
    """Formatted statistics of the (edited) world, for the viewer's info overlay."""
    scene = _cached_scene(path, edits)
    if scene.rules is None:
        X, Y, Z = scene.dimensions
        values = scene.channels["height"]
        drawn = sum(1 for v in values if v > 0)
        return (f"legacy growth model {X}x{Y}x{Z} = {X * Y * Z} cells\n"
                f"cells with a value > 0: {drawn}\nmax value: {max(values)}")
    world = World(scene.rules, *scene.dimensions)
    world.channels = scene.channels
    world.heightmap = scene.heightmap
    return world.stats().format()


def worker_faces(path: str, view: str, y_clip: int | None, shaded: bool, lod: int,
                 cull_enclosed: bool, direction: int, edits: tuple = ()) -> GLMeshData:
    """One face direction of the mesh; grids are cached per process so the
    six directions of one mesh share the expensive preparation. ``edits``
    is the viewer's edit log (see :mod:`world_generator.editing`)."""
    scene = _cached_scene(path, edits)
    key = (path, view, y_clip, lod, cull_enclosed, len(edits))
    cached = _grid_cache.get(key)
    if cached is None:
        grid, mats = material_grid(scene, view, y_clip)
        if lod > 1:
            grid = downsample_grid(grid, lod)
        see = see_through(grid, cull_enclosed)
        if len(_grid_cache) > 4:
            _grid_cache.clear()
        _grid_cache[key] = cached = (grid, mats, see)
    grid, mats, see = cached
    return build_direction(grid, see, face_colors(mats, shaded), direction, lod)


@dataclass
class GenerateRequest:
    """Everything the console can generate, as one picklable request.

    ``kind`` is ``"rules"`` (a rule set: built-in name or path to a rules
    JSON file, any size, optional seed) or ``"legacy"`` (the original growth
    model with optional randomise passes). ``None`` sizes use the rule set's
    defaults; a ``None`` seed picks a random one. A future rule-set editor
    only has to write a rules file and pass its path as ``rules``.
    """

    kind: str = "rules"
    rules: str = "overworld"
    x: int | None = None
    y: int | None = None
    z: int | None = None
    seed: int | None = None
    randomise: int = 0
    offset: int = 1

    def validate(self) -> None:
        if self.kind not in ("rules", "legacy"):
            raise ValueError(f"unknown generation kind {self.kind!r}")
        for name, lo in (("x", 1), ("y", 2 if self.kind == "rules" else 1), ("z", 1)):
            v = getattr(self, name)
            if v is not None and v < lo:
                raise ValueError(f"{name} must be >= {lo}, got {v}")
        if self.randomise < 0 or self.offset < 0:
            raise ValueError("randomise passes and offset must be >= 0")


def rules_summary(spec: str) -> tuple[str, str, tuple[int, int, int], int]:
    """``(name, description, default dimensions, base_height)`` of a rule set
    given by built-in name or path (raises RulesError when invalid)."""
    rules: RuleSet = load_rules(spec)
    return rules.name, rules.description, rules.dimensions, rules.terrain.base_height


def worker_generate(request: GenerateRequest | str, seed: int | None = None,
                    dimensions: tuple[int | None, int | None, int | None] = (None, None, None),
                    directory: str | None = None) -> str:
    """Generate a world, save it to a JSON file in ``directory`` (default:
    the system temp directory) and return its path.

    ``request`` may also be a built-in rule set name (older call style) with
    ``seed`` and ``dimensions`` given separately.
    """
    if isinstance(request, str):
        request = GenerateRequest("rules", request, *dimensions, seed=seed)
    request.validate()
    if request.seed is None:
        request.seed = random.randrange(2 ** 31)
    folder = Path(directory or tempfile.gettempdir())
    folder.mkdir(parents=True, exist_ok=True)
    if request.kind == "legacy":
        x, y, z = request.x or 11, request.y or 11, request.z or 11
        wm = WorldMap(x, y, z, seed=request.seed)
        wm.generate()
        if request.randomise:
            wm.randomise(max_offset=request.offset, iterations=request.randomise)
        path = folder / f"legacy_{x}x{y}x{z}_seed{request.seed}.json"
        wm.save(path)
        return str(path)
    rules = load_rules(request.rules)          # built-in name or file path
    world = World(rules, request.x, request.y, request.z, seed=request.seed)
    world.generate()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in rules.name) or "world"
    path = folder / f"world_{safe}_{world.x}x{world.y}x{world.z}_seed{request.seed}.json"
    world.save(path)
    return str(path)


def timed(fn, *args):
    """Run ``fn(*args)`` and return ``(result, seconds)`` (for the status bar)."""
    t = time.perf_counter()
    return fn(*args), time.perf_counter() - t
