"""The :class:`World` container: a 3-D grid with several integer values
("channels") per cell, plus a 2-D surface heightmap.

Coordinates
-----------
``x`` and ``z`` are horizontal, ``y`` is vertical with ``y = 0`` at the
bottom. All grids are flat :mod:`array` objects of signed 16-bit integers:

* cell ``(x, y, z)`` lives at index ``(x * Y + y) * Z + z``
  (:meth:`World.index`), so a vertical column is a slice with stride ``Z``;
* heightmap entry ``(x, z)`` lives at index ``x * Z + z``.

Channels
--------
Every cell has one value per channel (see :data:`CHANNELS`):

``depth``
    The depth type (stratum) id from the rule set, or ``AIR_ID`` (0) for
    every cell above the surface (including sea cells).
``cave``
    ``1`` if the cell below the surface is a void (hollowed out by the cave
    stage or turned into a liquid pocket), else ``0``.
``liquid``
    The liquid id from the rule set filling this cell, or ``NO_LIQUID`` (0).
    Only non-solid cells (air above the surface, or ``cave == 1``) hold liquid.
``ore``
    The ore id from the rule set, or ``0`` for none. Ores only occur in solid
    cells (``depth > 0`` and ``cave == 0``).
``structure``
    The id of the structure rule that placed the cell, or ``0`` for natural
    cells. In the viewer's structure-editing worlds every cell that belongs
    to the structure has ``1`` here (explicit air included).

A cell is *solid* iff ``depth > 0 and cave == 0``. More aspects (moisture,
temperature, biome, ...) can be added later as further channels without
changing the storage model.
"""

from __future__ import annotations

import random
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from .rules import AIR_ID, NO_LIQUID, RulesError, RuleSet, parse_rules
from .storage import WorldFileError, read_json, write_json

CHANNELS = ("depth", "cave", "liquid", "ore", "structure")
OPTIONAL_CHANNELS = ("structure",)      # absent in files written before structures existed
WORLD_FORMAT_TAG = "world-generator-world/2"


@dataclass
class WorldStats:
    """Summary of a world's contents, produced by :meth:`World.stats`."""

    dimensions: tuple[int, int, int]
    surface_min: int
    surface_max: int
    surface_mean: float
    air: int                                     # cells above the surface (sea included)
    below_surface: int                           # cells at or below the surface
    caves: int                                   # void cells below the surface (liquid-filled included)
    liquid_cells: int                            # cells holding any liquid
    depth_types: dict[str, int] = field(default_factory=dict)   # cells per stratum (voids included)
    liquids: dict[str, int] = field(default_factory=dict)       # cells per liquid
    ores: dict[str, int] = field(default_factory=dict)          # cells per ore
    structures: dict[str, int] = field(default_factory=dict)    # cells per structure rule

    @property
    def solid(self) -> int:
        """Solid rock cells (below the surface and not void)."""
        return self.below_surface - self.caves

    def format(self) -> str:
        x, y, z = self.dimensions
        total = x * y * z
        solid = max(self.solid, 1)
        lines = [
            f"world {x}x{y}x{z} = {total} cells",
            (f"surface y: min {self.surface_min}, max {self.surface_max}, "
             f"mean {self.surface_mean:.1f}"),
            (f"air {self.air}, below surface {self.below_surface} "
             f"(solid {self.solid}, void {self.caves} = "
             f"{100 * self.caves / max(self.below_surface, 1):.1f}%), "
             f"liquid-filled cells {self.liquid_cells}"),
            "depth types:",
        ]
        for name, n in self.depth_types.items():
            lines.append(f"  {name:<16} {n:>10}  ({100 * n / max(total, 1):5.1f}% of world)")
        lines.append("liquids:")
        if not self.liquids:
            lines.append("  (none defined)")
        for name, n in self.liquids.items():
            lines.append(f"  {name:<16} {n:>10}  ({100 * n / max(total, 1):5.2f}% of world)")
        lines.append("ores:")
        if not self.ores:
            lines.append("  (none defined)")
        for name, n in self.ores.items():
            lines.append(f"  {name:<16} {n:>10}  ({100 * n / solid:5.2f}% of solid)")
        if self.structures:
            lines.append("structures (cells):")
            for name, n in self.structures.items():
                lines.append(f"  {name:<16} {n:>10}")
        return "\n".join(lines)


class World:
    """A generated (or loadable) world.

    Args:
        rules:   the :class:`~world_generator.rules.RuleSet` to generate with.
        x, y, z: grid size; ``None`` uses the rule set's ``dimensions``.
        seed:    seed for all randomness in :meth:`generate`.
    """

    def __init__(self, rules: RuleSet, x: int | None = None, y: int | None = None,
                 z: int | None = None, seed: int | None = None, validate_terrain: bool = True):
        rx, ry, rz = rules.dimensions
        self.x = rx if x is None else x
        self.y = ry if y is None else y
        self.z = rz if z is None else z
        if self.x < 1 or self.y < 1 or self.z < 1:
            raise ValueError(f"dimensions must be >= 1, got ({self.x}, {self.y}, {self.z})")
        if validate_terrain and self.y < 2:
            raise ValueError(f"the world height must be >= 2, got {self.y}")
        if validate_terrain and rules.terrain.base_height >= self.y:
            raise ValueError(f"terrain base_height {rules.terrain.base_height} does not "
                             f"fit in a world of height {self.y}")
        self.rules = rules
        self.seed = seed
        self.generated = False
        n = self.x * self.y * self.z
        self.heightmap: array = array("h", [0]) * (self.x * self.z)
        self.channels: dict[str, array] = {name: array("h", [0]) * n for name in CHANNELS}

    # ------------------------------------------------------------- geometry
    @property
    def dimensions(self) -> tuple[int, int, int]:
        return self.x, self.y, self.z

    @property
    def cell_count(self) -> int:
        return self.x * self.y * self.z

    def index(self, x: int, y: int, z: int) -> int:
        """Flat index of cell ``(x, y, z)``; raises ``IndexError`` when outside."""
        if not (0 <= x < self.x and 0 <= y < self.y and 0 <= z < self.z):
            raise IndexError(f"cell ({x}, {y}, {z}) outside world {self.dimensions}")
        return (x * self.y + y) * self.z + z

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        return 0 <= x < self.x and 0 <= y < self.y and 0 <= z < self.z

    def height_at(self, x: int, z: int) -> int:
        """Surface ``y`` of column ``(x, z)`` (the topmost solid cell)."""
        return self.heightmap[x * self.z + z]

    def get(self, channel: str, x: int, y: int, z: int) -> int:
        return self.channels[channel][self.index(x, y, z)]

    def set(self, channel: str, x: int, y: int, z: int, value: int) -> None:
        self.channels[channel][self.index(x, y, z)] = value

    def cell(self, x: int, y: int, z: int) -> dict[str, int]:
        """All channel values of one cell as a dictionary."""
        i = self.index(x, y, z)
        return {name: grid[i] for name, grid in self.channels.items()}

    def is_solid(self, x: int, y: int, z: int) -> bool:
        i = self.index(x, y, z)
        return self.channels["depth"][i] > 0 and not self.channels["cave"][i]

    def depth_below_surface(self, x: int, y: int, z: int) -> int:
        """Depth of ``(x, y, z)`` below its column's surface (negative above it)."""
        return self.height_at(x, z) - y

    # ----------------------------------------------------------- generation
    def generate(self) -> WorldStats:
        """Run the full pipeline from the rule set and return statistics.

        Generation is deterministic for a given rule set, size and seed.
        Calling it again regenerates the same world (the random generator is
        re-created from the seed each time).
        """
        # Local import: generation.py imports World, so a module-level import
        # here would be circular.
        from .generation import generate_world

        generate_world(self, random.Random(self.seed))
        self.generated = True
        return self.stats()

    # ---------------------------------------------------------------- stats
    def stats(self) -> WorldStats:
        depth = self.channels["depth"]
        cave = self.channels["cave"]
        liquid = self.channels["liquid"]
        ore = self.channels["ore"]

        def histogram(grid) -> dict[int, int]:
            counts: dict[int, int] = {}
            for v in grid:
                counts[v] = counts.get(v, 0) + 1
            return counts

        depth_counts = histogram(depth)
        liquid_counts = histogram(liquid)
        ore_counts = histogram(ore)
        structure_counts = histogram(self.channels["structure"])

        air = depth_counts.get(AIR_ID, 0)
        heights = list(self.heightmap)
        return WorldStats(
            dimensions=self.dimensions,
            surface_min=min(heights), surface_max=max(heights),
            surface_mean=sum(heights) / len(heights),
            air=air,
            below_surface=self.cell_count - air,
            caves=cave.count(1),
            liquid_cells=self.cell_count - liquid_counts.get(NO_LIQUID, 0),
            depth_types={dt.name: depth_counts.get(dt.id, 0) for dt in self.rules.depth_types},
            liquids={lq.name: liquid_counts.get(lq.id, 0) for lq in self.rules.liquids},
            ores={o.name: ore_counts.get(o.id, 0) for o in self.rules.ores},
            structures={st.name: structure_counts.get(st.id, 0) for st in self.rules.structures},
        )

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        """JSON-serialisable representation (rule set embedded, flat channels)."""
        return {
            "format": WORLD_FORMAT_TAG,
            "dimensions": list(self.dimensions),
            "seed": self.seed,
            "rules": self.rules.raw,
            "heightmap": list(self.heightmap),
            "channels": {name: list(grid) for name, grid in self.channels.items()},
        }

    @classmethod
    def from_dict(cls, data: object) -> World:
        if not isinstance(data, dict):
            raise WorldFileError("top-level JSON value must be an object")
        if data.get("format") != WORLD_FORMAT_TAG:
            raise WorldFileError(f"'format' must be {WORLD_FORMAT_TAG!r}, "
                                 f"got {data.get('format')!r} (older world files cannot "
                                 f"be loaded; regenerate them with their seed)")
        dims = data.get("dimensions")
        if (not isinstance(dims, list) or len(dims) != 3
                or not all(isinstance(d, int) and not isinstance(d, bool) for d in dims)):
            raise WorldFileError("'dimensions' must be a list of three integers")
        try:
            rules = parse_rules(data.get("rules"))
        except RulesError as exc:
            raise WorldFileError(f"embedded rules invalid: {exc}") from exc
        seed = data.get("seed")
        if seed is not None and not (isinstance(seed, int) and not isinstance(seed, bool)):
            raise WorldFileError("'seed' must be an integer or null")
        try:
            world = cls(rules, *dims, seed=seed, validate_terrain=False)
        except ValueError as exc:
            raise WorldFileError(str(exc)) from exc

        def load_array(values: object, length: int, what: str) -> array:
            if not isinstance(values, list) or len(values) != length:
                raise WorldFileError(f"'{what}' must be a list of {length} integers")
            try:
                return array("h", values)
            except (TypeError, OverflowError) as exc:
                raise WorldFileError(f"'{what}' contains a non-integer or out-of-range value") from exc

        world.heightmap = load_array(data.get("heightmap"), world.x * world.z, "heightmap")
        channels = data.get("channels")
        if not isinstance(channels, dict):
            raise WorldFileError("'channels' must be an object")
        for name in CHANNELS:
            if name in OPTIONAL_CHANNELS and name not in channels:
                continue                                   # older file: stays all zero
            world.channels[name] = load_array(channels.get(name), world.cell_count,
                                              f"channels.{name}")
        world.generated = True
        return world

    def save(self, path: str | Path) -> None:
        """Write the world as JSON (the rule set is embedded, so the file is
        self-describing)."""
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> World:
        """Load a world written by :meth:`save`.

        Raises:
            WorldFileError: if the file is unreadable, malformed or inconsistent.
        """
        try:
            data = read_json(path)
        except ValueError as exc:
            raise WorldFileError(str(exc)) from exc
        try:
            return cls.from_dict(data)
        except WorldFileError as exc:
            raise WorldFileError(f"{path}: {exc}") from exc
