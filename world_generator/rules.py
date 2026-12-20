"""World generation rule sets: schema, validation and loading.

A rule set is a JSON document that tells the generator what a world looks
like: its default size, how the surface is shaped, which depth types
(strata) exist below the surface and how deep each reaches, where caverns
are hollowed out, which liquids fill seas, cave floors, the bottom of the
world or pockets inside the rock, which ores may spawn in which depth
types, and which structures (predefined groups of cells, see
:mod:`world_generator.structures`) are placed where. Materials marked
``structure_only`` (depth types, ores) or with liquid placement ``"none"``
never occur naturally and exist for structures. The full format is
documented in the README ("Rule files"); the validation in
:func:`parse_rules` is the authoritative definition.

Rule sets can be loaded by *name* (a file shipped in ``world_generator/rules/``)
or by *path* (any JSON file), see :func:`load_rules`.

Design notes
------------
* Parsing produces immutable dataclasses so a rule set cannot drift while a
  world is being generated. The original dictionary is kept in
  :attr:`RuleSet.raw` so it can be embedded verbatim in saved worlds.
* Every validation failure raises :class:`RulesError` with a message that
  names the offending key, so mistakes in hand-written files are easy to fix.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .structures import Structure, StructureError, load_structure

FORMAT_TAG = "world-generator-rules/2"
OLD_FORMAT_TAGS = ("world-generator-rules/1",)
BUILTIN_DIR = Path(__file__).parent / "rules"

MAX_ID = 32767          # channels are stored as signed 16-bit integers
AIR_ID = 0              # depth channel value above the surface
NO_LIQUID = 0           # liquid channel value for cells without liquid
LIQUID_PLACEMENTS = ("sea", "flood", "pools", "pockets", "none")
STRUCTURE_PLACEMENTS = ("surface", "underground", "cave_floor")


class RulesError(ValueError):
    """Raised when a rule file is missing, malformed or inconsistent."""


# --------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TerrainRules:
    """How the surface heightmap is produced."""

    generator: str          # "noise" or "flat"
    base_height: int        # mean surface y (flat: the surface y)
    amplitude: int          # noise: surface varies in [base - amplitude, base + amplitude]
    scale: float            # noise: size of the largest features, in cells
    octaves: int
    persistence: float
    lacunarity: float


@dataclass(frozen=True)
class CaveRules:
    """Parameters of the 3-D noise field used to hollow out caverns."""

    scale: float
    octaves: int
    persistence: float
    lacunarity: float
    char: str               # character for hollow cells in renderings


@dataclass(frozen=True)
class DepthType:
    """A stratum: all cells whose depth below the surface is in
    ``[depth_from, depth_to]`` (``depth_to`` ``None`` = down to the bottom)."""

    id: int
    name: str
    char: str
    depth_from: int
    depth_to: int | None
    cave_density: float     # fraction of the band's cells that are hollowed out
    color: str | None = None   # optional "#rrggbb" used by the 3-D viewer
    structure_only: bool = False   # no depth band: the material exists for structures (and editing)

    def contains(self, depth: int) -> bool:
        if self.structure_only:
            return False
        return depth >= self.depth_from and (self.depth_to is None or depth <= self.depth_to)


@dataclass(frozen=True)
class OreRule:
    """Where and how often one ore spawns."""

    id: int
    name: str
    char: str
    depth_types: tuple[str, ...]   # names of depth types the ore may occur in
    chance: float                  # probability that a vein *starts* in an eligible cell
    vein_size: int                 # maximum cells per vein (random walk)
    min_depth: int | None          # optional absolute depth-below-surface limits
    max_depth: int | None
    color: str | None = None       # optional "#rrggbb" used by the 3-D viewer
    structure_only: bool = False   # never spawns naturally; available to structures and editing

    def depth_ok(self, depth: int) -> bool:
        if self.min_depth is not None and depth < self.min_depth:
            return False
        return self.max_depth is None or depth <= self.max_depth


@dataclass(frozen=True)
class LiquidRule:
    """Where one liquid occurs. Which keys matter depends on ``placement``:

    ``sea``      fills air cells with ``y <= level`` (at most one sea per rule set)
    ``flood``    fills hollow (cave) cells with ``y <= level``, optionally only
                 in ``depth_types``
    ``pools``    collects on cave floors in ``depth_types``: every hollow cell
                 that rests on rock starts a pool with probability ``chance``;
                 the pool spreads over the floor up to ``size`` cells and
                 ``height`` layers
    ``pockets``  blobs encased in solid rock in ``depth_types``: every solid
                 cell starts a pocket with probability ``chance``; the pocket
                 grows to up to ``size`` cells and never touches a cave, the
                 surface or another liquid
    ``none``     never placed naturally; available to structures and editing
    """

    id: int
    name: str
    char: str
    placement: str
    level: int | None              # sea / flood
    depth_types: tuple[str, ...]   # pools / pockets (required), flood (optional)
    chance: float                  # pools / pockets
    size: int                      # pools / pockets: maximum cells per pool/pocket
    height: int                    # pools: maximum layers above the floor
    min_depth: int | None          # pockets: optional depth-below-surface limits
    max_depth: int | None
    color: str | None = None       # optional "#rrggbb" used by the 3-D viewer

    def depth_ok(self, depth: int) -> bool:
        if self.min_depth is not None and depth < self.min_depth:
            return False
        return self.max_depth is None or depth <= self.max_depth


@dataclass(frozen=True)
class StructureRule:
    """Where and how often one structure is placed.

    ``surface``: the anchor cell lands on top of the surface (``sink`` cells
    lower); the ground under the footprint may differ in height by at most
    ``max_slope``. ``underground``: the anchor is a random solid cell of the
    listed depth types within the depth limits. ``cave_floor``: the anchor is
    a random empty cave cell resting on rock in the listed depth types.
    ``count`` placements plus ``density`` per 1000 surface columns are
    attempted (each up to 60 tries); ``min_spacing`` keeps anchors apart;
    ``rotate`` allows random quarter turns; ``level_ground`` (surface) fills
    the ground under the footprint up to the structure's floor.
    """

    id: int
    name: str
    char: str | None
    color: str | None
    file: str | None
    placement: str
    count: int
    density: float
    depth_types: tuple[str, ...]
    min_depth: int | None
    max_depth: int | None
    rotate: bool
    min_spacing: int
    max_slope: int
    sink: int
    structure: Structure
    level_ground: bool = True

    def depth_ok(self, depth: int) -> bool:
        if self.min_depth is not None and depth < self.min_depth:
            return False
        return self.max_depth is None or depth <= self.max_depth


@dataclass(frozen=True)
class RuleSet:
    name: str
    description: str
    dimensions: tuple[int, int, int]
    terrain: TerrainRules
    caves: CaveRules
    depth_types: tuple[DepthType, ...]
    liquids: tuple[LiquidRule, ...]
    ores: tuple[OreRule, ...]
    raw: dict                       # the validated source document
    structures: tuple[StructureRule, ...] = ()
    source_path: str | None = None  # file the rules were loaded from (structure files resolve against it)

    @property
    def sea(self) -> LiquidRule | None:
        """The liquid with ``placement == "sea"``, if any."""
        for liq in self.liquids:
            if liq.placement == "sea":
                return liq
        return None

    # -- lookups -----------------------------------------------------------
    def depth_type_by_name(self, name: str) -> DepthType:
        for dt in self.depth_types:
            if dt.name == name:
                return dt
        raise KeyError(name)

    def depth_type_by_id(self, id_: int) -> DepthType | None:
        for dt in self.depth_types:
            if dt.id == id_:
                return dt
        return None

    def ore_by_id(self, id_: int) -> OreRule | None:
        for ore in self.ores:
            if ore.id == id_:
                return ore
        return None

    def liquid_by_id(self, id_: int) -> LiquidRule | None:
        for liq in self.liquids:
            if liq.id == id_:
                return liq
        return None

    def liquid_by_name(self, name: str) -> LiquidRule:
        for liq in self.liquids:
            if liq.name == name:
                return liq
        raise KeyError(name)

    def structure_by_id(self, id_: int) -> StructureRule | None:
        for st in self.structures:
            if st.id == id_:
                return st
        return None

    def depth_lookup(self, max_depth: int) -> list[int]:
        """Return a list ``L`` with ``L[d]`` = depth type id for depth ``d``,
        for ``0 <= d <= max_depth``. Used to assign strata quickly."""
        lookup = []
        for d in range(max_depth + 1):
            for dt in self.depth_types:
                if dt.contains(d):
                    lookup.append(dt.id)
                    break
            else:  # cannot happen after validation (last band is open-ended)
                raise RulesError(f"depth {d} is not covered by any depth type")
        return lookup


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return _is_int(v) or isinstance(v, float)


def _req(obj: dict, key: str, where: str) -> Any:
    if key not in obj:
        raise RulesError(f"{where}: missing required key '{key}'")
    return obj[key]


def _int(obj: dict, key: str, where: str, default: Any = ..., lo: int | None = None,
         hi: int | None = None) -> Any:
    v = _req(obj, key, where) if default is ... else obj.get(key, default)
    if v is None and default is None:
        return None
    if not _is_int(v):
        raise RulesError(f"{where}: '{key}' must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise RulesError(f"{where}: '{key}' must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise RulesError(f"{where}: '{key}' must be <= {hi}, got {v}")
    return v


def _num(obj: dict, key: str, where: str, default: Any = ..., lo: float | None = None,
         hi: float | None = None, lo_exclusive: bool = False) -> float:
    v = _req(obj, key, where) if default is ... else obj.get(key, default)
    if not _is_num(v):
        raise RulesError(f"{where}: '{key}' must be a number, got {v!r}")
    if lo is not None and (v <= lo if lo_exclusive else v < lo):
        op = ">" if lo_exclusive else ">="
        raise RulesError(f"{where}: '{key}' must be {op} {lo}, got {v}")
    if hi is not None and v > hi:
        raise RulesError(f"{where}: '{key}' must be <= {hi}, got {v}")
    return float(v)


def _str(obj: dict, key: str, where: str, default: Any = ...) -> str:
    v = _req(obj, key, where) if default is ... else obj.get(key, default)
    if not isinstance(v, str):
        raise RulesError(f"{where}: '{key}' must be a string, got {v!r}")
    return v


def _bool(obj: dict, key: str, where: str, default: bool) -> bool:
    v = obj.get(key, default)
    if not isinstance(v, bool):
        raise RulesError(f"{where}: '{key}' must be true or false, got {v!r}")
    return v


def _char(obj: dict, key: str, where: str, default: Any = ...) -> str:
    v = _str(obj, key, where, default)
    if len(v) != 1 or v.isspace():
        raise RulesError(f"{where}: '{key}' must be a single non-blank character, got {v!r}")
    return v


_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _color(obj: dict, key: str, where: str) -> str | None:
    """Optional colour: ``"#rrggbb"`` or absent."""
    v = obj.get(key)
    if v is None:
        return None
    if not isinstance(v, str) or not _COLOR_RE.match(v):
        raise RulesError(f"{where}: '{key}' must be a colour like \"#rrggbb\", got {v!r}")
    return v.lower()


def _depth_range(v: Any, where: str, allow_open_start: bool = False) -> tuple[int | None, int | None]:
    if not isinstance(v, list) or len(v) != 2:
        raise RulesError(f"{where}: 'depth' must be a two-element list [from, to]")
    lo, hi = v
    if lo is None and not allow_open_start:
        raise RulesError(f"{where}: 'depth' start must be an integer")
    if lo is not None and (not _is_int(lo) or lo < 0):
        raise RulesError(f"{where}: 'depth' start must be an integer >= 0")
    if hi is not None and (not _is_int(hi) or hi < 0):
        raise RulesError(f"{where}: 'depth' end must be an integer >= 0 or null")
    if lo is not None and hi is not None and hi < lo:
        raise RulesError(f"{where}: 'depth' end {hi} is before start {lo}")
    return lo, hi


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def parse_rules(data: Any, base_dir: str | Path | None = None) -> RuleSet:
    """Validate a parsed JSON document and return a :class:`RuleSet`.

    ``base_dir`` is where relative structure files are looked for first
    (the rule file's directory when loaded with :func:`load_rules`).

    Raises:
        RulesError: describing the first problem found.
    """
    if not isinstance(data, dict):
        raise RulesError("rule file must contain a JSON object")
    if data.get("format") in OLD_FORMAT_TAGS:
        raise RulesError(
            f"'format' {data.get('format')!r} is no longer supported; use {FORMAT_TAG!r} "
            "and move 'terrain.sea_level' / 'terrain.water_char' into a liquid with "
            "\"placement\": \"sea\" (see README, 'Rule files')")
    if data.get("format") != FORMAT_TAG:
        raise RulesError(f"'format' must be {FORMAT_TAG!r}, got {data.get('format')!r}")

    name = _str(data, "name", "rules")
    description = _str(data, "description", "rules", "")

    dims = _req(data, "dimensions", "rules")
    if not isinstance(dims, dict):
        raise RulesError("'dimensions' must be an object with keys x, y, z")
    dimensions = (_int(dims, "x", "dimensions", lo=1),
                  _int(dims, "y", "dimensions", lo=2),
                  _int(dims, "z", "dimensions", lo=1))

    terrain = _parse_terrain(_req(data, "terrain", "rules"), dimensions[1])
    caves = _parse_caves(data.get("caves", {}))
    depth_types = _parse_depth_types(_req(data, "depth_types", "rules"))
    liquids = _parse_liquids(data.get("liquids", []), depth_types, dimensions[1])
    ores = _parse_ores(data.get("ores", []), depth_types)
    structures = _parse_structures(data.get("structures", []), depth_types, base_dir)

    # Every character must be unique so renderings are unambiguous.
    used: dict[str, str] = {" ": "air", caves.char: "caves.char"}
    for entry in (*depth_types, *liquids, *ores, *structures):
        if entry.char is None:
            continue
        if entry.char in used:
            raise RulesError(f"'{entry.name}': char {entry.char!r} is already used by {used[entry.char]}")
        used[entry.char] = entry.name

    rules = RuleSet(name=name, description=description, dimensions=dimensions,
                    terrain=terrain, caves=caves, depth_types=depth_types,
                    liquids=liquids, ores=ores, raw=data, structures=structures,
                    source_path=str(base_dir) if base_dir is not None else None)
    for st in structures:                       # materials must exist in this rule set
        try:
            from .structures import MaterialIds
            MaterialIds(rules, st.structure)
        except StructureError as exc:
            raise RulesError(f"structures '{st.name}': {exc}") from exc
    return rules


def _parse_terrain(t: Any, world_y: int) -> TerrainRules:
    where = "terrain"
    if not isinstance(t, dict):
        raise RulesError("'terrain' must be an object")
    generator = _str(t, "generator", where, "noise")
    if generator not in ("noise", "flat"):
        raise RulesError(f"{where}: 'generator' must be 'noise' or 'flat', got {generator!r}")
    for old in ("sea_level", "water_char"):
        if old in t:
            raise RulesError(f"{where}: '{old}' is no longer supported; define a liquid "
                             "with \"placement\": \"sea\" instead")
    base = _int(t, "base_height", where, lo=0, hi=world_y - 1)
    amplitude = _int(t, "amplitude", where, 0 if generator == "flat" else ..., lo=0)
    return TerrainRules(
        generator=generator,
        base_height=base,
        amplitude=amplitude,
        scale=_num(t, "scale", where, 16, lo=0, lo_exclusive=True),
        octaves=_int(t, "octaves", where, 4, lo=1, hi=16),
        persistence=_num(t, "persistence", where, 0.5, lo=0, hi=1, lo_exclusive=True),
        lacunarity=_num(t, "lacunarity", where, 2.0, lo=1),
    )


def _parse_caves(c: Any) -> CaveRules:
    where = "caves"
    if not isinstance(c, dict):
        raise RulesError("'caves' must be an object")
    return CaveRules(
        scale=_num(c, "scale", where, 8, lo=0, lo_exclusive=True),
        octaves=_int(c, "octaves", where, 2, lo=1, hi=16),
        persistence=_num(c, "persistence", where, 0.5, lo=0, hi=1, lo_exclusive=True),
        lacunarity=_num(c, "lacunarity", where, 2.0, lo=1),
        char=_char(c, "char", where, "."),
    )


def _parse_depth_types(items: Any) -> tuple[DepthType, ...]:
    if not isinstance(items, list) or not items:
        raise RulesError("'depth_types' must be a non-empty list")
    result: list[DepthType] = []
    names: set[str] = set()
    ids: set[int] = set()
    expected_start = 0
    for n, item in enumerate(items):
        where = f"depth_types[{n}]"
        if not isinstance(item, dict):
            raise RulesError(f"{where}: must be an object")
        name = _str(item, "name", where)
        if name in names:
            raise RulesError(f"{where}: duplicate name {name!r}")
        names.add(name)
        id_ = _int(item, "id", where, n + 1, lo=1, hi=MAX_ID)
        if id_ in ids:
            raise RulesError(f"{where}: duplicate id {id_}")
        ids.add(id_)
        structure_only = _bool(item, "structure_only", where, False)
        if structure_only:
            # No band: the material exists for structures and editing only.
            result.append(DepthType(id=id_, name=name, char=_char(item, "char", where), depth_from=0,
                                    depth_to=0, cave_density=0.0, color=_color(item, "color", where),
                                    structure_only=True))
            continue
        lo, hi = _depth_range(_req(item, "depth", where), where)
        if expected_start is None:
            raise RulesError(f"{where}: no depth types allowed after an open-ended one")
        if lo != expected_start:
            raise RulesError(f"{where}: 'depth' must start at {expected_start} "
                             f"(bands must be contiguous from 0), got {lo}")
        expected_start = None if hi is None else hi + 1
        result.append(DepthType(
            id=id_, name=name, char=_char(item, "char", where),
            depth_from=lo, depth_to=hi,
            cave_density=_num(item, "cave_density", where, 0.0, lo=0, hi=1),
            color=_color(item, "color", where),
        ))
    if expected_start is not None:
        raise RulesError("depth_types: the last entry must be open-ended "
                         "(\"depth\": [n, null]) so every depth is covered")
    if not any(not dt.structure_only for dt in result):
        raise RulesError("depth_types: at least one depth type with a depth band is required")
    return tuple(result)


def _parse_liquids(items: Any, depth_types: tuple[DepthType, ...],
                   world_y: int) -> tuple[LiquidRule, ...]:
    if not isinstance(items, list):
        raise RulesError("'liquids' must be a list")
    known = {dt.name for dt in depth_types}
    result: list[LiquidRule] = []
    names: set[str] = set()
    ids: set[int] = set()
    seas = 0
    for n, item in enumerate(items):
        where = f"liquids[{n}]"
        if not isinstance(item, dict):
            raise RulesError(f"{where}: must be an object")
        name = _str(item, "name", where)
        if name in names:
            raise RulesError(f"{where}: duplicate name {name!r}")
        names.add(name)
        id_ = _int(item, "id", where, n + 1, lo=1, hi=MAX_ID)
        if id_ in ids:
            raise RulesError(f"{where}: duplicate id {id_}")
        ids.add(id_)
        placement = _str(item, "placement", where)
        if placement not in LIQUID_PLACEMENTS:
            raise RulesError(f"{where}: 'placement' must be one of {LIQUID_PLACEMENTS}, "
                             f"got {placement!r}")

        dts = item.get("depth_types", [])
        if not isinstance(dts, list) or not all(isinstance(d, str) for d in dts):
            raise RulesError(f"{where}: 'depth_types' must be a list of names")
        for d in dts:
            if d not in known:
                raise RulesError(f"{where}: unknown depth type {d!r}")
        if placement in ("pools", "pockets") and not dts:
            raise RulesError(f"{where}: '{placement}' placement needs a non-empty 'depth_types'")
        if placement == "none" and "level" in item:
            raise RulesError(f"{where}: 'level' does not apply to placement 'none'")

        level = None
        if placement in ("sea", "flood"):
            level = _int(item, "level", where, lo=0, hi=world_y - 1)
        if placement == "sea":
            seas += 1
            if seas > 1:
                raise RulesError(f"{where}: only one liquid may have placement 'sea'")

        chance = 0.0
        if placement in ("pools", "pockets"):
            chance = _num(item, "chance", where, lo=0, hi=1)
        lo, hi = (None, None)
        if "depth" in item:
            if placement != "pockets":
                raise RulesError(f"{where}: 'depth' limits only apply to 'pockets'")
            lo, hi = _depth_range(item["depth"], where, allow_open_start=True)

        result.append(LiquidRule(
            id=id_, name=name, char=_char(item, "char", where), placement=placement,
            level=level, depth_types=tuple(dict.fromkeys(dts)), chance=chance,
            size=_int(item, "size", where, 16, lo=1, hi=100_000),
            height=_int(item, "height", where, 1, lo=1, hi=1000),
            min_depth=lo, max_depth=hi,
            color=_color(item, "color", where),
        ))
    return tuple(result)


def _parse_ores(items: Any, depth_types: tuple[DepthType, ...]) -> tuple[OreRule, ...]:
    if not isinstance(items, list):
        raise RulesError("'ores' must be a list")
    known = {dt.name for dt in depth_types}
    result: list[OreRule] = []
    names: set[str] = set()
    ids: set[int] = set()
    chance_per_type: dict[str, float] = {}
    for n, item in enumerate(items):
        where = f"ores[{n}]"
        if not isinstance(item, dict):
            raise RulesError(f"{where}: must be an object")
        name = _str(item, "name", where)
        if name in names:
            raise RulesError(f"{where}: duplicate name {name!r}")
        names.add(name)
        id_ = _int(item, "id", where, n + 1, lo=1, hi=MAX_ID)
        if id_ in ids:
            raise RulesError(f"{where}: duplicate id {id_}")
        ids.add(id_)
        structure_only = _bool(item, "structure_only", where, False)
        dts = item.get("depth_types", [] if structure_only else None)
        if not isinstance(dts, list) or not all(isinstance(d, str) for d in dts) or (not dts and not structure_only):
            raise RulesError(f"{where}: 'depth_types' must be a non-empty list of names")
        for d in dts:
            if d not in known:
                raise RulesError(f"{where}: unknown depth type {d!r}")
        chance = _num(item, "chance", where, 0.0 if structure_only else ..., lo=0, hi=1)
        for d in dts:
            chance_per_type[d] = chance_per_type.get(d, 0.0) + chance
            if chance_per_type[d] > 1.0 + 1e-9:
                raise RulesError(f"{where}: total ore chance in depth type {d!r} exceeds 1.0")
        lo, hi = (None, None)
        if "depth" in item:
            lo, hi = _depth_range(item["depth"], where, allow_open_start=True)
        result.append(OreRule(
            id=id_, name=name, char=_char(item, "char", where),
            depth_types=tuple(dict.fromkeys(dts)),
            chance=chance,
            vein_size=_int(item, "vein_size", where, 1, lo=1, hi=10_000),
            min_depth=lo, max_depth=hi,
            color=_color(item, "color", where),
            structure_only=structure_only,
        ))
    return tuple(result)


def _parse_structures(items: Any, depth_types: tuple[DepthType, ...],
                      base_dir: str | Path | None) -> tuple[StructureRule, ...]:
    if not isinstance(items, list):
        raise RulesError("'structures' must be a list")
    known = {dt.name for dt in depth_types}
    result: list[StructureRule] = []
    names: set[str] = set()
    ids: set[int] = set()
    for n, item in enumerate(items):
        where = f"structures[{n}]"
        if not isinstance(item, dict):
            raise RulesError(f"{where}: must be an object")
        name = _str(item, "name", where)
        if name in names:
            raise RulesError(f"{where}: duplicate name {name!r}")
        names.add(name)
        id_ = _int(item, "id", where, n + 1, lo=1, hi=MAX_ID)
        if id_ in ids:
            raise RulesError(f"{where}: duplicate id {id_}")
        ids.add(id_)
        placement = _str(item, "placement", where, "surface")
        if placement not in STRUCTURE_PLACEMENTS:
            raise RulesError(f"{where}: 'placement' must be one of {STRUCTURE_PLACEMENTS}, got {placement!r}")
        file = item.get("file")
        definition = item.get("definition")
        if file is None and definition is None:
            raise RulesError(f"{where}: 'file' (structure file) or 'definition' (inline structure) is required")
        try:
            if definition is not None:
                structure = Structure.from_dict(definition)
            else:
                if not isinstance(file, str):
                    raise RulesError(f"{where}: 'file' must be a string")
                structure = load_structure(file, base_dir)
                # Keep the document self-contained: worlds embed their rules,
                # and the structure file may not be reachable from there.
                item["definition"] = structure.to_dict()
        except StructureError as exc:
            raise RulesError(f"{where}: {exc}") from exc
        dts = item.get("depth_types", [])
        if not isinstance(dts, list) or not all(isinstance(d, str) for d in dts):
            raise RulesError(f"{where}: 'depth_types' must be a list of names")
        for d in dts:
            if d not in known:
                raise RulesError(f"{where}: unknown depth type {d!r}")
        if placement != "surface" and not dts:
            raise RulesError(f"{where}: '{placement}' placement needs a non-empty 'depth_types'")
        lo, hi = (None, None)
        if "depth" in item:
            lo, hi = _depth_range(item["depth"], where, allow_open_start=True)
        char = item.get("char")
        result.append(StructureRule(
            id=id_, name=name, char=_char(item, "char", where) if char is not None else None,
            color=_color(item, "color", where), file=file, placement=placement,
            count=_int(item, "count", where, 0, lo=0, hi=100_000),
            density=_num(item, "density", where, 0.0, lo=0),
            depth_types=tuple(dict.fromkeys(dts)), min_depth=lo, max_depth=hi,
            rotate=_bool(item, "rotate", where, True),
            min_spacing=_int(item, "min_spacing", where, 0, lo=0),
            max_slope=_int(item, "max_slope", where, 2, lo=0),
            sink=_int(item, "sink", where, 0, lo=0),
            structure=structure,
            level_ground=_bool(item, "level_ground", where, True),
        ))
    return tuple(result)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def builtin_rules() -> dict[str, Path]:
    """Map of built-in rule set name -> file path, sorted by name."""
    if not BUILTIN_DIR.is_dir():
        return {}
    return {p.stem: p for p in sorted(BUILTIN_DIR.glob("*.json"))}


def resolve_rules_path(spec: str | Path) -> Path:
    """Turn a rule set *name* or *path* into a path.

    A bare name (no directory part, no ``.json`` suffix) refers to a built-in
    rule set; anything else is treated as a file path.
    """
    spec = str(spec)
    looks_like_name = "/" not in spec and "\\" not in spec and not spec.endswith(".json")
    if looks_like_name:
        builtin = builtin_rules()
        if spec in builtin:
            return builtin[spec]
        available = ", ".join(builtin) or "(none found)"
        raise RulesError(f"unknown built-in rule set {spec!r}; available: {available}")
    path = Path(spec)
    if not path.is_file():
        raise RulesError(f"rule file not found: {path}")
    return path


def load_rules(spec: str | Path) -> RuleSet:
    """Load and validate a rule set by built-in name or file path."""
    path = resolve_rules_path(spec)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RulesError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RulesError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return parse_rules(data, base_dir=path.parent)
    except RulesError as exc:
        raise RulesError(f"{path}: {exc}") from exc
