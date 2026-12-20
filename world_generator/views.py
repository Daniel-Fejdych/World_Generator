"""Text renderings of a :class:`~world_generator.world.World`.

Views
-----
``side``     vertical slice at a fixed ``z``: rows are ``y`` (top of the world
             at the top of the page), columns are ``x``.
``front``    vertical slice at a fixed ``x``: rows are ``y``, columns are ``z``.
``top``      the heightmap seen from above: rows are ``z``, columns are ``x``,
             one digit ``0``-``9`` per column scaled over the world height.
``surface``  seen from above, showing the composite character of the topmost
             cell of every column that is not empty air (sea liquid, surface
             type or a surface ore).

Channels (what the character of a cell means in ``side``/``front`` views)
-------------------------------------------------------------------------
``composite``  air ' ' (or its liquid), void: liquid char or cave char,
               solid: ore char or depth-type char.
``depth``      depth-type char; air ' ' (voids, liquids and ores ignored).
``cave``       ' ' air, cave char for void cells (liquid-filled or not),
               '#' for solid rock.
``liquid``     liquid char where there is liquid, ' ' for air, cave char for
               empty voids, '#' for solid rock.
``ore``        ' ' air, ore char, '.' for solid cells without ore, cave
               char for voids.
``structure``  the structure's char (or 'S') for cells placed by a
               structure, '.' for other non-air cells, ' ' air.

Characters come from the rule set (every depth type, liquid and ore declares
one), so :func:`legend` should be printed alongside a rendering.
"""

from __future__ import annotations

from .rules import AIR_ID, RuleSet
from .world import World

VIEWS = ("side", "front", "top", "surface")
CHANNEL_VIEWS = ("composite", "depth", "cave", "liquid", "ore", "structure")


class Palette:
    """Fast lookup tables from channel values to characters for one rule set."""

    def __init__(self, rules: RuleSet):
        self.depth_char: dict[int, str] = {AIR_ID: " "}
        for dt in rules.depth_types:
            self.depth_char[dt.id] = dt.char
        self.liquid_char: dict[int, str] = {lq.id: lq.char for lq in rules.liquids}
        self.ore_char: dict[int, str] = {o.id: o.char for o in rules.ores}
        self.structure_char: dict[int, str] = {st.id: st.char or "S" for st in rules.structures}
        self.cave_char = rules.caves.char

    def composite(self, depth: int, cave: int, liquid: int, ore: int) -> str:
        if liquid:
            return self.liquid_char.get(liquid, "?")
        if depth <= 0:
            return " "
        if cave:
            return self.cave_char
        if ore:
            return self.ore_char.get(ore, "?")
        return self.depth_char.get(depth, "?")

    def channel(self, which: str, depth: int, cave: int, liquid: int, ore: int, structure: int = 0) -> str:
        if which == "composite":
            return self.composite(depth, cave, liquid, ore)
        if which == "structure":
            if structure:
                return self.structure_char.get(structure, "S")
            return " " if depth <= 0 and not liquid else "."
        if which == "depth":
            return self.depth_char.get(depth, "?")
        if which == "liquid":
            if liquid:
                return self.liquid_char.get(liquid, "?")
            return " " if depth <= 0 else (self.cave_char if cave else "#")
        if depth <= 0:
            return " "
        if which == "cave":
            return self.cave_char if cave else "#"
        if which == "ore":
            if cave:
                return self.cave_char
            return self.ore_char.get(ore, "?") if ore else "."
        raise ValueError(f"unknown channel view {which!r} (expected one of {CHANNEL_VIEWS})")


def legend(rules: RuleSet) -> str:
    """Multi-line legend for the characters used by ``rules``."""
    lines = ["legend:"]
    lines.append("  ' '  air")
    lines.append(f"  '{rules.caves.char}'  cave (empty void)")
    for dt in rules.depth_types:
        if dt.structure_only:
            lines.append(f"  '{dt.char}'  {dt.name} (structures only)")
            continue
        rng = f"{dt.depth_from}-{dt.depth_to}" if dt.depth_to is not None else f"{dt.depth_from}+"
        extra = f", caves {dt.cave_density:.0%}" if dt.cave_density else ""
        lines.append(f"  '{dt.char}'  {dt.name} (depth {rng}{extra})")
    for lq in rules.liquids:
        if lq.placement == "none":
            where = "structures only"
        elif lq.placement == "sea":
            where = f"sea up to y={lq.level}"
        elif lq.placement == "flood":
            where = f"flooding caves up to y={lq.level}"
            if lq.depth_types:
                where += f" in {', '.join(lq.depth_types)}"
        else:
            where = f"{lq.placement} in {', '.join(lq.depth_types)}"
        lines.append(f"  '{lq.char}'  {lq.name} ({where})")
    for ore in rules.ores:
        where = "structures only" if ore.structure_only else f"in {', '.join(ore.depth_types)}"
        lines.append(f"  '{ore.char}'  {ore.name} ore ({where})")
    for st in rules.structures:
        lines.append(f"  '{st.char or 'S'}'  structure {st.name} ({st.placement}; structure view only)")
    return "\n".join(lines)


def render_side(world: World, z: int, channel: str = "composite") -> str:
    """Vertical slice at fixed ``z``; columns are ``x``, rows ``y`` (top first)."""
    if not 0 <= z < world.z:
        raise IndexError(f"z={z} out of range (0..{world.z - 1})")
    if channel not in CHANNEL_VIEWS:
        raise ValueError(f"unknown channel view {channel!r} (expected one of {CHANNEL_VIEWS})")
    pal = Palette(world.rules)
    depth, cave, liquid, ore, st = (world.channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    X, Y, Z = world.dimensions
    lines = [f"--- side view z={z} ({channel}); x -> across, y down ---"]
    for y in range(Y - 1, -1, -1):
        row = "".join(pal.channel(channel, depth[i], cave[i], liquid[i], ore[i], st[i])
                      for i in range((0 * Y + y) * Z + z, X * Y * Z, Y * Z))
        lines.append(f"y={y:3d} |{row}|")
    return "\n".join(lines)


def render_front(world: World, x: int, channel: str = "composite") -> str:
    """Vertical slice at fixed ``x``; columns are ``z``, rows ``y`` (top first)."""
    if not 0 <= x < world.x:
        raise IndexError(f"x={x} out of range (0..{world.x - 1})")
    if channel not in CHANNEL_VIEWS:
        raise ValueError(f"unknown channel view {channel!r} (expected one of {CHANNEL_VIEWS})")
    pal = Palette(world.rules)
    depth, cave, liquid, ore, st = (world.channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    _, Y, Z = world.dimensions
    lines = [f"--- front view x={x} ({channel}); z -> across, y down ---"]
    for y in range(Y - 1, -1, -1):
        start = (x * Y + y) * Z
        row = "".join(pal.channel(channel, depth[i], cave[i], liquid[i], ore[i], st[i])
                      for i in range(start, start + Z))
        lines.append(f"y={y:3d} |{row}|")
    return "\n".join(lines)


def render_top(world: World) -> str:
    """Heightmap from above as digits 0-9 (0 = bottom, 9 = top of the world)."""
    X, Y, Z = world.dimensions
    lines = [f"--- top view (surface height 0-9 scaled over y=0..{Y - 1}); x -> across, z down ---"]
    for z in range(Z):
        row = "".join(str(min(9, world.heightmap[x * Z + z] * 10 // Y)) for x in range(X))
        lines.append(f"z={z:3d} |{row}|")
    return "\n".join(lines)


def render_surface(world: World) -> str:
    """Composite character of the topmost cell of every column that is not
    empty air (a sea liquid, the surface cell or a surface ore)."""
    pal = Palette(world.rules)
    depth, cave, liquid, ore = (world.channels[c] for c in ("depth", "cave", "liquid", "ore"))
    X, Y, Z = world.dimensions
    lines = ["--- surface view (topmost non-air cell); x -> across, z down ---"]
    for z in range(Z):
        chars = []
        for x in range(X):
            h = world.heightmap[x * Z + z]
            base = x * Y * Z + z
            # Scan down from the top until the first liquid or the surface cell.
            y = Y - 1
            while y > h and not liquid[base + y * Z]:
                y -= 1
            i = base + y * Z
            chars.append(pal.composite(depth[i], cave[i], liquid[i], ore[i]))
        lines.append(f"z={z:3d} |{''.join(chars)}|")
    return "\n".join(lines)


def render(world: World, view: str = "side", index: int | None = None,
           channel: str = "composite") -> str:
    """Dispatch on ``view``; ``index`` defaults to the middle slice."""
    if view == "side":
        return render_side(world, world.z // 2 if index is None else index, channel)
    if view == "front":
        return render_front(world, world.x // 2 if index is None else index, channel)
    if view == "top":
        return render_top(world)
    if view == "surface":
        return render_surface(world)
    raise ValueError(f"unknown view {view!r} (expected one of {VIEWS})")
