"""The generation pipeline that fills a :class:`~world_generator.world.World`.

The pipeline has five stages, run in this order by :func:`generate_world`.
Each stage is a plain function so it can be tested and replaced separately:

1. :func:`generate_heightmap` - surface height per ``(x, z)`` column from the
   ``terrain`` rules (fractal value noise or flat).
2. :func:`assign_depth_types` - every cell gets its stratum id from its depth
   below the surface, using the ``depth_types`` bands; cells above the surface
   become air.
3. :func:`carve_caves` - inside every band with ``cave_density > 0`` a 3-D
   noise field is thresholded so that (approximately) that fraction of the
   band's cells becomes hollow. One field is shared by all bands, so cave
   systems continue across band boundaries.
4. :func:`place_liquids` - every liquid rule is applied in order: a sea fills
   the air up to its level, floods fill caves up to a level, pools collect
   on cave floors, and pockets hollow out blobs inside solid rock and fill
   them. A cell holds at most one liquid; earlier rules win.
5. :func:`place_ores` - every solid cell gets one random roll; if it falls
   inside an eligible ore's probability interval a vein of that ore is grown
   from the cell by a random walk. Ores never replace liquids or voids.
6. :func:`place_structures` - every structure rule is given its number of
   placements (``count`` plus ``density`` per 1000 columns); each placement
   tries random positions that satisfy the rule (surface slope, depth type,
   depth limits, spacing) and stamps the structure's cells into the world.

All randomness is drawn from the single ``rng`` passed in, in a fixed order,
which makes the result reproducible from the seed.
"""

from __future__ import annotations

import random
from array import array

from .noise import ValueNoise, normalised_field
from .rules import AIR_ID, DepthType, LiquidRule, OreRule, StructureRule
from .structures import MaterialIds, stamp
from .world import World

FACE_NEIGHBOURS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
CAVE_QUANTILE_SAMPLES = 4096


def generate_world(world: World, rng: random.Random) -> None:
    """Run all stages on ``world`` (existing contents are discarded)."""
    generate_heightmap(world, rng)
    assign_depth_types(world)
    carve_caves(world, rng)
    place_liquids(world, rng)
    place_ores(world, rng)
    place_structures(world, rng)


# --------------------------------------------------------------------------
# 1. surface
# --------------------------------------------------------------------------
def generate_heightmap(world: World, rng: random.Random) -> None:
    """Fill ``world.heightmap`` according to the terrain rules.

    ``noise``: fractal value noise rescaled so the surface spans exactly
    ``[base_height - amplitude, base_height + amplitude]`` (then clamped to the
    world). ``flat``: every column is ``base_height``.
    """
    t = world.rules.terrain
    top = world.y - 1
    if t.generator == "flat" or t.amplitude == 0:
        world.heightmap = array("h", [min(t.base_height, top)]) * (world.x * world.z)
        return
    noise = ValueNoise(rng, (world.x, world.z), t.scale, t.octaves, t.persistence, t.lacunarity)
    field = normalised_field(noise, world.x, world.z)
    lo = t.base_height - t.amplitude
    span = 2 * t.amplitude
    world.heightmap = array("h", [max(0, min(top, lo + round(v * span))) for v in field])


# --------------------------------------------------------------------------
# 2. strata
# --------------------------------------------------------------------------
def assign_depth_types(world: World) -> None:
    """Fill the ``depth`` channel from the heightmap and the depth-type bands,
    and reset the ``cave``, ``liquid`` and ``ore`` channels."""
    X, Y, Z = world.dimensions
    lookup = world.rules.depth_lookup(Y - 1)   # lookup[d] = type id at depth d
    depth = array("h", [0]) * (X * Y * Z)
    for x in range(X):
        for z in range(Z):
            h = world.heightmap[x * Z + z]
            # Column from y = 0 (bottom) to y = Y - 1 (top): the deepest cell is
            # at depth h, the surface cell at depth 0, then air above.
            column = lookup[:h + 1]
            column.reverse()
            column += [AIR_ID] * (Y - h - 1)
            start = x * Y * Z + z
            depth[start:start + Y * Z:Z] = array("h", column)
    world.channels["depth"] = depth
    for name in ("cave", "liquid", "ore", "structure"):
        world.channels[name] = array("h", [0]) * (X * Y * Z)


# --------------------------------------------------------------------------
# 3. caverns
# --------------------------------------------------------------------------
def carve_caves(world: World, rng: random.Random) -> None:
    """Hollow out cells in every depth band that has ``cave_density > 0``."""
    bands = [dt for dt in world.rules.depth_types if dt.cave_density > 0]
    if not bands:
        return
    c = world.rules.caves
    noise = ValueNoise(rng, world.dimensions, c.scale, c.octaves, c.persistence, c.lacunarity)
    for band in bands:
        threshold = _cave_threshold(world, rng, noise, band)
        if threshold is None:
            continue
        _carve_band(world, noise, band, threshold)


def _cave_threshold(world: World, rng: random.Random, noise: ValueNoise,
                    band: DepthType) -> float | None:
    """Noise value below which cells of ``band`` become hollow.

    Value noise is not uniformly distributed, so ``cave_density`` cannot be
    used as a threshold directly. Instead the density is turned into a
    quantile of the noise values actually occurring in the band, estimated
    from a random sample of the band's cells. Returns ``None`` if the band
    has no cells in this world.
    """
    X, _, Z = world.dimensions
    samples: list[float] = []
    for _ in range(CAVE_QUANTILE_SAMPLES):
        x = rng.randrange(X)
        z = rng.randrange(Z)
        h = world.heightmap[x * Z + z]
        top = h if band.depth_to is None else min(band.depth_to, h)
        if top < band.depth_from:
            continue
        d = rng.randint(band.depth_from, top)
        samples.append(noise.sample3(x, h - d, z))
    if not samples:
        return None
    samples.sort()
    k = int(band.cave_density * len(samples))
    if k >= len(samples):
        return 2.0   # density 1.0: everything in the band is hollow
    return samples[k]


def _carve_band(world: World, noise: ValueNoise, band: DepthType, threshold: float) -> None:
    X, Y, Z = world.dimensions
    cave = world.channels["cave"]
    heightmap = world.heightmap
    sample = noise.sample3
    for x in range(X):
        for z in range(Z):
            h = heightmap[x * Z + z]
            top = h if band.depth_to is None else min(band.depth_to, h)
            if top < band.depth_from:
                continue
            # depths band.depth_from..top  ->  y = h - d
            y_hi = h - band.depth_from
            y_lo = h - top
            base = x * Y * Z + z
            for y in range(y_lo, y_hi + 1):
                if sample(x, y, z) < threshold:
                    cave[base + y * Z] = 1


# --------------------------------------------------------------------------
# 4. liquids
# --------------------------------------------------------------------------
def place_liquids(world: World, rng: random.Random) -> None:
    """Apply every liquid rule in order (see :class:`~world_generator.rules.LiquidRule`)."""
    for liq in world.rules.liquids:
        if liq.placement == "none":
            continue                                     # structure / editing material only
        if liq.placement == "sea":
            _fill_sea(world, liq)
        elif liq.placement == "flood":
            _flood_caves(world, liq)
        elif liq.placement == "pools":
            _place_pools(world, rng, liq)
        elif liq.placement == "pockets":
            _place_pockets(world, rng, liq)
        else:  # pragma: no cover - rejected by rules validation
            raise ValueError(f"unknown liquid placement {liq.placement!r}")


def _allowed_ids(world: World, names: tuple[str, ...]) -> frozenset[int]:
    return frozenset(world.rules.depth_type_by_name(n).id for n in names)


def _fill_sea(world: World, liq: LiquidRule) -> None:
    """Fill every air cell with ``y <= level`` that holds no liquid yet."""
    X, Y, Z = world.dimensions
    liquid = world.channels["liquid"]
    level = min(liq.level, Y - 1)
    for x in range(X):
        for z in range(Z):
            h = world.heightmap[x * Z + z]
            base = x * Y * Z + z
            for y in range(h + 1, level + 1):
                idx = base + y * Z
                if not liquid[idx]:
                    liquid[idx] = liq.id


def _flood_caves(world: World, liq: LiquidRule) -> None:
    """Fill every empty void cell with ``y <= level`` (optionally only in
    the liquid's depth types)."""
    X, Y, Z = world.dimensions
    depth, cave, liquid = (world.channels[c] for c in ("depth", "cave", "liquid"))
    allowed = _allowed_ids(world, liq.depth_types) if liq.depth_types else None
    level = min(liq.level, Y - 1)
    for x in range(X):
        for z in range(Z):
            base = x * Y * Z + z
            top = min(level, world.heightmap[x * Z + z])
            for y in range(top + 1):
                idx = base + y * Z
                if cave[idx] and not liquid[idx] and (allowed is None or depth[idx] in allowed):
                    liquid[idx] = liq.id


def _place_pools(world: World, rng: random.Random, liq: LiquidRule) -> None:
    """Start pools on cave floors with probability ``chance`` per floor cell.

    A *floor cell* is an empty void cell whose cell below is not void (rock,
    or the bottom of the world). A pool spreads horizontally from its start
    cell over connected floor cells of the allowed depth types, then (if
    ``height > 1``) over the empty void cells directly above the pool, layer
    by layer, up to ``size`` cells in total.
    """
    X, Y, Z = world.dimensions
    depth, cave, liquid = (world.channels[c] for c in ("depth", "cave", "liquid"))
    allowed = _allowed_ids(world, liq.depth_types)
    random_ = rng.random
    stride_y = Z
    for x in range(X):
        for z in range(Z):
            base = x * Y * Z + z
            h = world.heightmap[x * Z + z]
            for y in range(h + 1):
                idx = base + y * stride_y
                if not cave[idx] or liquid[idx] or depth[idx] not in allowed:
                    continue
                if y > 0 and cave[idx - stride_y] and not liquid[idx - stride_y]:
                    continue          # hanging in the air, not a floor cell
                if random_() < liq.chance:
                    _grow_pool(world, liq, allowed, x, y, z)


def _grow_pool(world: World, liq: LiquidRule, allowed: frozenset[int],
               x: int, y: int, z: int) -> int:
    X, Y, Z = world.dimensions
    depth, cave, liquid = (world.channels[c] for c in ("depth", "cave", "liquid"))
    stride_y = Z

    def fillable(idx: int) -> bool:
        return bool(cave[idx]) and not liquid[idx] and depth[idx] in allowed

    def supported(idx: int, yy: int) -> bool:
        # Rests on rock, the world bottom, or liquid (this pool's lower layer).
        below = idx - stride_y
        return yy == 0 or not cave[below] or bool(liquid[below])

    placed = 0
    layer = [(x, y, z)]
    for _ in range(liq.height):
        if not layer or placed >= liq.size:
            break
        # Breadth-first spread over this layer's floor cells.
        queue = [c for c in layer if fillable((c[0] * Y + c[1]) * Z + c[2])]
        filled: list[tuple[int, int, int]] = []
        for cx, cy, cz in queue:
            liquid[(cx * Y + cy) * Z + cz] = liq.id
        head = 0
        while head < len(queue) and placed + len(queue) < liq.size:
            cx, cy, cz = queue[head]
            head += 1
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = cx + dx, cz + dz
                if not (0 <= nx < X and 0 <= nz < Z):
                    continue
                nidx = (nx * Y + cy) * Z + nz
                if fillable(nidx) and supported(nidx, cy):
                    liquid[nidx] = liq.id
                    queue.append((nx, cy, nz))
                    if placed + len(queue) >= liq.size:
                        break
        filled = queue
        placed += len(filled)
        # Next layer: the empty void cells directly above this layer.
        layer = [(cx, cy + 1, cz) for cx, cy, cz in filled if cy + 1 < Y]
    return placed


def _place_pockets(world: World, rng: random.Random, liq: LiquidRule) -> None:
    """Start encased liquid pockets with probability ``chance`` per eligible
    solid cell (allowed depth type, within the optional depth limits)."""
    X, Y, Z = world.dimensions
    depth, cave = world.channels["depth"], world.channels["cave"]
    allowed = _allowed_ids(world, liq.depth_types)
    random_ = rng.random
    for x in range(X):
        for z in range(Z):
            base = x * Y * Z + z
            h = world.heightmap[x * Z + z]
            for y in range(h + 1):
                idx = base + y * Z
                if depth[idx] not in allowed or cave[idx]:
                    continue
                if random_() < liq.chance and liq.depth_ok(h - y):
                    _grow_pocket(world, rng, liq, allowed, x, y, z)


def _grow_pocket(world: World, rng: random.Random, liq: LiquidRule,
                 allowed: frozenset[int], x: int, y: int, z: int) -> int:
    """Grow a blob of up to ``size`` cells from ``(x, y, z)`` through solid
    cells of the allowed depth types, converting each to a void filled with
    the liquid. A cell is only taken if all six neighbours are solid rock or
    already part of this pocket (the world boundary counts as rock), so the
    pocket never opens into a cave, another liquid or the air. Returns the
    number of cells converted (0 if even the start cell is not encased)."""
    X, Y, Z = world.dimensions
    depth, cave, liquid, ore = (world.channels[c] for c in ("depth", "cave", "liquid", "ore"))
    heightmap = world.heightmap

    def encased_candidate(cx: int, cy: int, cz: int) -> bool:
        idx = (cx * Y + cy) * Z + cz
        if depth[idx] not in allowed or cave[idx] or ore[idx]:
            return False
        if not liq.depth_ok(heightmap[cx * Z + cz] - cy):
            return False
        for dx, dy, dz in FACE_NEIGHBOURS:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if not (0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z):
                continue                          # world edge counts as rock
            nidx = (nx * Y + ny) * Z + nz
            if depth[nidx] <= 0:
                return False                      # touches the air
            if cave[nidx] and liquid[nidx] != liq.id:
                return False                      # touches a cave or other liquid
        return True

    if not encased_candidate(x, y, z):
        return 0
    placed = 0
    frontier = [(x, y, z)]
    while frontier and placed < liq.size:
        # Random frontier pick gives roundish blobs instead of straight tunnels.
        cx, cy, cz = frontier.pop(rng.randrange(len(frontier)))
        if not encased_candidate(cx, cy, cz):
            continue
        idx = (cx * Y + cy) * Z + cz
        cave[idx] = 1
        liquid[idx] = liq.id
        placed += 1
        for dx, dy, dz in FACE_NEIGHBOURS:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if 0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z:
                frontier.append((nx, ny, nz))
    return placed


# --------------------------------------------------------------------------
# 5. ores
# --------------------------------------------------------------------------
def place_ores(world: World, rng: random.Random) -> None:
    """Roll for ore veins in every solid, non-cave, ore-free cell."""
    ores = [o for o in world.rules.ores if not o.structure_only]
    if not ores:
        return
    X, Y, Z = world.dimensions
    depth = world.channels["depth"]
    cave = world.channels["cave"]
    ore_ch = world.channels["ore"]
    heightmap = world.heightmap

    # Per depth-type id: cumulative probability table [(upper_bound, ore), ...]
    # so a single random number per cell selects at most one ore.
    tables: dict[int, list[tuple[float, OreRule]]] = {}
    allowed: dict[int, frozenset[int]] = {}
    for ore in ores:
        ids = frozenset(world.rules.depth_type_by_name(n).id for n in ore.depth_types)
        allowed[ore.id] = ids
        for id_ in ids:
            table = tables.setdefault(id_, [])
            prev = table[-1][0] if table else 0.0
            table.append((prev + ore.chance, ore))
    totals = {id_: table[-1][0] for id_, table in tables.items()}

    random_ = rng.random
    for x in range(X):
        for z in range(Z):
            h = heightmap[x * Z + z]
            base = x * Y * Z + z
            for y in range(h + 1):
                idx = base + y * Z
                table = tables.get(depth[idx])
                if table is None or cave[idx] or ore_ch[idx]:
                    continue
                r = random_()
                if r >= totals[depth[idx]]:
                    continue
                for bound, ore in table:
                    if r < bound:
                        break
                if not ore.depth_ok(h - y):
                    continue
                _grow_vein(world, rng, ore, allowed[ore.id], x, y, z)


def _grow_vein(world: World, rng: random.Random, ore: OreRule, allowed: frozenset[int],
               x: int, y: int, z: int) -> int:
    """Place ``ore`` at ``(x, y, z)`` and random-walk to neighbouring eligible
    cells until ``vein_size`` cells are placed or the walk keeps failing.
    Returns the number of cells placed."""
    X, Y, Z = world.dimensions
    depth = world.channels["depth"]
    cave = world.channels["cave"]
    ore_ch = world.channels["ore"]
    heightmap = world.heightmap

    ore_ch[(x * Y + y) * Z + z] = ore.id
    placed = 1
    attempts = 0
    max_attempts = ore.vein_size * 4
    while placed < ore.vein_size and attempts < max_attempts:
        attempts += 1
        dx, dy, dz = FACE_NEIGHBOURS[rng.randrange(6)]
        nx, ny, nz = x + dx, y + dy, z + dz
        if not (0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z):
            continue
        idx = (nx * Y + ny) * Z + nz
        if depth[idx] not in allowed or cave[idx] or ore_ch[idx]:
            continue
        if not ore.depth_ok(heightmap[nx * Z + nz] - ny):
            continue
        ore_ch[idx] = ore.id
        placed += 1
        x, y, z = nx, ny, nz
    return placed


# --------------------------------------------------------------------------
# 6. structures
# --------------------------------------------------------------------------
STRUCTURE_TRIES = 60


def place_structures(world: World, rng: random.Random) -> None:
    """Place every structure rule (see :class:`~world_generator.rules.StructureRule`)."""
    X, _Y, Z = world.dimensions
    anchors: list[tuple[int, int, int]] = []
    for rule in world.rules.structures:
        ids = MaterialIds(world.rules, rule.structure)
        wanted = rule.count + round(rule.density * X * Z / 1000.0)
        placed = 0
        for _ in range(wanted):
            for _try in range(STRUCTURE_TRIES):
                structure = rule.structure.rotated(rng.randrange(4)) if rule.rotate else rule.structure
                origin = _structure_origin(world, rng, rule, structure)
                if origin is None:
                    continue
                if rule.min_spacing and any(max(abs(origin[0] - a[0]), abs(origin[2] - a[2])) < rule.min_spacing
                                            for a in anchors):
                    continue
                if rule.placement == "surface" and rule.level_ground:
                    _level_ground(world, structure, origin)
                stamp(world.channels, world.dimensions, structure, ids, origin, rule.id)
                anchors.append(origin)
                placed += 1
                break


def _level_ground(world: World, structure, origin: tuple[int, int, int]) -> None:
    """Fill the columns under a surface structure's footprint up to its floor
    with each column's own surface material, so the structure stands on
    level ground instead of floating over dips."""
    _X, Y, Z = world.dimensions
    sx, _, sz = structure.size
    ax, ay, az = structure.anchor
    floor = origin[1] - ay - 1                        # y of the cell just below the structure
    x0, z0 = origin[0] - ax, origin[2] - az
    depth, cave, liquid, ore, struct = (world.channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    lookup = world.rules.depth_lookup(Y - 1)
    for x in range(x0, x0 + sx):
        for z in range(z0, z0 + sz):
            h = world.heightmap[x * Z + z]
            if h >= floor:
                continue
            base = x * Y * Z + z
            new_h = min(floor, Y - 1)
            for y in range(h + 1, new_h + 1):
                i = base + y * Z
                depth[i], cave[i], liquid[i], ore[i] = lookup[new_h - y], 0, 0, 0
            # The raised column's natural rock gets the strata of its new depths.
            for y in range(h + 1):
                i = base + y * Z
                if not struct[i] and not cave[i]:
                    depth[i] = lookup[new_h - y]
            world.heightmap[x * Z + z] = new_h


def _structure_origin(world: World, rng: random.Random, rule: StructureRule, structure) -> tuple[int, int, int] | None:
    """A random anchor position satisfying the rule, or ``None`` for a miss."""
    X, Y, Z = world.dimensions
    sx, sy, sz = structure.size
    ax, ay, az = structure.anchor
    depth, cave, liquid = (world.channels[c] for c in ("depth", "cave", "liquid"))
    x = rng.randrange(X)
    z = rng.randrange(Z)
    x0, z0 = x - ax, z - az
    if x0 < 0 or z0 < 0 or x0 + sx > X or z0 + sz > Z:
        return None                                      # footprint outside the world
    if rule.placement == "surface":
        heights = [world.heightmap[(x0 + i) * Z + z0 + k] for i in range(sx) for k in range(sz)]
        if max(heights) - min(heights) > rule.max_slope:
            return None
        y = world.height_at(x, z) + 1 - rule.sink
        if y - ay < 0 or y - ay + sy > Y:
            return None
        return x, y, z
    allowed = {world.rules.depth_type_by_name(n).id for n in rule.depth_types}
    h = world.height_at(x, z)
    candidates = []
    base = x * Y * Z + z
    for y in range(h + 1):
        d = h - y
        if not rule.depth_ok(d):
            continue
        i = base + y * Z
        if depth[i] not in allowed:
            continue
        if rule.placement == "underground" and not cave[i] or rule.placement == "cave_floor" and cave[i] and not liquid[i] and (
                y == 0 or not cave[i - Z] or liquid[i - Z]):
            candidates.append(y)
    if not candidates:
        return None
    y = rng.choice(candidates)
    if y - ay < 0 or y - ay + sy > Y:
        return None
    return x, y, z
