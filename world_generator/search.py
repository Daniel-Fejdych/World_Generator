"""Find seeds whose worlds contain every feature a rule set allows.

A *feature* is something a rule set can produce: a depth type, caves inside
a band with ``cave_density > 0``, a liquid, an ore, or dry land when the
rule set has a sea. A world is *complete* when every feature occurs at
least ``min_cells`` times.

The search has two parts:

1. :func:`impossible_features` - a static check of the rule set against the
   world size. A band that starts deeper than the highest possible surface,
   an ore confined to such a band, a sea below the lowest possible surface,
   pools in bands without caves, ... can never appear, so no seed needs to
   be tried: the answer "no such world exists at this size" is definitive.
2. :func:`find_seed` - otherwise worlds are generated for a sequence of
   seeds and evaluated. Generation is random, so this part is necessarily a
   blind search; it stops at the first complete world (or evaluates every
   seed and keeps the best when ``stop_at_first`` is false).

Worlds are ranked by ``(number of features present, count of the rarest
feature)``: a complete world whose rarest feature is most abundant wins.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .rules import RuleSet
from .world import World, WorldStats


@dataclass(frozen=True)
class Feature:
    kind: str       # "depth_type" | "caves" | "liquid" | "ore" | "land"
    name: str

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.name}" if self.kind != "land" else "land"


def features_of(rules: RuleSet) -> list[Feature]:
    """Every feature the rule set can produce, in a stable order."""
    feats = [Feature("depth_type", dt.name) for dt in rules.depth_types if not dt.structure_only]
    feats += [Feature("caves", dt.name) for dt in rules.depth_types if dt.cave_density > 0]
    feats += [Feature("liquid", lq.name) for lq in rules.liquids if lq.placement != "none"]
    if rules.sea is not None:
        feats.append(Feature("land", "land"))
    feats += [Feature("ore", o.name) for o in rules.ores if not o.structure_only]
    feats += [Feature("structure", st.name) for st in rules.structures]
    return feats


def surface_range(rules: RuleSet, dimensions: tuple[int, int, int]) -> tuple[int, int]:
    """Lowest and highest surface ``y`` the terrain rules can produce."""
    t = rules.terrain
    top = dimensions[1] - 1
    if t.generator == "flat" or t.amplitude == 0:
        h = min(t.base_height, top)
        return h, h
    return max(0, t.base_height - t.amplitude), min(top, t.base_height + t.amplitude)


def impossible_features(rules: RuleSet, dimensions: tuple[int, int, int]) -> dict[Feature, str]:
    """Features that can never occur at ``dimensions``, with the reason."""
    lo, hi = surface_range(rules, dimensions)
    out: dict[Feature, str] = {}

    band_ok: dict[str, bool] = {}
    for dt in rules.depth_types:
        band_ok[dt.name] = dt.depth_from <= hi
        if not band_ok[dt.name]:
            reason = (f"band starts at depth {dt.depth_from} but the highest possible "
                      f"surface is y={hi}, so the deepest cell is at depth {hi}")
            out[Feature("depth_type", dt.name)] = reason
            if dt.cave_density > 0:
                out[Feature("caves", dt.name)] = reason

    for lq in rules.liquids:
        f = Feature("liquid", lq.name)
        if lq.placement == "none":
            continue
        if lq.placement == "sea":
            if lq.level <= lo:
                out[f] = (f"sea level y={lq.level} is not above the lowest possible "
                          f"surface y={lo}, so no air cell can be flooded")
            elif hi <= lq.level:
                out[Feature("land", "land")] = (f"the highest possible surface y={hi} is not "
                                                f"above sea level y={lq.level}")
        elif lq.placement == "flood":
            bands = [dt for dt in rules.depth_types
                     if (not lq.depth_types or dt.name in lq.depth_types) and dt.cave_density > 0
                     and band_ok[dt.name]]
            pockets = [p for p in rules.liquids if p.placement == "pockets"]
            if not bands and not pockets:
                out[f] = "flooding needs void cells but no reachable band has caves or pockets"
        elif lq.placement == "pools":
            if not any(rules.depth_type_by_name(n).cave_density > 0 and band_ok[n]
                       for n in lq.depth_types):
                out[f] = "pools need cave floors but none of its depth types has caves"
        elif lq.placement == "pockets":
            if not any(band_ok[n] for n in lq.depth_types):
                out[f] = "none of its depth types can occur at this size"
            elif lq.min_depth is not None and lq.min_depth > hi:
                out[f] = f"minimum depth {lq.min_depth} exceeds the deepest possible cell ({hi})"

    for ore in rules.ores:
        f = Feature("ore", ore.name)
        if ore.structure_only:
            continue
        if not any(band_ok[n] for n in ore.depth_types):
            out[f] = "none of its depth types can occur at this size"
        elif ore.min_depth is not None and ore.min_depth > hi:
            out[f] = f"minimum depth {ore.min_depth} exceeds the deepest possible cell ({hi})"
    return out


def count_features(world: World, stats: WorldStats | None = None) -> dict[Feature, int]:
    """Number of cells (columns, for ``land``) showing each feature."""
    rules = world.rules
    stats = stats or world.stats()
    counts: dict[Feature, int] = {}
    for dt in rules.depth_types:
        if not dt.structure_only:
            counts[Feature("depth_type", dt.name)] = stats.depth_types[dt.name]

    cave_bands = [dt for dt in rules.depth_types if dt.cave_density > 0]
    if cave_bands:
        # Voids per band, excluding liquid pockets (which are not caves).
        pocket_ids = {lq.id for lq in rules.liquids if lq.placement == "pockets"}
        depth, cave, liquid = (world.channels[c] for c in ("depth", "cave", "liquid"))
        per_band: dict[int, int] = {}
        for i in range(world.cell_count):
            if cave[i] and liquid[i] not in pocket_ids:
                per_band[depth[i]] = per_band.get(depth[i], 0) + 1
        for dt in cave_bands:
            counts[Feature("caves", dt.name)] = per_band.get(dt.id, 0)

    for lq in rules.liquids:
        if lq.placement != "none":
            counts[Feature("liquid", lq.name)] = stats.liquids[lq.name]
    if rules.sea is not None:
        level = rules.sea.level
        counts[Feature("land", "land")] = sum(1 for h in world.heightmap if h > level)
    for ore in rules.ores:
        if not ore.structure_only:
            counts[Feature("ore", ore.name)] = stats.ores[ore.name]
    for st in rules.structures:
        counts[Feature("structure", st.name)] = stats.structures[st.name]
    return counts


@dataclass
class Evaluation:
    seed: int
    counts: dict[Feature, int]
    min_cells: int

    @property
    def missing(self) -> list[Feature]:
        return [f for f, n in self.counts.items() if n < self.min_cells]

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def rarest(self) -> tuple[Feature, int] | None:
        if not self.counts:
            return None
        f = min(self.counts, key=lambda k: self.counts[k])
        return f, self.counts[f]

    @property
    def score(self) -> tuple[int, int]:
        present = sum(1 for n in self.counts.values() if n >= self.min_cells)
        return present, min(self.counts.values(), default=0)


@dataclass
class SearchResult:
    rules: RuleSet
    dimensions: tuple[int, int, int]
    min_cells: int
    impossible: dict[Feature, str]
    evaluations: list[Evaluation] = field(default_factory=list)

    @property
    def best(self) -> Evaluation | None:
        """The best complete world, or ``None`` if no evaluated world is complete."""
        complete = [e for e in self.evaluations if e.complete]
        return max(complete, key=lambda e: e.score) if complete else None

    @property
    def best_partial(self) -> Evaluation | None:
        return max(self.evaluations, key=lambda e: e.score) if self.evaluations else None

    def never_seen(self) -> list[Feature]:
        """Features below ``min_cells`` in every evaluated world."""
        if not self.evaluations:
            return []
        feats = list(self.evaluations[0].counts)
        return [f for f in feats if all(e.counts[f] < self.min_cells for e in self.evaluations)]


def find_seed(rules: RuleSet, seeds: Iterable[int],
              dimensions: tuple[int | None, int | None, int | None] = (None, None, None),
              min_cells: int = 1, stop_at_first: bool = True,
              progress: Callable[[Evaluation], None] | None = None) -> SearchResult:
    """Generate worlds for ``seeds`` until a complete one is found.

    If :func:`impossible_features` finds anything, no world is generated:
    the result carries the reasons and ``best`` is ``None``.
    """
    probe = World(rules, *dimensions)
    dims = probe.dimensions
    result = SearchResult(rules, dims, min_cells, impossible_features(rules, dims))
    if result.impossible:
        return result
    for seed in seeds:
        world = World(rules, *dims, seed=seed)
        stats = world.generate()
        ev = Evaluation(seed, count_features(world, stats), min_cells)
        result.evaluations.append(ev)
        if progress is not None:
            progress(ev)
        if stop_at_first and ev.complete:
            break
    return result
