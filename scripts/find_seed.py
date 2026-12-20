#!/usr/bin/env python3
"""Search for a seed whose world shows every feature a rule set allows.

Typical use::

    python scripts/find_seed.py --rules overworld
    python scripts/find_seed.py --rules my_rules.json --seeds 100 --min-cells 5 --best --save best.json

The script first checks statically whether every feature *can* occur at the
chosen size; if not it says which cannot and why, and exits with status 1
without generating anything. Otherwise it generates worlds for successive
seeds (0, 1, 2, ... or random seeds with ``--random``) and stops at the first
complete world, or evaluates all of them with ``--best`` and keeps the one
whose rarest feature is most abundant. If no complete world turns up it
lists the features that never appeared together with a hint.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world_generator import World, load_rules, views
from world_generator.rules import RulesError
from world_generator.search import Evaluation, find_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rules", default="overworld", metavar="NAME|FILE",
                   help="rule set to search (default overworld)")
    p.add_argument("-x", type=int, default=None, help="override world size along x")
    p.add_argument("-y", type=int, default=None, help="override world height")
    p.add_argument("-z", type=int, default=None, help="override world size along z")
    p.add_argument("--seeds", type=int, default=25, metavar="N",
                   help="how many seeds to try at most (default 25)")
    p.add_argument("--start", type=int, default=0, help="first seed (default 0)")
    p.add_argument("--random", action="store_true", help="try random seeds instead of consecutive ones")
    p.add_argument("--min-cells", type=int, default=1, metavar="M",
                   help="a feature counts as present from M cells (default 1)")
    p.add_argument("--best", action="store_true",
                   help="evaluate all seeds and keep the best complete world instead of stopping at the first")
    p.add_argument("--save", metavar="FILE", help="save the chosen world to FILE")
    p.add_argument("--show", action="store_true", help="render the chosen world (middle side slice)")
    p.add_argument("--quiet", action="store_true", help="only print the final result")
    return p.parse_args(argv)


def describe(ev: Evaluation) -> str:
    if ev.complete:
        f, n = ev.rarest
        return f"seed {ev.seed}: complete (rarest: {f.label} = {n})"
    missing = ", ".join(f.label for f in ev.missing)
    return f"seed {ev.seed}: missing {missing}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seeds < 1 or args.min_cells < 1:
        print("error: --seeds and --min-cells must be >= 1", file=sys.stderr)
        return 2
    try:
        rules = load_rules(args.rules)
    except RulesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.random:
        seeds = [random.randrange(2**31) for _ in range(args.seeds)]
    else:
        seeds = range(args.start, args.start + args.seeds)

    try:
        result = find_seed(rules, seeds, (args.x, args.y, args.z), args.min_cells,
                           stop_at_first=not args.best,
                           progress=None if args.quiet else lambda ev: print(describe(ev)))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    x, y, z = result.dimensions

    if result.impossible:
        print(f"No world of {x}x{y}x{z} with rules '{rules.name}' can show every feature:")
        for feat, reason in result.impossible.items():
            print(f"  {feat.label}: {reason}")
        print("Change the rules or the size (-x/-y/-z) and try again.")
        return 1

    best = result.best
    if best is None:
        tried = len(result.evaluations)
        print(f"No complete world found in {tried} seed(s) for '{rules.name}' at {x}x{y}x{z}.")
        never = result.never_seen()
        if never:
            print("Features that never reached "
                  f"{args.min_cells} cell(s) in any of them:")
            for feat in never:
                print(f"  {feat.label}: {hint(rules, feat)}")
        partial = result.best_partial
        if partial is not None:
            print(f"Best partial world: seed {partial.seed} "
                  f"({partial.score[0]}/{len(partial.counts)} features).")
        print("Every feature is possible at this size, so more seeds (--seeds), "
              "a larger world or higher chances in the rules may help.")
        return 1

    print(f"\nSeed {best.seed} generates every feature of '{rules.name}' at {x}x{y}x{z}"
          f" (checked {len(result.evaluations)} seed(s)):")
    width = max(len(f.label) for f in best.counts)
    for feat, n in best.counts.items():
        unit = "columns" if feat.kind == "land" else "cells"
        print(f"  {feat.label:<{width}}  {n:>8} {unit}")
    print(f"Reproduce with: python -m world_generator --rules {args.rules} "
          f"-x {x} -y {y} -z {z} --seed {best.seed}")

    if args.save or args.show:
        world = World(rules, x, y, z, seed=best.seed)
        world.generate()
        if args.show:
            print(views.render(world, "side"))
            print(views.legend(rules))
        if args.save:
            world.save(args.save)
            print(f"Saved to {args.save}")
    return 0


def hint(rules, feat) -> str:
    """A short suggestion for a feature that never appeared."""
    if feat.kind == "ore":
        ore = rules.ore_by_id(next(o.id for o in rules.ores if o.name == feat.name))
        return (f"chance {ore.chance} per eligible cell in {', '.join(ore.depth_types)}"
                f" - raise the chance, widen its depth types or enlarge the world")
    if feat.kind == "liquid":
        lq = rules.liquid_by_name(feat.name)
        if lq.placement in ("pools", "pockets"):
            return f"{lq.placement} with chance {lq.chance} - raise the chance or the cave density"
        return f"{lq.placement} at level {lq.level} - few or no cells qualify; adjust the level"
    if feat.kind == "caves":
        return "the band is thin or rarely reached - raise cave_density or the band thickness"
    if feat.kind == "depth_type":
        return "the band is only reached under the highest terrain - lower its start depth"
    if feat.kind == "structure":
        return ("no position satisfied the placement rule - raise max_slope, widen the depth types or "
                "limits, or lower min_spacing")
    return "raise the terrain amplitude or lower the sea level"


if __name__ == "__main__":
    raise SystemExit(main())
