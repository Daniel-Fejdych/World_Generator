#!/usr/bin/env python3
"""Find the largest cubic world a rule set can generate within a time budget,
or rank all built-in rule sets by generation speed.

Examples::

    python scripts/max_cube.py --rules overworld --seconds 5
    python scripts/max_cube.py --all --seconds 2          # rank built-ins by largest cube
    python scripts/max_cube.py --all --cube 64            # rank built-ins by time for a 64^3 world

The search measures full generations, extrapolating with cubic scaling and
then tightening the bracket, so it takes a few runs of up to the budget
each. Results depend on the machine, the seed and background load; treat
them as estimates. Cubes smaller than ``base_height + 1`` are impossible
for a rule set, which is reported.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world_generator import builtin_rules, load_rules
from world_generator.benchmark import CubeResult, largest_cube, min_cube, time_cube
from world_generator.rules import RulesError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    who = p.add_mutually_exclusive_group()
    who.add_argument("--rules", default=None, metavar="NAME|FILE", help="rule set to measure")
    who.add_argument("--all", action="store_true", help="measure every built-in rule set and rank them")
    p.add_argument("--seconds", type=float, default=5.0, metavar="X",
                   help="time budget for one generation (default 5)")
    p.add_argument("--cube", type=int, default=None, metavar="N",
                   help="instead of searching, time a fixed N^3 world")
    p.add_argument("--seed", type=int, default=0, help="seed used for the timed worlds (default 0)")
    p.add_argument("--max-n", type=int, default=1024, help="never try cubes larger than this")
    p.add_argument("--measurements", type=int, default=10,
                   help="maximum number of timed generations per rule set (default 10)")
    p.add_argument("--quiet", action="store_true", help="do not print every measurement")
    args = p.parse_args(argv)
    if not args.all and args.rules is None:
        args.rules = "overworld"
    return args


def report(result: CubeResult) -> str:
    name = result.rules.name
    if result.best is None:
        m = result.too_slow
        return (f"{name}: no cube fits in {result.budget:.1f} s - the smallest valid cube "
                f"({m.n}^3 = {m.cells:,} cells) took {m.seconds:.2f} s")
    b = result.best
    line = (f"{name}: largest cube within {result.budget:.1f} s is {b.n}^3 = {b.cells:,} cells "
            f"({b.seconds:.2f} s, {b.cells_per_second:,.0f} cells/s)")
    if result.too_slow is not None:
        line += f"; {result.too_slow.n}^3 took {result.too_slow.seconds:.2f} s"
        if not result.exact:
            line += f" (true maximum is between {b.n} and {result.too_slow.n - 1})"
    elif b.n >= result.max_n:
        line += " (hit --max-n)"
    else:
        line += " (measurement budget exhausted; the maximum may be larger)"
    return line


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seconds <= 0 or (args.cube is not None and args.cube < 2):
        print("error: --seconds must be positive and --cube >= 2", file=sys.stderr)
        return 2
    try:
        targets = ([load_rules(p) for p in builtin_rules().values()] if args.all
                   else [load_rules(args.rules)])
    except RulesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cube is not None:
        rows = []
        for rules in targets:
            if args.cube < min_cube(rules):
                print(f"{rules.name}: a {args.cube}^3 cube is too small "
                      f"(needs at least {min_cube(rules)}^3 because base_height="
                      f"{rules.terrain.base_height})")
                continue
            m = time_cube(rules, args.cube, args.seed)
            rows.append((rules.name, m))
            if not args.quiet:
                print(f"{rules.name}: {m.n}^3 in {m.seconds:.2f} s ({m.cells_per_second:,.0f} cells/s)")
        if len(rows) > 1:
            print(f"\nRanking by speed for a {args.cube}^3 world (fastest first):")
            for rank, (name, m) in enumerate(sorted(rows, key=lambda r: r[1].seconds), 1):
                print(f"  {rank}. {name:<14} {m.seconds:6.2f} s  {m.cells_per_second:>12,.0f} cells/s")
        return 0

    results = []
    for rules in targets:
        progress = None if args.quiet else (
            lambda m, n=rules.name: print(f"  {n}: {m.n}^3 -> {m.seconds:.2f} s"))
        result = largest_cube(rules, args.seconds, args.seed, args.max_n,
                              args.measurements, progress=progress)
        results.append(result)
        print(report(result))
    if len(results) > 1:
        print(f"\nRanking by largest cube within {args.seconds:.1f} s (fastest first):")
        ranked = sorted(results, key=lambda r: (r.best.n if r.best else 0,
                                                r.best.cells_per_second if r.best else 0),
                        reverse=True)
        for rank, r in enumerate(ranked, 1):
            if r.best is None:
                print(f"  {rank}. {r.rules.name:<14} (no cube fits)")
            else:
                print(f"  {rank}. {r.rules.name:<14} {r.best.n:>4}^3  {r.best.cells:>12,} cells  "
                      f"{r.best.cells_per_second:>12,.0f} cells/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
