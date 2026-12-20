"""Command-line interface: ``python -m world_generator <command> [options]``.

Commands
--------
``generate``  build a world from a rule set (the default command)
``view``      render a previously saved world
``rules``     list / show / validate rule sets
``legacy``    the original single-channel growth model (see worldmap.py)

If the first argument is not a command name, ``generate`` is assumed, so
``python -m world_generator --seed 3`` works.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import rendering, views
from .rules import RulesError, builtin_rules, load_rules, resolve_rules_path
from .world import World, WorldFileError
from .worldmap import WorldMap

COMMANDS = ("generate", "view", "rules", "legacy")
DEFAULT_RULES = "overworld"
LEGACY_DEFAULT_SIZE = 11


# --------------------------------------------------------------------------
# parser construction
# --------------------------------------------------------------------------
def _add_view_options(p: argparse.ArgumentParser) -> None:
    out = p.add_argument_group("output")
    out.add_argument("--view", choices=views.VIEWS, default="side",
                     help="what to render: side (fixed z), front (fixed x), top "
                          "(height digits) or surface (topmost cell). Default side")
    out.add_argument("--slice", type=int, default=None, metavar="N",
                     help="slice index for side/front views (default: the middle)")
    out.add_argument("--all", action="store_true",
                     help="render every slice for side/front views")
    out.add_argument("--channel", choices=views.CHANNEL_VIEWS, default="composite",
                     help="which per-cell value to draw in side/front views (default composite)")
    out.add_argument("--legend", action="store_true", help="print the character legend")
    out.add_argument("--stats", action="store_true", help="print detailed statistics")
    out.add_argument("--quiet", action="store_true", help="do not render the world")


def _build_generate(sub) -> None:
    p = sub.add_parser("generate", help="generate a world from a rule set",
                       description="Generate a world from a rule set and render it.")
    p.add_argument("--rules", default=DEFAULT_RULES, metavar="NAME|FILE",
                   help=f"built-in rule set name or path to a JSON rule file "
                        f"(default {DEFAULT_RULES}; see 'rules list')")
    p.add_argument("-x", type=int, default=None, help="override world size along x")
    p.add_argument("-y", type=int, default=None, help="override world height (y)")
    p.add_argument("-z", type=int, default=None, help="override world size along z")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p.add_argument("--save", metavar="FILE", default=None, help="write the world to FILE (JSON)")
    _add_view_options(p)


def _build_view(sub) -> None:
    p = sub.add_parser("view", help="render a saved world",
                       description="Load a world saved with 'generate --save' and render it.")
    p.add_argument("file", help="world file written by --save")
    _add_view_options(p)


def _build_rules(sub) -> None:
    p = sub.add_parser("rules", help="list, show or validate rule sets")
    rs = p.add_subparsers(dest="rules_command", required=True)
    lst = rs.add_parser("list", help="list built-in rule sets")
    lst.add_argument("--time", type=int, default=None, metavar="N",
                     help="time an N^3 world for each rule set and list them fastest first "
                          "(N must be > every rule set's base_height; 64 works for the built-ins)")
    show = rs.add_parser("show", help="print a rule set as JSON")
    show.add_argument("rules", metavar="NAME|FILE")
    val = rs.add_parser("validate", help="check a rule file and summarise it")
    val.add_argument("rules", metavar="NAME|FILE")


def _build_legacy(sub) -> None:
    p = sub.add_parser("legacy", help="the original growth-model generator",
                       description="Original single-value growth model (values grow "
                                   "along the x-axis).", epilog=rendering.legend())
    p.add_argument("-x", type=int, default=None, help=f"grid size along i (default {LEGACY_DEFAULT_SIZE})")
    p.add_argument("-y", type=int, default=None, help=f"grid size along j (default {LEGACY_DEFAULT_SIZE})")
    p.add_argument("-z", type=int, default=None, help=f"grid size along k (default {LEGACY_DEFAULT_SIZE})")
    p.add_argument("--seed", type=int, default=None, help="random seed")
    p.add_argument("--threshold", type=int, default=None,
                   help=f"height counted as 'threshold hit' (default {WorldMap.DEFAULT_THRESHOLD})")
    p.add_argument("--randomise", type=int, metavar="N", default=None,
                   help="run N randomise passes after generation / loading")
    p.add_argument("--randomise-offset", type=int, default=1, metavar="D")
    p.add_argument("--no-clamp", action="store_true", help="allow negative heights")
    p.add_argument("--simultaneous", action="store_true", help="buffered randomise pass")
    p.add_argument("--axis", choices=rendering.AXES, default="j", help="axis to slice along")
    p.add_argument("--print-rows", action="store_true", help="print raw rows as Python lists")
    p.add_argument("--legend", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--save", metavar="FILE", default=None)
    p.add_argument("--load", metavar="FILE", default=None)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="world_generator",
        description="Rule-driven 3-D world generator with ASCII output.",
        epilog="Run 'world_generator <command> -h' for command options.")
    sub = p.add_subparsers(dest="command", required=True)
    _build_generate(sub)
    _build_view(sub)
    _build_rules(sub)
    _build_legacy(sub)
    return p


# --------------------------------------------------------------------------
# command implementations
# --------------------------------------------------------------------------
def _render_world(world: World, args: argparse.Namespace) -> None:
    if args.stats:
        print(world.stats().format())
    if args.quiet:
        return
    if args.all and args.view in ("side", "front"):
        count = world.z if args.view == "side" else world.x
        blocks = [views.render(world, args.view, n, args.channel) for n in range(count)]
        print("\n\n".join(blocks))
    else:
        print(views.render(world, args.view, args.slice, args.channel))
    if args.legend:
        print(views.legend(world.rules))


def _validate_view_args(parser: argparse.ArgumentParser, args: argparse.Namespace,
                        world: World) -> None:
    if args.slice is not None:
        limit = world.z if args.view == "side" else world.x
        if args.view not in ("side", "front"):
            parser.error("--slice only applies to side/front views")
        if not 0 <= args.slice < limit:
            parser.error(f"--slice must be in 0..{limit - 1} for this view")


def _summary(stats) -> str:
    """One-line summary used after generating / loading."""
    liquids = ", ".join(f"{k}={v}" for k, v in stats.liquids.items()) or "none"
    ores = ", ".join(f"{k}={v}" for k, v in stats.ores.items()) or "none"
    text = (f"surface y {stats.surface_min}-{stats.surface_max}, caves {stats.caves}, "
            f"liquids: {liquids}; ores: {ores}")
    if stats.structures:
        text += "; structures (cells): " + ", ".join(f"{k}={v}" for k, v in stats.structures.items())
    return text


def cmd_generate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    for name in ("x", "y", "z"):
        v = getattr(args, name)
        if v is not None and v < (2 if name == "y" else 1):
            parser.error(f"-{name} must be >= {2 if name == 'y' else 1}, got {v}")
    rules = load_rules(args.rules)
    seed = args.seed if args.seed is not None else _random_seed()
    world = World(rules, args.x, args.y, args.z, seed=seed)
    stats = world.generate()
    print(f"Generated {world.x}x{world.y}x{world.z} world with rules '{rules.name}' "
          f"(seed={seed}); {_summary(stats)}")
    _validate_view_args(parser, args, world)
    _render_world(world, args)
    if args.save:
        world.save(args.save)
        print(f"Saved to {args.save}")
    return 0


def cmd_view(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    world = World.load(args.file)
    print(f"Loaded {world.x}x{world.y}x{world.z} world with rules "
          f"'{world.rules.name}' (seed={world.seed}) from {args.file}")
    _validate_view_args(parser, args, world)
    _render_world(world, args)
    return 0


def cmd_rules(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.rules_command == "list":
        entries = [load_rules(path) for path in builtin_rules().values()]
        if args.time is not None:
            from .benchmark import min_cube, time_cube

            timed = []
            for rules in entries:
                if args.time < min_cube(rules):
                    parser.error(f"--time {args.time} is too small for '{rules.name}' "
                                 f"(needs at least {min_cube(rules)})")
                timed.append((time_cube(rules, args.time).seconds, rules))
            timed.sort(key=lambda t: t[0])
            print(f"Built-in rule sets, fastest first for a {args.time}^3 world:")
            for seconds, rules in timed:
                x, y, z = rules.dimensions
                print(f"{rules.name:<14} {seconds:6.2f} s  {x}x{y}x{z:<4} {rules.description}")
            return 0
        for rules in entries:
            x, y, z = rules.dimensions
            print(f"{rules.name:<14} {x}x{y}x{z:<4} {rules.description}")
        return 0
    if args.rules_command == "show":
        path = resolve_rules_path(args.rules)
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2))
        return 0
    rules = load_rules(args.rules)   # validate
    x, y, z = rules.dimensions
    print(f"OK: '{rules.name}' ({resolve_rules_path(args.rules)})")
    print(f"  dimensions {x}x{y}x{z}, terrain {rules.terrain.generator}, "
          f"base {rules.terrain.base_height} +/- {rules.terrain.amplitude}")
    print(f"  {len(rules.depth_types)} depth types: "
          + ", ".join(dt.name for dt in rules.depth_types))
    print(f"  {len(rules.liquids)} liquids: "
          + (", ".join(f"{lq.name} ({lq.placement})" for lq in rules.liquids) or "none"))
    print(f"  {len(rules.ores)} ores: " + (", ".join(o.name for o in rules.ores) or "none"))
    print(f"  {len(rules.structures)} structures: "
          + (", ".join(f"{st.name} ({st.placement})" for st in rules.structures) or "none"))
    return 0


def cmd_legacy(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    for name in ("x", "y", "z"):
        v = getattr(args, name)
        if v is not None and v < 1:
            parser.error(f"-{name} must be >= 1, got {v}")
    if args.randomise is not None and args.randomise < 0:
        parser.error(f"--randomise must be >= 0, got {args.randomise}")
    if args.randomise_offset < 0:
        parser.error(f"--randomise-offset must be >= 0, got {args.randomise_offset}")
    if args.load and any(getattr(args, n) is not None for n in ("x", "y", "z")):
        print("warning: -x/-y/-z are ignored when using --load", file=sys.stderr)

    if args.load:
        w = WorldMap.load(args.load, seed=args.seed)
        if args.threshold is not None:
            w.threshold = args.threshold
        s = w.stats()
        print(f"Loaded {w.x}x{w.y}x{w.z} world from {args.load} "
              f"(threshold_hit={s.threshold_hit}, max={s.max_height}, "
              f"mean={s.mean_height:.2f}, population={s.population})")
    else:
        x = args.x if args.x is not None else LEGACY_DEFAULT_SIZE
        y = args.y if args.y is not None else LEGACY_DEFAULT_SIZE
        z = args.z if args.z is not None else LEGACY_DEFAULT_SIZE
        threshold = args.threshold if args.threshold is not None else WorldMap.DEFAULT_THRESHOLD
        w = WorldMap(x, y, z, seed=args.seed, threshold=threshold)
        s = w.generate()
        print(f"Generated {x}x{y}x{z} world (seed={args.seed}, "
              f"threshold_hit={s.threshold_hit}, max={s.max_height}, "
              f"mean={s.mean_height:.2f}, population={s.population})")

    if args.randomise:
        w.randomise(max_offset=args.randomise_offset, iterations=args.randomise,
                    clamp=not args.no_clamp, simultaneous=args.simultaneous)
        s = w.stats()
        print(f"Randomised x{args.randomise} (offset={args.randomise_offset}, "
              f"clamp={not args.no_clamp}, simultaneous={args.simultaneous}; "
              f"now max={s.max_height}, mean={s.mean_height:.2f})")

    if not args.quiet:
        if args.print_rows:
            w.print_world()
        else:
            w.print_map(axis=args.axis)
            if args.legend:
                print(rendering.legend())
    if args.save:
        w.save(args.save)
        print(f"Saved to {args.save}")
    return 0


def _random_seed() -> int:
    import random

    return random.randrange(2**31)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the exit code: 0 ok, 1 runtime error, 2 usage error."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help")):
        argv.insert(0, "generate")
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = {"generate": cmd_generate, "view": cmd_view,
               "rules": cmd_rules, "legacy": cmd_legacy}[args.command]
    try:
        return handler(parser, args)
    except (RulesError, WorldFileError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
