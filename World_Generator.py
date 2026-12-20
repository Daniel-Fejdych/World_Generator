#!/usr/bin/env python3
"""Backwards-compatible entry point.

The program lives in the ``world_generator`` package; this file re-exports
the public names so that ``from World_Generator import WorldMap`` and
``python World_Generator.py ...`` keep working.

Prefer ``python -m world_generator`` for new scripts.
"""

from world_generator import (
    HEIGHT_CHARS,
    GenerateStats,
    RulesError,
    World,
    WorldFileError,
    WorldMap,
    height_char,
    load_rules,
)
from world_generator.cli import build_parser, main

__all__ = [
    "HEIGHT_CHARS",
    "GenerateStats",
    "RulesError",
    "World",
    "WorldFileError",
    "WorldMap",
    "build_parser",
    "height_char",
    "load_rules",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
