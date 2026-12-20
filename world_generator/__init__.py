"""world_generator - a rule-driven 3-D world generator with ASCII output.

Quick start::

    from world_generator import World, load_rules

    world = World(load_rules("overworld"), seed=42)
    stats = world.generate()
    print(stats.format())
    print(world.cell(10, 30, 10))        # e.g. {'depth': 3, 'cave': 0, 'liquid': 0, 'ore': 1}

Every cell holds several integers ("channels"): ``depth`` (stratum id),
``cave`` (void or not), ``liquid`` (liquid id), ``ore`` (ore id) and
``structure`` (id of the structure that placed the cell). What the ids mean
is defined by a JSON *rule set*; see ``world_generator/rules/*.json`` and the
README.

Module layout
-------------
* :mod:`world_generator.rules`      - rule-set schema, validation, loading
* :mod:`world_generator.structures` - structure files, rotation, stamping into worlds
* :mod:`world_generator.world`      - ``World`` container, stats, save/load
* :mod:`world_generator.generation` - the six-stage pipeline
* :mod:`world_generator.search`     - find seeds whose worlds show every feature
* :mod:`world_generator.benchmark`  - timing helpers (largest cube in N seconds)
* :mod:`world_generator.viewer3d`   - viewer geometry (camera, strips; used by the Tk viewer)
* :mod:`world_generator.glmesh`     - numpy meshing + worker entry points for the OpenGL viewer
* :mod:`world_generator.viewer_settings` - settings file shared by both viewers
* :mod:`world_generator.editing`    - cell editing (brushes, picking, undo) for the viewer
* :mod:`world_generator.rules_schema` - rule-format description for the rule-set editor
* :mod:`world_generator.noise`      - fractal value noise (2-D / 3-D)
* :mod:`world_generator.views`      - ASCII renderings of a ``World``
* :mod:`world_generator.cli`        - command-line interface
* :mod:`world_generator.worldmap`, ``stats``, ``rendering``, ``storage``
  - the original single-value growth model ("legacy"), kept intact
"""

from .noise import ValueNoise
from .rendering import HEIGHT_CHARS, height_char
from .rules import (
    AIR_ID,
    NO_LIQUID,
    RulesError,
    RuleSet,
    builtin_rules,
    load_rules,
    parse_rules,
)
from .stats import GenerateStats, compute_stats
from .structures import Structure, StructureError, load_structure
from .world import CHANNELS, World, WorldFileError, WorldStats
from .worldmap import WorldMap

__version__ = "3.7.0"

__all__ = [
    "AIR_ID",
    "CHANNELS",
    "HEIGHT_CHARS",
    "NO_LIQUID",
    "GenerateStats",
    "RuleSet",
    "RulesError",
    "Structure",
    "StructureError",
    "ValueNoise",
    "World",
    "WorldFileError",
    "WorldMap",
    "WorldStats",
    "__version__",
    "builtin_rules",
    "compute_stats",
    "height_char",
    "load_rules",
    "load_structure",
    "parse_rules",
]
