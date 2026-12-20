"""Declarative description of the rule-file format for the rule-set editor.

:mod:`world_generator.rules` is the authority on what a rule file *means*
(its ``parse_rules`` validates every document the editor produces). This
module only describes the *shape* of the document for user interfaces: the
fields of every section and list item, their kinds, defaults, limits and a
one-line help text. ``scripts/rules_editor.py`` builds all of its forms
from these tables, so adding a feature to the rules means:

1. extend the dataclass + parser in :mod:`world_generator.rules`,
2. add a :class:`Field` here (``tests/test_rules_editor.py`` fails until the
   schema covers every dataclass field),

and the editor picks it up without further changes.

Field kinds
-----------
``str`` / ``text``   free text (single line / multi-line)
``int`` / ``float``  numbers with optional ``lo`` / ``hi`` limits
``int_or_null``      integer or empty (``null``)
``char``             exactly one non-blank character
``color``            ``"#rrggbb"`` or empty
``choice``           one of ``choices``
``depth_range``      ``[from, to]`` with ``to`` possibly ``null``
``name_list``        list of depth-type names
``bool``             true / false
``file``             path of a structure file (relative to the rule file)

``applies_to`` restricts a field to some values of the item's ``placement``
and ``not_when`` hides it while another field has a given value (used for
``structure_only``); ``required`` fields are always written, optional ones
are omitted from the document when empty.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

from . import rules as rules_mod
from .rules import (
    FORMAT_TAG,
    LIQUID_PLACEMENTS,
    STRUCTURE_PLACEMENTS,
    RulesError,
    builtin_rules,
    parse_rules,
)


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    kind: str
    default: Any = None
    help: str = ""
    required: bool = False
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    applies_to: tuple[str, ...] = ()          # values of the list item's "placement" this applies to
    dataclass_field: str | None = None        # name in the parsed dataclass (None = not a dataclass field)
    not_when: tuple[str, Any] | None = None   # (key, value): hidden while item[key] == value


@dataclass(frozen=True)
class ListSpec:
    key: str
    label: str
    item_label: str
    fields: tuple[Field, ...]
    dataclass: type
    template: dict = field(default_factory=dict)


GENERAL_FIELDS: tuple[Field, ...] = (
    Field("name", "Name", "str", "", "Shown in output and stored in saved worlds.", required=True),
    Field("description", "Description", "text", "", "Free text shown by 'rules list' and in the viewer."),
)
DIMENSION_FIELDS: tuple[Field, ...] = (
    Field("x", "Width (x)", "int", 64, "Default world size along x (>= 1); the CLI can override it.", True, lo=1),
    Field("y", "Height (y)", "int", 64, "Default world height (>= 2). Must exceed the terrain base height.", True, lo=2),
    Field("z", "Depth (z)", "int", 48, "Default world size along z (>= 1).", True, lo=1),
)
TERRAIN_FIELDS: tuple[Field, ...] = (
    Field("generator", "Generator", "choice", "noise", "'noise': fractal value noise; 'flat': every column at base height.",
          True, choices=("noise", "flat"), dataclass_field="generator"),
    Field("base_height", "Base height", "int", 40, "Mean surface y (0 <= base < world height).", True, lo=0,
          dataclass_field="base_height"),
    Field("amplitude", "Amplitude", "int", 10, "Noise: surface spans base +/- amplitude (0 for flat).", lo=0,
          dataclass_field="amplitude"),
    Field("scale", "Feature scale", "float", 16.0, "Size of the largest surface features, in cells (> 0).", lo=0.001,
          dataclass_field="scale"),
    Field("octaves", "Octaves", "int", 4, "Levels of detail (1..16).", lo=1, hi=16, dataclass_field="octaves"),
    Field("persistence", "Persistence", "float", 0.5, "How much each finer octave contributes (0 < p <= 1).",
          lo=0.001, hi=1, dataclass_field="persistence"),
    Field("lacunarity", "Lacunarity", "float", 2.0, "How much finer each octave is (>= 1).", lo=1,
          dataclass_field="lacunarity"),
)
CAVE_FIELDS: tuple[Field, ...] = (
    Field("scale", "Cave scale", "float", 8.0, "Cave feature size in cells (> 0).", lo=0.001, dataclass_field="scale"),
    Field("octaves", "Octaves", "int", 2, "Levels of detail of the cave noise (1..16).", lo=1, hi=16,
          dataclass_field="octaves"),
    Field("persistence", "Persistence", "float", 0.5, "0 < p <= 1.", lo=0.001, hi=1, dataclass_field="persistence"),
    Field("lacunarity", "Lacunarity", "float", 2.0, ">= 1.", lo=1, dataclass_field="lacunarity"),
    Field("char", "Character", "char", ".", "Character for empty void cells in text renderings.", dataclass_field="char"),
)
COMMON_ITEM_FIELDS: tuple[Field, ...] = (
    Field("name", "Name", "str", "", "Unique name (ores and liquids refer to depth types by name).", True,
          dataclass_field="name"),
    Field("char", "Character", "char", "", "Single non-blank character, unique within the rule set.", True,
          dataclass_field="char"),
    Field("color", "Colour", "color", "", "#rrggbb used by the 3-D viewer (optional).", dataclass_field="color"),
    Field("id", "Id", "int_or_null", None, "Integer stored in the world's channel (optional; default = position + 1).",
          lo=1, hi=32767, dataclass_field="id"),
)
DEPTH_TYPE_FIELDS: tuple[Field, ...] = COMMON_ITEM_FIELDS + (
    Field("structure_only", "Structure-only material", "bool", False,
          "No depth band: the block never occurs naturally and exists for structures and editing.",
          dataclass_field="structure_only"),
    Field("depth", "Depth band [from, to]", "depth_range", [0, 0],
          "Depth below the surface, inclusive. Bands must be contiguous from 0; the last must be open (empty 'to').",
          True, dataclass_field="depth_from", not_when=("structure_only", True)),
    Field("cave_density", "Cave density", "float", 0.0, "Fraction of the band hollowed out (0..1).", lo=0, hi=1,
          dataclass_field="cave_density", not_when=("structure_only", True)),
)
LIQUID_FIELDS: tuple[Field, ...] = COMMON_ITEM_FIELDS + (
    Field("placement", "Placement", "choice", "pools",
          "sea: fills air up to a level | flood: fills voids up to a level | pools: collects on cave floors | "
          "pockets: blobs encased in rock | none: structures and editing only.", True,
          choices=LIQUID_PLACEMENTS, dataclass_field="placement"),
    Field("level", "Level (y)", "int", 0, "Absolute y up to which the sea / flood fills.", lo=0,
          applies_to=("sea", "flood"), dataclass_field="level"),
    Field("depth_types", "Depth types", "name_list", [], "Depth types the liquid may occur in (flood: optional filter).",
          applies_to=("flood", "pools", "pockets"), dataclass_field="depth_types"),
    Field("chance", "Chance", "float", 0.01, "Probability per eligible cell that a pool / pocket starts there (0..1).",
          lo=0, hi=1, applies_to=("pools", "pockets"), dataclass_field="chance"),
    Field("size", "Max size", "int", 16, "Maximum cells per pool / pocket.", lo=1, hi=100000,
          applies_to=("pools", "pockets"), dataclass_field="size"),
    Field("height", "Pool height", "int", 1, "Maximum layers a pool stacks above its floor.", lo=1, hi=1000,
          applies_to=("pools",), dataclass_field="height"),
    Field("depth", "Depth limits [min, max]", "depth_range", None,
          "Optional depth-below-surface limits for pockets (either may be empty).",
          applies_to=("pockets",), dataclass_field="min_depth"),
)
ORE_FIELDS: tuple[Field, ...] = COMMON_ITEM_FIELDS + (
    Field("structure_only", "Structure-only material", "bool", False,
          "Never spawns naturally; exists for structures and editing.", dataclass_field="structure_only"),
    Field("depth_types", "Depth types", "name_list", [], "Depth types the ore may occur in (at least one).", True,
          dataclass_field="depth_types", not_when=("structure_only", True)),
    Field("chance", "Chance", "float", 0.01,
          "Probability per eligible solid cell that a vein starts there (0..1; chances per depth type sum to <= 1).",
          True, lo=0, hi=1, dataclass_field="chance", not_when=("structure_only", True)),
    Field("vein_size", "Vein size", "int", 1, "Maximum cells per vein (random walk).", lo=1, hi=10000,
          dataclass_field="vein_size", not_when=("structure_only", True)),
    Field("depth", "Depth limits [min, max]", "depth_range", None,
          "Optional depth-below-surface limits (either may be empty).", dataclass_field="min_depth",
          not_when=("structure_only", True)),
)
STRUCTURE_FIELDS: tuple[Field, ...] = (
    Field("name", "Name", "str", "", "Unique name of the structure rule.", True, dataclass_field="name"),
    Field("file", "Structure file", "file", "",
          "Structure JSON file (relative to this rule file, the current directory, or a built-in name). "
          "'Edit in 3-D editor' creates or edits it.", True, dataclass_field="file"),
    Field("char", "Character", "char", "", "Optional character for the text 'structure' view.",
          dataclass_field="char"),
    Field("color", "Colour", "color", "", "#rrggbb for the viewer's structure view (optional).",
          dataclass_field="color"),
    Field("id", "Id", "int_or_null", None, "Integer stored in the world's structure channel (optional).",
          lo=1, hi=32767, dataclass_field="id"),
    Field("placement", "Placement", "choice", "surface",
          "surface: on top of the ground | underground: inside solid rock of the depth types | "
          "cave_floor: on the floor of a cave in the depth types.", True, choices=STRUCTURE_PLACEMENTS,
          dataclass_field="placement"),
    Field("count", "Count", "int", 1, "Placements per world (each tried up to 30 times).", lo=0, hi=100000,
          dataclass_field="count"),
    Field("density", "Density", "float", 0.0, "Additional placements per 1000 surface columns.", lo=0,
          dataclass_field="density"),
    Field("depth_types", "Depth types", "name_list", [], "Depth types the anchor may be placed in.",
          applies_to=("underground", "cave_floor"), dataclass_field="depth_types"),
    Field("depth", "Depth limits [min, max]", "depth_range", None,
          "Optional depth-below-surface limits for the anchor.", applies_to=("underground", "cave_floor"),
          dataclass_field="min_depth"),
    Field("rotate", "Random rotation", "bool", True, "Allow random quarter turns around the vertical axis.",
          dataclass_field="rotate"),
    Field("min_spacing", "Minimum spacing", "int", 0, "Minimum horizontal distance between anchors (cells).",
          lo=0, dataclass_field="min_spacing"),
    Field("max_slope", "Max slope", "int", 2, "Surface: largest allowed height difference under the footprint.",
          lo=0, applies_to=("surface",), dataclass_field="max_slope"),
    Field("sink", "Sink", "int", 0, "Surface: how many cells the anchor is lowered into the ground.", lo=0,
          applies_to=("surface",), dataclass_field="sink"),
    Field("level_ground", "Level the ground", "bool", True,
          "Surface: fill the ground under the footprint up to the structure's floor.", applies_to=("surface",),
          dataclass_field="level_ground"),
)

LISTS: tuple[ListSpec, ...] = (
    ListSpec("depth_types", "Depth types", "depth type", DEPTH_TYPE_FIELDS, rules_mod.DepthType,
             {"name": "layer", "char": "#", "depth": [0, None]}),
    ListSpec("liquids", "Liquids", "liquid", LIQUID_FIELDS, rules_mod.LiquidRule,
             {"name": "water", "char": "~", "placement": "pools", "depth_types": [], "chance": 0.02, "size": 16}),
    ListSpec("ores", "Ores", "ore", ORE_FIELDS, rules_mod.OreRule,
             {"name": "ore", "char": "o", "depth_types": [], "chance": 0.01, "vein_size": 2}),
    ListSpec("structures", "Structures", "structure", STRUCTURE_FIELDS, rules_mod.StructureRule,
             {"name": "structure", "file": "", "placement": "surface", "count": 1}),
)
SECTIONS: dict[str, tuple[Field, ...]] = {
    "general": GENERAL_FIELDS, "dimensions": DIMENSION_FIELDS, "terrain": TERRAIN_FIELDS, "caves": CAVE_FIELDS,
}
# Dataclass fields that are represented by another schema field or by structure.
COVERED_INDIRECTLY = {
    rules_mod.DepthType: {"depth_to"},                 # part of the "depth" range
    rules_mod.LiquidRule: {"max_depth"},               # part of the "depth" range
    rules_mod.OreRule: {"max_depth"},
    rules_mod.StructureRule: {"max_depth", "structure"},   # the loaded structure itself
}
SECTION_DATACLASSES = {"terrain": rules_mod.TerrainRules, "caves": rules_mod.CaveRules}


# --------------------------------------------------------------------------
# documents
# --------------------------------------------------------------------------
def new_document(name: str = "new_rules") -> dict:
    """A minimal valid rule document to start from."""
    return {
        "format": FORMAT_TAG,
        "name": name,
        "description": "",
        "dimensions": {"x": 48, "y": 48, "z": 48},
        "terrain": {"generator": "noise", "base_height": 28, "amplitude": 8, "scale": 16, "octaves": 4,
                    "persistence": 0.5, "lacunarity": 2.0},
        "caves": {"scale": 8, "octaves": 2, "persistence": 0.5, "lacunarity": 2.0, "char": "."},
        "depth_types": [
            {"name": "surface", "char": "^", "depth": [0, 0], "color": "#5c9e47"},
            {"name": "soil", "char": ":", "depth": [1, 3], "color": "#8a6a45"},
            {"name": "rock", "char": "#", "depth": [4, None], "cave_density": 0.1, "color": "#8c8c8c"},
        ],
        "liquids": [],
        "ores": [],
    }


def document_from_builtin(name: str) -> dict:
    path = builtin_rules()[name]
    return json.loads(path.read_text(encoding="utf-8"))


def load_document(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise RulesError("rule file must contain a JSON object")
    data.setdefault("format", FORMAT_TAG)
    for key in ("liquids", "ores", "depth_types", "structures"):
        data.setdefault(key, [])
    data.setdefault("caves", {})
    data.setdefault("terrain", {})
    data.setdefault("dimensions", {})
    return data


def save_document(doc: dict, path: str, base_dir: str | None = None, inline_structures: bool = False,
                  skip_missing_structures: bool = False) -> None:
    """Write ``doc`` as JSON. With ``inline_structures`` every structure
    ``file`` reference is replaced by the file's contents (``definition``),
    so the copy is self-contained (used for temporary copies handed to the
    viewer); ``skip_missing_structures`` drops references that cannot be
    resolved instead of failing."""
    out = clean_document(doc)
    if inline_structures:
        from .structures import StructureError, load_structure

        kept = []
        for item in out.get("structures", []):
            if "file" in item:
                try:
                    structure = load_structure(item["file"], base_dir)
                except StructureError:
                    if skip_missing_structures:
                        continue
                    raise
                item = {k: v for k, v in item.items() if k != "file"}
                item["definition"] = structure.to_dict()
            kept.append(item)
        out["structures"] = kept
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


def clean_document(doc: dict) -> dict:
    """Copy of ``doc`` without empty optional values (``None`` / ``""`` /
    ``[]`` for optional keys), so saved files stay tidy."""
    out = copy.deepcopy(doc)
    out["format"] = FORMAT_TAG

    def strip(obj: dict, fields: tuple[Field, ...]) -> None:
        for f in fields:
            if f.required:
                continue
            v = obj.get(f.key)
            if v is None or v == "" or (isinstance(v, list) and not v and f.kind == "name_list"):
                obj.pop(f.key, None)
            if f.kind == "bool" and v == f.default:
                obj.pop(f.key, None)
            if f.kind == "depth_range" and isinstance(v, list) and v == [None, None]:
                obj.pop(f.key, None)

    strip(out, GENERAL_FIELDS)
    for section in ("terrain", "caves"):
        strip(out.setdefault(section, {}), SECTIONS[section])
    for spec in LISTS:
        for item in out.get(spec.key, []):
            strip(item, spec.fields)
    return out


def validate_document(doc: dict, base_dir: str | None = None) -> str | None:
    """Error message from the real parser, or ``None`` when the document is
    valid. ``base_dir`` is where relative structure files are looked for."""
    try:
        parse_rules(clean_document(doc), base_dir=base_dir)
    except RulesError as exc:
        return str(exc)
    return None


def make_bands_contiguous(depth_types: list[dict]) -> None:
    """Ease-of-use helper: fix every band's start so the bands are
    contiguous from 0 and make the last one open-ended (in place)."""
    start = 0
    banded = [item for item in depth_types if not item.get("structure_only")]
    for n, item in enumerate(banded):
        rng = item.get("depth")
        if not isinstance(rng, list) or len(rng) != 2:
            rng = [start, start]
        _lo, hi = rng
        if hi is not None and hi < start:
            hi = start
        item["depth"] = [start, None if n == len(banded) - 1 else hi]
        if item["depth"][1] is None and n != len(banded) - 1:
            item["depth"][1] = start
        start = (item["depth"][1] + 1) if item["depth"][1] is not None else start


def field_applies(f: Field, item: dict) -> bool:
    """Whether a list-item field is relevant for the item's current state."""
    if f.applies_to and item.get("placement") not in f.applies_to:
        return False
    return not (f.not_when is not None and item.get(f.not_when[0], False) == f.not_when[1])


def schema_coverage() -> dict[str, set[str]]:
    """Dataclass fields not described by the schema (for the test suite)."""
    missing: dict[str, set[str]] = {}
    for section, cls in SECTION_DATACLASSES.items():
        described = {f.dataclass_field for f in SECTIONS[section]}
        names = {f.name for f in dataclasses.fields(cls)} - described
        if names:
            missing[section] = names
    for spec in LISTS:
        described = {f.dataclass_field for f in spec.fields} | COVERED_INDIRECTLY.get(spec.dataclass, set())
        names = {f.name for f in dataclasses.fields(spec.dataclass)} - described
        if names:
            missing[spec.key] = names
    return missing
