"""Tests for rule-set parsing, validation and loading."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from world_generator.rules import RulesError, builtin_rules, load_rules, parse_rules

MINIMAL = {
    "format": "world-generator-rules/2",
    "name": "t",
    "dimensions": {"x": 4, "y": 8, "z": 4},
    "terrain": {"generator": "flat", "base_height": 5},
    "depth_types": [
        {"name": "top", "char": "^", "depth": [0, 0]},
        {"name": "mid", "char": ":", "depth": [1, 2], "cave_density": 0.5},
        {"name": "low", "char": "#", "depth": [3, None]},
    ],
    "liquids": [
        {"name": "water", "char": "~", "placement": "sea", "level": 6},
        {"name": "lava", "char": "L", "placement": "pools", "depth_types": ["mid"], "chance": 0.5, "size": 8, "height": 2},
        {"name": "oil", "char": "o", "placement": "pockets", "depth_types": ["low"], "chance": 0.05, "size": 6},
        {"name": "magma", "char": "M", "placement": "flood", "level": 4},
    ],
    "ores": [
        {"name": "coal", "char": "c", "depth_types": ["mid", "low"], "chance": 0.1, "vein_size": 3},
        {"name": "gold", "char": "g", "depth_types": ["low"], "chance": 0.05, "depth": [4, None]},
    ],
}


def variant(**changes):
    data = copy.deepcopy(MINIMAL)
    for path, value in changes.items():
        keys = path.split(".")
        obj = data
        for k in keys[:-1]:
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        last = keys[-1]
        if value is ...:
            del obj[last]
        elif isinstance(obj, list):
            obj[int(last)] = value
        else:
            obj[last] = value
    return data


class ParseTests(unittest.TestCase):
    def test_minimal_parses(self):
        r = parse_rules(MINIMAL)
        self.assertEqual(r.dimensions, (4, 8, 4))
        self.assertEqual(r.terrain.generator, "flat")
        self.assertEqual(r.terrain.amplitude, 0)
        self.assertEqual([dt.id for dt in r.depth_types], [1, 2, 3])
        self.assertEqual(r.depth_types[1].cave_density, 0.5)
        self.assertEqual(r.ores[1].min_depth, 4)
        self.assertIsNone(r.ores[1].max_depth)
        self.assertEqual(r.ores[0].vein_size, 3)
        self.assertEqual(r.ores[1].vein_size, 1)
        self.assertEqual(r.caves.char, ".")
        self.assertIs(r.raw, MINIMAL)
        self.assertEqual([lq.placement for lq in r.liquids], ["sea", "pools", "pockets", "flood"])
        self.assertEqual(r.sea.name, "water")
        self.assertEqual(r.sea.level, 6)
        self.assertEqual(r.liquids[1].height, 2)
        self.assertEqual(r.liquids[2].size, 6)
        self.assertEqual(r.liquid_by_name("magma").level, 4)
        self.assertEqual(r.liquid_by_id(3).name, "oil")
        self.assertIsNone(r.liquid_by_id(99))

    def test_defaults_for_noise(self):
        r = parse_rules(variant(terrain={"generator": "noise", "base_height": 4, "amplitude": 2}))
        self.assertEqual((r.terrain.scale, r.terrain.octaves, r.terrain.persistence,
                          r.terrain.lacunarity), (16, 4, 0.5, 2.0))

    def test_depth_lookup(self):
        r = parse_rules(MINIMAL)
        self.assertEqual(r.depth_lookup(5), [1, 2, 2, 3, 3, 3])

    def test_explicit_ids(self):
        data = variant(**{"depth_types.0.id": 7, "ores.0.id": 42})
        r = parse_rules(data)
        self.assertEqual(r.depth_types[0].id, 7)
        self.assertEqual(r.ores[0].id, 42)

    def test_rejections(self):
        bad = {
            "wrong format": variant(format="x"),
            "old format": variant(format="world-generator-rules/1"),
            "old sea_level key": variant(**{"terrain.sea_level": 3}),
            "sea level above world": variant(**{"liquids.0.level": 8}),
            "sea without level": variant(**{"liquids.0.level": ...}),
            "two seas": variant(**{"liquids.3.placement": "sea", "liquids.3.level": 2}),
            "unknown placement": variant(**{"liquids.0.placement": "rain"}),
            "pools without depth types": variant(**{"liquids.1.depth_types": []}),
            "pockets unknown depth type": variant(**{"liquids.2.depth_types": ["nope"]}),
            "pockets chance > 1": variant(**{"liquids.2.chance": 1.5}),
            "pools without chance": variant(**{"liquids.1.chance": ...}),
            "depth limits on pools": variant(**{"liquids.1.depth": [1, 2]}),
            "duplicate liquid name": variant(**{"liquids.1.name": "water"}),
            "liquid char clashes with ore": variant(**{"liquids.0.char": "c"}),
            "liquid char clashes with depth type": variant(**{"liquids.0.char": "#"}),
            "size 0": variant(**{"liquids.1.size": 0}),
            "missing name": variant(name=...),
            "missing dims": variant(dimensions=...),
            "y too small": variant(**{"dimensions.y": 1}),
            "base above world": variant(**{"terrain.base_height": 8}),
            "unknown generator": variant(**{"terrain.generator": "perlin"}),
            "noise without amplitude": variant(terrain={"generator": "noise", "base_height": 4}),
            "gap in bands": variant(**{"depth_types.1.depth": [2, 2]}),
            "overlap in bands": variant(**{"depth_types.1.depth": [1, 3]}),
            "not open ended": variant(**{"depth_types.2.depth": [3, 5]}),
            "band after open": variant(**{"depth_types.1.depth": [1, None]}),
            "first band not zero": variant(**{"depth_types.0.depth": [1, 1]}),
            "duplicate type name": variant(**{"depth_types.1.name": "top"}),
            "duplicate type id": variant(**{"depth_types.1.id": 1}),
            "multi-char": variant(**{"depth_types.0.char": "^^"}),
            "blank char": variant(**{"depth_types.0.char": " "}),
            "reserved cave char": variant(**{"depth_types.0.char": "."}),
            "duplicate chars between depth types": variant(**{"depth_types.1.char": "^"}),
            "density > 1": variant(**{"depth_types.1.cave_density": 1.5}),
            "unknown ore depth type": variant(**{"ores.0.depth_types": ["nope"]}),
            "empty ore depth types": variant(**{"ores.0.depth_types": []}),
            "chance > 1": variant(**{"ores.0.chance": 2}),
            "total chance > 1": variant(**{"ores.0.chance": 0.7, "ores.1.chance": 0.5}),
            "vein 0": variant(**{"ores.0.vein_size": 0}),
            "bad ore depth": variant(**{"ores.1.depth": [5, 2]}),
            "duplicate ore name": variant(**{"ores.1.name": "coal"}),
            "bool as int": variant(**{"dimensions.x": True}),
            "not an object": [1, 2],
        }
        for label, data in bad.items():
            with self.assertRaises(RulesError, msg=label):
                parse_rules(data)


class LoadTests(unittest.TestCase):
    def test_builtins_all_valid(self):
        names = builtin_rules()
        self.assertGreaterEqual(len(names), 6)
        for name in names:
            r = load_rules(name)
            self.assertEqual(r.name, name)
            self.assertTrue(r.description)

    def test_unknown_name(self):
        with self.assertRaises(RulesError):
            load_rules("definitely-not-a-rule-set")

    def test_load_by_path_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            p.write_text(json.dumps(MINIMAL))
            self.assertEqual(load_rules(p).name, "t")
            self.assertEqual(load_rules(str(p)).name, "t")
            p.write_text("{not json")
            with self.assertRaises(RulesError):
                load_rules(p)
            with self.assertRaises(RulesError):
                load_rules(Path(d) / "missing.json")


if __name__ == "__main__":
    unittest.main()
