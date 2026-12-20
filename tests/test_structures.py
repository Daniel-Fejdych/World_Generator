"""Tests for structures: file format, rotation, stamping, rules integration,
generation placement, views and the search features."""

import json
import tempfile
import unittest
from pathlib import Path

from tests.test_rules import variant
from world_generator import World, load_rules, parse_rules, views
from world_generator.editing import WorldEditor
from world_generator.rules import RulesError
from world_generator.search import features_of, find_seed
from world_generator.structures import (
    MaterialIds,
    Structure,
    StructureError,
    builtin_structures,
    load_structure,
    resolve_structure_path,
    rules_document_for,
    stamp,
    structure_from_world,
)

TOWER = {
    "format": "world-generator-structure/1",
    "name": "tower",
    "description": "test",
    "size": [3, 3, 2],
    "anchor": [1, 0, 0],
    "palette": [{"kind": "depth", "name": "low", "char": "#"},
                {"kind": "liquid", "name": "water", "char": "~"},
                {"kind": "ore", "name": "coal", "host": "low", "char": "c"},
                {"kind": "air"}, {"kind": "void"}],
    "cells": [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [1, 1, 0, 2], [1, 2, 0, 1], [0, 1, 0, 3], [2, 1, 1, 4]],
}


class FormatTests(unittest.TestCase):
    def test_roundtrip_and_queries(self):
        st = Structure.from_dict(TOWER)
        self.assertEqual(st.size, (3, 3, 2))
        self.assertEqual(st.cell_count, 7)
        self.assertEqual(st.materials(), {("depth", "low"), ("liquid", "water"), ("ore", "coal")})
        again = Structure.from_dict(st.to_dict())
        self.assertEqual(again, st)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            st.save(p)
            self.assertEqual(Structure.load(p), st)
            self.assertEqual(load_structure(str(p)), st)
            self.assertEqual(resolve_structure_path("t.json", d), p)
            with self.assertRaises(StructureError):
                load_structure("missing.json", d)

    def test_validation(self):
        bad = [
            {**TOWER, "format": "x"}, {**TOWER, "name": ""}, {**TOWER, "size": [0, 1, 1]},
            {**TOWER, "anchor": [3, 0, 0]}, {**TOWER, "palette": []},
            {**TOWER, "palette": [{"kind": "rock", "name": "x"}]},
            {**TOWER, "palette": [{"kind": "depth"}]},
            {**TOWER, "palette": [{"kind": "ore", "name": "coal"}]},
            {**TOWER, "cells": [[5, 0, 0, 0]]}, {**TOWER, "cells": [[0, 0, 0, 9]]}, {**TOWER, "cells": [[0, 0]]},
            [1, 2],
        ]
        for data in bad:
            with self.assertRaises(StructureError):
                Structure.from_dict(data)

    def test_rotation(self):
        st = Structure.from_dict(TOWER)
        r1 = st.rotated(1)
        self.assertEqual(r1.size, (2, 3, 3))
        self.assertEqual(r1.cell_count, st.cell_count)
        self.assertEqual(r1.anchor, (1, 0, 1))                 # (1, 0, 0) -> (sz-1-0, 0, 1)
        self.assertEqual(st.rotated(4), st)
        self.assertEqual(st.rotated(2).rotated(2), st)
        self.assertEqual(st.rotated(1).rotated(3), st)
        # a cell's column set is preserved: the floor row stays a row
        floor = sorted(c for c, idx in r1.cells.items() if c[1] == 0 and idx == 0)
        self.assertEqual(floor, [(1, 0, 0), (1, 0, 1), (1, 0, 2)])

    def test_builtin_structures_exist_and_load(self):
        names = set(builtin_structures())
        self.assertTrue({"hut", "well", "buried_vault", "watchtower", "monolith"} <= names)
        for name in names:
            st = load_structure(name)
            self.assertGreater(st.cell_count, 0)

    def test_rules_document_for_palette(self):
        st = Structure.from_dict(TOWER)
        doc = rules_document_for(st)
        rules = parse_rules(doc)
        self.assertEqual({dt.name for dt in rules.depth_types}, {"ground", "low"})
        self.assertEqual([lq.placement for lq in rules.liquids], ["none"])
        self.assertTrue(rules.ores[0].structure_only)
        MaterialIds(rules, st)                                  # every material resolves


class StampTests(unittest.TestCase):
    def test_stamp_and_extract(self):
        rules = parse_rules(variant(dimensions={"x": 6, "y": 8, "z": 6}))
        w = World(rules, 6, 8, 6, seed=1)
        w.generate()
        st = Structure.from_dict(TOWER)
        ids = MaterialIds(rules, st)
        written = stamp(w.channels, w.dimensions, st, ids, (2, 1, 2), 7)
        self.assertEqual(written, 7)
        self.assertEqual(w.cell(1, 1, 2), {"depth": 3, "cave": 0, "liquid": 0, "ore": 0, "structure": 7})
        self.assertEqual(w.cell(2, 2, 2)["ore"], 1)              # coal in host 'low'
        self.assertEqual(w.cell(2, 2, 2)["depth"], 3)
        self.assertEqual(w.cell(2, 3, 2)["liquid"], 1)           # water
        self.assertEqual(w.cell(1, 2, 2), {"depth": 0, "cave": 0, "liquid": 0, "ore": 0, "structure": 7})  # air
        self.assertEqual(w.cell(3, 2, 3)["structure"], 7)        # void
        self.assertEqual(w.stats().structures, {})               # no structure rule in these rules
        # partially outside: only inside cells are written
        self.assertEqual(stamp(w.channels, w.dimensions, st, ids, (0, 5, 0), 7), 5)   # x = -1 column dropped
        # extract a structure from a structure-editing world
        ew = World(rules, 3, 3, 2, seed=0, validate_terrain=False)
        stamp(ew.channels, ew.dimensions, st, ids, st.anchor, 1)
        back = structure_from_world(ew, "tower", "test", st.anchor)
        self.assertEqual(back.cell_count, 7)
        self.assertEqual(back.materials(), st.materials())
        self.assertEqual(Structure.from_dict(back.to_dict()).cells.keys(), st.cells.keys())
        with self.assertRaises(StructureError):
            MaterialIds(load_rules("flatland"), st)              # flatland has no 'low' or 'coal' host

    def test_editor_structure_mode(self):
        rules = parse_rules(variant(dimensions={"x": 4, "y": 8, "z": 4}))
        ew = World(rules, 4, 4, 4, seed=0, validate_terrain=False)
        ed = WorldEditor(ew, structure_mode=True)
        labels = [b[0] for b in ed.brushes()]
        self.assertTrue(labels[0].startswith("air (carve"))
        self.assertTrue(labels[1].startswith("erase"))
        ed.paint((1, 0, 1), ("depth", 3))
        ed.paint((1, 1, 1), ("air", 0))
        self.assertEqual(ew.cell(1, 0, 1)["structure"], 1)
        self.assertEqual(ew.cell(1, 1, 1), {"depth": 0, "cave": 0, "liquid": 0, "ore": 0, "structure": 1})
        ed.paint((1, 1, 1), ("erase", 0))
        self.assertEqual(ew.cell(1, 1, 1)["structure"], 0)
        st = structure_from_world(ew, "s")
        self.assertEqual(st.cell_count, 1)
        self.assertEqual(st.anchor, (2, 0, 2))


class RulesTests(unittest.TestCase):
    def test_structure_only_materials_and_placement_none(self):
        doc = variant(dimensions={"x": 8, "y": 8, "z": 8})
        doc["depth_types"].append({"name": "bricks", "char": "B", "structure_only": True})
        doc["liquids"].append({"name": "slime", "char": "s", "placement": "none"})
        doc["ores"].append({"name": "gem", "char": "j", "structure_only": True})
        rules = parse_rules(doc)
        self.assertTrue(rules.depth_type_by_name("bricks").structure_only)
        self.assertFalse(rules.depth_type_by_name("bricks").contains(0))
        self.assertEqual(rules.depth_lookup(3), [1, 2, 2, 3])   # bricks has no band
        w = World(rules, 8, 8, 8, seed=1)
        s = w.generate()
        self.assertEqual(s.depth_types["bricks"], 0)
        self.assertEqual(s.liquids["slime"], 0)
        self.assertEqual(s.ores["gem"], 0)
        labels = [f.label for f in features_of(rules)]
        self.assertNotIn("depth_type:bricks", labels)
        self.assertNotIn("liquid:slime", labels)
        self.assertNotIn("ore:gem", labels)
        text = views.legend(rules)
        self.assertIn("bricks (structures only)", text)
        self.assertIn("slime (structures only)", text)

    def test_structure_rules_parse_and_validate(self):
        doc = variant(dimensions={"x": 8, "y": 8, "z": 8})
        doc["structures"] = [{"name": "t", "definition": TOWER, "placement": "surface", "count": 1, "char": "T"}]
        rules = parse_rules(doc)
        self.assertEqual(rules.structures[0].structure.name, "tower")
        self.assertTrue(rules.structures[0].rotate)
        self.assertEqual(rules.structures[0].max_slope, 2)
        self.assertIn("structure:t", [f.label for f in features_of(rules)])
        bad = [
            {"name": "t", "placement": "surface"},                                   # no file / definition
            {"name": "t", "definition": TOWER, "placement": "orbit"},
            {"name": "t", "definition": TOWER, "placement": "underground"},          # needs depth types
            {"name": "t", "definition": TOWER, "depth_types": ["nope"], "placement": "underground"},
            {"name": "t", "definition": TOWER, "placement": "surface", "count": -1},
            {"name": "t", "file": "no-such-structure"},
            {"name": "t", "definition": TOWER, "char": "c"},                          # clashes with coal
        ]
        for item in bad:
            doc["structures"] = [item]
            with self.assertRaises(RulesError, msg=str(item)):
                parse_rules(doc)
        # materials missing from the rule set are reported
        doc["structures"] = [{"name": "t", "definition": {**TOWER, "palette": [{"kind": "depth", "name": "marble", "char": "m"}],
                                                          "cells": [[0, 0, 0, 0]]}}]
        with self.assertRaisesRegex(RulesError, "marble"):
            parse_rules(doc)

    def test_file_references_are_inlined_and_resolved_relative_to_rules(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "parts").mkdir()
            Structure.from_dict(TOWER).save(Path(d) / "parts" / "tower.json")
            doc = variant(dimensions={"x": 8, "y": 8, "z": 8})
            doc["structures"] = [{"name": "t", "file": "parts/tower.json", "placement": "surface", "count": 1}]
            rules_path = Path(d) / "rules.json"
            rules_path.write_text(json.dumps(doc))
            rules = load_rules(str(rules_path))
            self.assertEqual(rules.source_path, d)
            self.assertIn("definition", rules.raw["structures"][0])   # self-contained for saved worlds
            self.assertEqual(parse_rules(rules.raw).structures[0].structure.name, "tower")
            # built-in names resolve everywhere
            doc["depth_types"].append({"name": "obsidian_block", "char": "O", "structure_only": True})
            doc["structures"] = [{"name": "m", "file": "monolith", "placement": "surface", "count": 1}]
            self.assertEqual(parse_rules(doc).structures[0].structure.size, (1, 5, 1))


class PlacementTests(unittest.TestCase):
    def test_surface_placement_levels_ground_and_counts(self):
        rules = load_rules("flatland")
        w = World(rules, 24, 24, 24, seed=3)
        s = w.generate()
        self.assertEqual(s.structures["monolith"], 15)           # 3 monoliths of 5 cells
        X, _Y, Z = w.dimensions
        anchors = [(x, z) for x in range(X) for z in range(Z) if w.cell(x, 17, z)["structure"] == 1]
        self.assertEqual(len(anchors), 3)
        for (x1, z1) in anchors:
            for (x2, z2) in anchors:
                if (x1, z1) != (x2, z2):
                    self.assertGreaterEqual(max(abs(x1 - x2), abs(z1 - z2)), 6)   # min_spacing
            for y in range(17, 22):
                self.assertEqual(w.cell(x1, y, z1)["depth"], rules.depth_type_by_name("obsidian_block").id)

    def test_overworld_structures_and_levelled_ground(self):
        rules = load_rules("overworld")
        w = World(rules, 48, 64, 32, seed=4)
        s = w.generate()
        for name in ("hut", "well", "buried_vault"):
            self.assertGreater(s.structures[name], 0, name)
        hut = rules.structure_by_id(next(st.id for st in rules.structures if st.name == "hut"))
        # every hut floor cell rests on solid ground (levelled) and huts are rotated copies of the file
        X, Y, Z = w.dimensions
        floor_cells = [(x, y, z) for x in range(X) for y in range(Y) for z in range(Z)
                       if w.cell(x, y, z)["structure"] == hut.id and w.cell(x, y, z)["depth"] ==
                       rules.depth_type_by_name("stone_bricks").id and w.cell(x, y, z)["ore"] == 0]
        self.assertTrue(floor_cells)
        for x, y, z in floor_cells:
            if y > 0:
                below = w.cell(x, y - 1, z)
                self.assertTrue(below["depth"] > 0 and not below["cave"], (x, y, z))
        self.assertIn("structures (cells):", s.format())

    def test_underground_and_cave_floor_placement(self):
        doc = variant(dimensions={"x": 12, "y": 12, "z": 12}, **{"terrain.base_height": 10})
        doc["structures"] = [
            {"name": "u", "definition": TOWER, "placement": "underground", "depth_types": ["low"], "count": 2,
             "rotate": False, "char": "U"},
            {"name": "f", "definition": {**TOWER, "name": "f"}, "placement": "cave_floor", "depth_types": ["mid"],
             "count": 2, "char": "F"},
        ]
        rules = parse_rules(doc)
        w = World(rules, 12, 12, 12, seed=5)
        s = w.generate()
        self.assertGreater(s.structures["u"], 0)
        self.assertGreater(s.structures["f"], 0)
        self.assertIn("'U'", views.legend(rules))
        text = "\n".join(views.render_side(w, z, "structure") for z in range(12))
        self.assertTrue("U" in text and "F" in text)

    def test_find_seed_counts_structures(self):
        res = find_seed(load_rules("flatland"), range(2))
        self.assertTrue(res.best.complete)
        self.assertIn("structure:monolith", [f.label for f in res.best.counts])


if __name__ == "__main__":
    unittest.main()
