"""Tests for JSON save / load."""

import json
import tempfile
import unittest
from pathlib import Path

from world_generator import WorldFileError, WorldMap


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "w.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        w = WorldMap(3, 4, 5, seed=11, threshold=4)
        w.generate()
        w.save(self.path)
        r = WorldMap.load(self.path)
        self.assertEqual(r.world, w.world)
        self.assertEqual(r.dimensions, (3, 4, 5))
        self.assertEqual(r.threshold, 4)
        self.assertEqual(r.seed, 11)

    def test_loaded_seed_makes_randomise_reproducible(self):
        w = WorldMap(3, 3, 3, seed=5)
        w.generate()
        w.save(self.path)
        a = WorldMap.load(self.path); a.randomise(iterations=2)
        b = WorldMap.load(self.path); b.randomise(iterations=2)
        self.assertEqual(a.world, b.world)

    def test_seed_override_on_load(self):
        WorldMap(2, 2, 2, seed=1).save(self.path)
        self.assertEqual(WorldMap.load(self.path, seed=77).seed, 77)

    def test_legacy_file_without_seed_or_format(self):
        cells = [[[0, 1], [2, 3]]]
        self.path.write_text(json.dumps({"dimensions": [1, 2, 2],
                                         "threshold": 3, "world": cells}))
        r = WorldMap.load(self.path)
        self.assertEqual(r.world, cells)
        self.assertIsNone(r.seed)
        self.assertEqual(r.threshold, 3)

    def test_missing_threshold_uses_default(self):
        self.path.write_text(json.dumps({"dimensions": [1, 1, 1], "world": [[[0]]]}))
        self.assertEqual(WorldMap.load(self.path).threshold, WorldMap.DEFAULT_THRESHOLD)

    def test_malformed_files(self):
        bad = [
            "not json",
            json.dumps([1, 2, 3]),
            json.dumps({"dimensions": [1, 1], "world": [[[0]]]}),
            json.dumps({"dimensions": [0, 1, 1], "world": []}),
            json.dumps({"dimensions": [1, 1, 1]}),
            json.dumps({"dimensions": [2, 1, 1], "world": [[[0]]]}),        # wrong shape
            json.dumps({"dimensions": [1, 1, 1], "world": [[[1.5]]]}),      # float cell
            json.dumps({"dimensions": [1, 1, 1], "world": [[[True]]]}),     # bool cell
            json.dumps({"dimensions": [1, 1, 1], "world": [[[0]]], "seed": "x"}),
        ]
        for text in bad:
            self.path.write_text(text)
            with self.assertRaises(WorldFileError, msg=text):
                WorldMap.load(self.path)

    def test_missing_file(self):
        with self.assertRaises(WorldFileError):
            WorldMap.load(self.path / "nope.json")


if __name__ == "__main__":
    unittest.main()
