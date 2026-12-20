"""Tests for the seed search, the cube benchmark and their scripts."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_rules import MINIMAL, variant
from world_generator import World, load_rules, parse_rules
from world_generator.benchmark import largest_cube, min_cube, time_cube
from world_generator.search import (
    Feature,
    count_features,
    features_of,
    find_seed,
    impossible_features,
    surface_range,
)

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def run_script(name, *argv):
    sys.path.insert(0, str(SCRIPTS))
    try:
        module = __import__(name)
    finally:
        sys.path.pop(0)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = module.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class FeatureTests(unittest.TestCase):
    def test_features_of_minimal(self):
        labels = [f.label for f in features_of(parse_rules(MINIMAL))]
        self.assertEqual(labels, [
            "depth_type:top", "depth_type:mid", "depth_type:low", "caves:mid",
            "liquid:water", "liquid:lava", "liquid:oil", "liquid:magma", "land",
            "ore:coal", "ore:gold"])

    def test_surface_range(self):
        r = parse_rules(MINIMAL)
        self.assertEqual(surface_range(r, (4, 8, 4)), (5, 5))
        r = load_rules("overworld")
        self.assertEqual(surface_range(r, (10, 64, 10)), (30, 50))
        self.assertEqual(surface_range(r, (10, 45, 10)), (30, 44))   # clamped to the world

    def test_impossible_detection(self):
        r = load_rules("archipelago")                       # sea level 18, surface 4..24
        self.assertEqual(impossible_features(r, (8, 40, 8)), {})
        imp = impossible_features(r, (8, 19, 8))            # surface at most 18 -> no land
        self.assertIn(Feature("land", "land"), imp)
        r = load_rules("mountains")                         # deep_rock from depth 43
        imp = impossible_features(r, (8, 43, 8))            # surface at most 42
        self.assertIn(Feature("depth_type", "deep_rock"), imp)
        self.assertIn(Feature("caves", "deep_rock"), imp)
        self.assertNotIn(Feature("ore", "mithril"), imp)    # also in lower_caverns
        self.assertNotIn(Feature("liquid", "lava"), imp)    # pools also in lower_caverns
        data = variant(**{"ores.1.depth": [6, None]})       # gold deeper than the flat surface (5)
        self.assertIn(Feature("ore", "gold"), impossible_features(parse_rules(data), (4, 8, 4)))

    def test_impossible_sea_and_pools_without_caves(self):
        no_pockets = [lq for lq in MINIMAL["liquids"] if lq["placement"] != "pockets"]
        data = variant(**{"liquids": no_pockets, "liquids.0.level": 2,   # sea below the flat surface (5)
                          "depth_types.1.cave_density": 0.0})            # no caves anywhere
        imp = impossible_features(parse_rules(data), (4, 8, 4))
        self.assertIn(Feature("liquid", "water"), imp)
        self.assertIn(Feature("liquid", "lava"), imp)       # pools in a band without caves
        self.assertIn(Feature("liquid", "magma"), imp)      # no voids at all to flood
        # with pockets present, flooding is possible again
        data2 = variant(**{"depth_types.1.cave_density": 0.0})
        self.assertNotIn(Feature("liquid", "magma"), impossible_features(parse_rules(data2), (4, 8, 4)))

    def test_count_features_matches_stats(self):
        w = World(parse_rules(variant(dimensions={"x": 16, "y": 8, "z": 16})), seed=3)
        s = w.generate()
        counts = count_features(w, s)
        self.assertEqual(counts[Feature("ore", "coal")], s.ores["coal"])
        self.assertEqual(counts[Feature("liquid", "water")], s.liquids["water"])
        self.assertEqual(counts[Feature("land", "land")], 0)   # flat surface 5 < sea 6
        self.assertLessEqual(counts[Feature("caves", "mid")], s.caves)


class FindSeedTests(unittest.TestCase):
    def test_finds_complete_world(self):
        r = load_rules("flatland")
        res = find_seed(r, range(5))
        self.assertEqual(res.impossible, {})
        self.assertIsNotNone(res.best)
        self.assertTrue(res.best.complete)
        self.assertEqual(len(res.evaluations), 1)         # stopped at the first
        self.assertGreaterEqual(res.best.score[0], 8)

    def test_best_mode_evaluates_all(self):
        res = find_seed(load_rules("flatland"), range(3), stop_at_first=False)
        self.assertEqual(len(res.evaluations), 3)
        self.assertIsNotNone(res.best)

    def test_impossible_short_circuits(self):
        res = find_seed(load_rules("mountains"), range(5), (8, 43, 8))
        self.assertTrue(res.impossible)
        self.assertEqual(res.evaluations, [])
        self.assertIsNone(res.best)

    def test_not_found_reports_never_seen(self):
        res = find_seed(load_rules("overworld"), range(2), (4, 64, 4), min_cells=10_000)
        self.assertIsNone(res.best)
        self.assertTrue(res.never_seen())
        self.assertIsNotNone(res.best_partial)


class BenchmarkTests(unittest.TestCase):
    def test_min_cube(self):
        self.assertEqual(min_cube(load_rules("flatland")), 17)
        self.assertEqual(min_cube(parse_rules(MINIMAL)), 6)

    def test_time_cube(self):
        m = time_cube(load_rules("flatland"), 17)
        self.assertEqual(m.cells, 17 ** 3)
        self.assertGreater(m.seconds, 0)
        self.assertGreater(m.cells_per_second, 0)

    def test_largest_cube_small_budget(self):
        r = load_rules("flatland")
        res = largest_cube(r, 0.3, max_n=60, max_measurements=6)
        self.assertIsNotNone(res.best)
        self.assertLessEqual(res.best.seconds, 0.3)
        self.assertTrue(res.bracketed or res.best.n == 60)
        if res.too_slow is not None:
            self.assertGreater(res.too_slow.n, res.best.n)
        self.assertLessEqual(len(res.measurements), 6)

    def test_largest_cube_nothing_fits(self):
        res = largest_cube(load_rules("hollow"), 0.001)
        self.assertIsNone(res.best)
        self.assertEqual(res.too_slow.n, min_cube(load_rules("hollow")))

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            largest_cube(load_rules("flatland"), 0)


class ScriptTests(unittest.TestCase):
    def test_find_seed_script_success(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "w.json")
            code, out, err = run_script("find_seed", "--rules", "flatland", "--seeds", "3",
                                        "--save", path, "--show", "--quiet")
            self.assertEqual(code, 0, err)
            self.assertIn("generates every feature of 'flatland'", out)
            self.assertIn("--- side view", out)
            self.assertTrue(Path(path).exists())

    def test_find_seed_script_impossible_and_not_found(self):
        code, out, _ = run_script("find_seed", "--rules", "mountains", "-y", "43", "-x", "4", "-z", "4")
        self.assertEqual(code, 1)
        self.assertIn("can show every feature", out)
        code, out, _ = run_script("find_seed", "--rules", "overworld", "-x", "4", "-z", "4",
                                  "--seeds", "2", "--min-cells", "100000")
        self.assertEqual(code, 1)
        self.assertIn("No complete world found", out)

    def test_find_seed_script_errors(self):
        self.assertEqual(run_script("find_seed", "--rules", "nope")[0], 2)
        self.assertEqual(run_script("find_seed", "--seeds", "0")[0], 2)

    def test_max_cube_script(self):
        code, out, err = run_script("max_cube", "--rules", "flatland", "--cube", "17")
        self.assertEqual(code, 0, err)
        self.assertIn("17^3", out)
        code, out, err = run_script("max_cube", "--rules", "flatland", "--seconds", "0.2",
                                    "--max-n", "40", "--measurements", "4", "--quiet")
        self.assertEqual(code, 0, err)
        self.assertIn("largest cube within 0.2 s", out)
        code, out, _ = run_script("max_cube", "--rules", "hollow", "--cube", "10")
        self.assertEqual(code, 0)
        self.assertIn("too small", out)
        self.assertEqual(run_script("max_cube", "--seconds", "0")[0], 2)
        self.assertEqual(run_script("max_cube", "--rules", "nope")[0], 2)


if __name__ == "__main__":
    unittest.main()
