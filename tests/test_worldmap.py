"""Tests for WorldMap generation and the randomise pass."""

import unittest
from itertools import product

from world_generator import WorldMap


def filled(x, y, z, value):
    w = WorldMap(x, y, z, seed=0)
    w.world = [[[value] * z for _ in range(y)] for _ in range(x)]
    return w


class GenerateTests(unittest.TestCase):
    def test_rejects_non_positive_dimensions(self):
        for dims in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 2, 2)):
            with self.assertRaises(ValueError):
                WorldMap(*dims)

    def test_regression_matches_original_program(self):
        # Snapshot taken from the single-file version before the refactor.
        w = WorldMap(4, 3, 5, seed=42)
        stats = w.generate()
        self.assertEqual(w.world, [
            [[0, 1, 0, 1, 0], [0, 0, 1, 0, 1], [1, 0, 1, 1, 0]],
            [[0, 2, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 2, 2, 1]],
            [[0, 2, 2, 2, 2], [0, 2, 2, 2, 2], [1, 2, 3, 3, 2]],
            [[1, 3, 3, 3, 3], [0, 3, 3, 3, 3], [1, 3, 4, 4, 3]],
        ])
        self.assertEqual((stats.threshold_hit, stats.max_height,
                          stats.mean_height, stats.population),
                         (False, 4, 1.5, 47))

    def test_regression_default_size(self):
        stats = WorldMap(11, 11, 11, seed=7).generate()
        self.assertEqual((stats.max_height, stats.population), (7, 1170))
        self.assertAlmostEqual(stats.mean_height, 2.9887302779864764)

    def test_seed_is_reproducible(self):
        a = WorldMap(5, 4, 3, seed=123)
        b = WorldMap(5, 4, 3, seed=123)
        a.generate()
        b.generate()
        self.assertEqual(a.world, b.world)

    def test_values_are_monotonic_along_x_and_bounded(self):
        w = WorldMap(9, 6, 6, seed=3)
        w.generate()
        for i, j, k in product(range(w.x), range(w.y), range(w.z)):
            self.assertLessEqual(w.world[i][j][k], i + 1)
            if i > 0:
                self.assertGreaterEqual(w.world[i][j][k], w.world[i - 1][j][k])

    def test_probability_never_exceeds_one(self):
        w = WorldMap(3, 3, 3)
        w.world[0][1][1] = 3   # previous-plane height 3 -> 0.6 ...
        w.world[0][0][1] = 1   # ... with a populated diagonal -> x3
        self.assertEqual(w._probability_for(1, 1, 1), 1.0)

    def test_probability_table(self):
        w = WorldMap(3, 3, 3)
        for h, p in {0: 0.25, 1: 0.33, 2: 0.50, 3: 0.60, 4: 0.01, 9: 0.01}.items():
            w.world[0][1][1] = h
            self.assertEqual(w._probability_for(1, 1, 1), p)

    def test_generate_overwrites_everything(self):
        w = filled(3, 3, 3, 99)
        w.generate()
        self.assertTrue(all(v <= 3 for p in w.world for r in p for v in r))

    def test_stats_counts_threshold(self):
        w = filled(2, 2, 2, 0)
        w.world[1][1][1] = 9
        self.assertTrue(w.stats())
        w.threshold = 10
        self.assertFalse(w.stats())

    def test_stats_with_negative_values(self):
        w = filled(2, 2, 2, -2)
        self.assertEqual(w.stats().max_height, -2)
        self.assertEqual(w.stats().population, 0)


class RandomiseTests(unittest.TestCase):
    def test_boundary_cells_survive_simultaneous_pass(self):
        # Bug in the original: the buffered pass reset every boundary cell to 0.
        w = filled(4, 4, 4, 3)
        w.randomise(max_offset=0, iterations=2, simultaneous=True)
        self.assertEqual(w.world, filled(4, 4, 4, 3).world)

    def test_boundary_cells_survive_in_place_pass(self):
        w = filled(4, 4, 4, 3)
        w.randomise(max_offset=0, iterations=2)
        self.assertEqual(w.world, filled(4, 4, 4, 3).world)

    def test_small_worlds_are_randomised(self):
        # Bug in the original: worlds with any dimension < 3 were never touched.
        for dims in ((2, 2, 2), (1, 5, 5), (1, 1, 1)):
            w = filled(*dims, value=3)
            w.randomise(max_offset=5, iterations=3, clamp=True)
            self.assertNotEqual(w.world, filled(*dims, value=3).world, dims)

    def test_clamp_keeps_values_non_negative(self):
        w = filled(5, 5, 5, 0)
        w.randomise(max_offset=4, iterations=5, clamp=True)
        self.assertTrue(all(v >= 0 for p in w.world for r in p for v in r))

    def test_no_clamp_allows_negative(self):
        w = filled(5, 5, 5, 0)
        w.randomise(max_offset=4, iterations=5, clamp=False)
        self.assertTrue(any(v < 0 for p in w.world for r in p for v in r))

    def test_clamp_after_unclamped_pass_does_not_crash(self):
        # Bug in the original: randint(0, negative) raised ValueError.
        w = filled(3, 3, 3, -4)
        w.randomise(max_offset=0, clamp=True)
        self.assertTrue(all(v >= 0 for p in w.world for r in p for v in r))

    def test_zero_iterations_is_noop(self):
        w = WorldMap(3, 3, 3, seed=1)
        w.generate()
        before = [[r[:] for r in p] for p in w.world]
        w.randomise(iterations=0)
        self.assertEqual(w.world, before)

    def test_invalid_arguments(self):
        w = WorldMap(3, 3, 3)
        with self.assertRaises(ValueError):
            w.randomise(max_offset=-1)
        with self.assertRaises(ValueError):
            w.randomise(iterations=-1)

    def test_offset_zero_stays_within_neighbour_range(self):
        w = WorldMap(6, 6, 6, seed=5)
        w.generate()
        lo = min(v for p in w.world for r in p for v in r)
        hi = max(v for p in w.world for r in p for v in r)
        w.randomise(max_offset=0, iterations=3, simultaneous=True)
        for v in (v for p in w.world for r in p for v in r):
            self.assertTrue(lo <= v <= hi)

    def test_randomise_is_reproducible_with_seed(self):
        a = WorldMap(4, 4, 4, seed=9); a.generate(); a.randomise(iterations=2)
        b = WorldMap(4, 4, 4, seed=9); b.generate(); b.randomise(iterations=2)
        self.assertEqual(a.world, b.world)


if __name__ == "__main__":
    unittest.main()
