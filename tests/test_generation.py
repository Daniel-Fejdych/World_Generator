"""Tests for noise, the generation pipeline, World storage and views."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from tests.test_rules import MINIMAL, variant
from world_generator import (
    AIR_ID,
    NO_LIQUID,
    World,
    WorldFileError,
    load_rules,
    parse_rules,
    views,
)
from world_generator.noise import ValueNoise, normalised_field


class NoiseTests(unittest.TestCase):
    def test_range_and_determinism(self):
        a = ValueNoise(random.Random(3), (20, 10, 15), 5, 3, 0.5, 2.0)
        b = ValueNoise(random.Random(3), (20, 10, 15), 5, 3, 0.5, 2.0)
        for x, y, z in ((0, 0, 0), (19, 9, 14), (7.5, 3.2, 11.9)):
            va, vb = a.sample3(x, y, z), b.sample3(x, y, z)
            self.assertEqual(va, vb)
            self.assertTrue(0.0 <= va <= 1.0)

    def test_2d_normalised_field(self):
        n = ValueNoise(random.Random(1), (30, 30), 6, 3, 0.5, 2.0)
        f = normalised_field(n, 30, 30)
        self.assertEqual(len(f), 900)
        self.assertAlmostEqual(min(f), 0.0)
        self.assertAlmostEqual(max(f), 1.0)

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            ValueNoise(random.Random(1), (4,), 1, 1, 0.5, 2.0)
        with self.assertRaises(ValueError):
            ValueNoise(random.Random(1), (4, 4), 0, 1, 0.5, 2.0)


def check_invariants(test, w):
    """Structural properties every generated world must satisfy."""
    X, Y, Z = w.dimensions
    depth, cave, liquid, ore, struct = (w.channels[c] for c in ("depth", "cave", "liquid", "ore", "structure"))
    rules = w.rules
    ids = {n: rules.depth_type_by_name(n).id for n in (dt.name for dt in rules.depth_types)}
    ore_allowed = {o.id: {ids[n] for n in o.depth_types} for o in rules.ores}
    liq_allowed = {lq.id: {ids[n] for n in lq.depth_types} for lq in rules.liquids}
    pocket_ids = {lq.id for lq in rules.liquids if lq.placement == "pockets"}
    sea = rules.sea
    for x in range(X):
        for z in range(Z):
            h = w.height_at(x, z)
            test.assertTrue(0 <= h < Y)
            for y in range(Y):
                i = w.index(x, y, z)
                d = h - y
                if struct[i]:
                    continue                       # structure cells may hold any material anywhere
                lq = rules.liquid_by_id(liquid[i]) if liquid[i] else None
                if liquid[i]:
                    test.assertIsNotNone(lq, (x, y, z))
                if d < 0:
                    test.assertEqual(depth[i], AIR_ID, (x, y, z))
                    test.assertEqual(cave[i], 0)
                    test.assertEqual(ore[i], 0)
                    if sea is not None and y <= sea.level:
                        test.assertEqual(liquid[i], sea.id, (x, y, z))
                    else:
                        test.assertEqual(liquid[i], NO_LIQUID, (x, y, z))
                else:
                    dt = rules.depth_type_by_id(depth[i])
                    test.assertIsNotNone(dt, (x, y, z))
                    test.assertTrue(dt.contains(d), (x, y, z, d, dt))
                    if liquid[i]:
                        test.assertEqual(cave[i], 1, "liquid only in voids")
                        test.assertNotEqual(lq.placement, "sea")
                        if lq.placement == "flood":
                            test.assertLessEqual(y, lq.level)
                        else:
                            test.assertIn(depth[i], liq_allowed[lq.id], (x, y, z, lq.name))
                        if lq.placement == "pools" and y > 0:
                            # rests on rock, the world bottom or liquid
                            below = w.index(x, y - 1, z)
                            test.assertTrue(not cave[below] or liquid[below], (x, y, z))
                        if lq.placement == "pockets":
                            test.assertTrue(lq.depth_ok(d))
                            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                               (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                                nx, ny, nz = x + dx, y + dy, z + dz
                                if not w.in_bounds(nx, ny, nz):
                                    continue
                                n = w.index(nx, ny, nz)
                                test.assertGreater(depth[n], 0, "pocket touches air")
                                if cave[n]:
                                    test.assertEqual(liquid[n], lq.id, "pocket touches a cave")
                    elif dt.cave_density == 0:
                        test.assertEqual(cave[i], 0)
                    if cave[i]:
                        test.assertEqual(ore[i], 0)
                        if liquid[i] not in pocket_ids and dt.cave_density == 0:
                            test.fail(f"void outside cave band without pocket at {(x, y, z)}")
                    if ore[i]:
                        o = rules.ore_by_id(ore[i])
                        test.assertIsNotNone(o)
                        test.assertIn(depth[i], ore_allowed[o.id])
                        test.assertTrue(o.depth_ok(d))


class GenerationTests(unittest.TestCase):
    def test_flat_minimal(self):
        w = World(parse_rules(MINIMAL), seed=1)
        s = w.generate()
        self.assertTrue(w.generated)
        self.assertEqual((s.surface_min, s.surface_max), (5, 5))
        self.assertEqual(s.air, 4 * 4 * 2)
        self.assertEqual(s.depth_types["top"], 16)
        self.assertEqual(s.depth_types["mid"], 32)
        self.assertEqual(s.depth_types["low"], 48)
        self.assertEqual(s.liquids["water"], 16)          # one layer of sea at y = 6
        self.assertEqual(s.below_surface, 96)
        self.assertEqual(s.solid, s.below_surface - s.caves)
        check_invariants(self, w)

    def test_cave_density_is_approximately_honoured(self):
        data = variant(**{"dimensions": {"x": 24, "y": 16, "z": 24},
                          "terrain.base_height": 12, "ores": [], "liquids": []})
        w = World(parse_rules(data), seed=5)
        s = w.generate()
        mid_cells = s.depth_types["mid"]
        self.assertAlmostEqual(s.caves / mid_cells, 0.5, delta=0.08)
        check_invariants(self, w)

    def test_seed_reproducible_and_regenerate(self):
        r = load_rules("overworld")
        a = World(r, 16, 48, 16, seed=9)
        b = World(r, 16, 48, 16, seed=9)
        a.generate()
        b.generate()
        self.assertEqual(a.channels, b.channels)
        self.assertEqual(a.heightmap, b.heightmap)
        snapshot = {k: list(v) for k, v in a.channels.items()}
        a.generate()   # regenerating gives the same world again
        self.assertEqual({k: list(v) for k, v in a.channels.items()}, snapshot)
        c = World(r, 16, 48, 16, seed=10)
        c.generate()
        self.assertNotEqual(list(c.heightmap), list(a.heightmap))

    def test_builtin_rules_generate_small_worlds(self):
        for name in ("overworld", "flatland", "mountains", "archipelago", "hollow", "volcanic"):
            r = load_rules(name)
            w = World(r, 12, r.dimensions[1], 10, seed=2)
            s = w.generate()
            self.assertEqual(sum(s.depth_types.values()), s.below_surface)
            check_invariants(self, w)

    def test_water_and_surface_heights(self):
        w = World(load_rules("archipelago"), 20, 40, 20, seed=4)
        s = w.generate()
        self.assertGreater(s.liquids["water"], 0)
        self.assertTrue(4 <= s.surface_min and s.surface_max <= 24)
        check_invariants(self, w)

    def test_heightmap_spans_full_amplitude(self):
        r = load_rules("mountains")
        w = World(r, 40, 72, 40, seed=1)
        s = w.generate()
        self.assertEqual(s.surface_min, 40 - 22)
        self.assertEqual(s.surface_max, 40 + 22)

    def test_all_liquid_placements_in_minimal_world(self):
        data = variant(dimensions={"x": 16, "y": 8, "z": 16})
        w = World(parse_rules(data), seed=3)
        s = w.generate()
        for name in ("water", "lava", "oil", "magma"):
            self.assertGreater(s.liquids[name], 0, name)
        self.assertEqual(s.liquid_cells, sum(s.liquids.values()))
        check_invariants(self, w)

    def test_pocket_is_encased_and_limited(self):
        data = variant(dimensions={"x": 12, "y": 12, "z": 12},
                       **{"terrain.base_height": 9, "depth_types.1.cave_density": 0.0,
                          "liquids": [{"name": "oil", "char": "o", "placement": "pockets",
                                       "depth_types": ["low"], "chance": 0.01, "size": 7}]})
        w = World(parse_rules(data), seed=5)
        s = w.generate()
        self.assertGreater(s.liquids["oil"], 0)
        self.assertEqual(s.caves, s.liquids["oil"])       # only pockets create voids here
        check_invariants(self, w)

    def test_flood_fills_all_low_voids(self):
        data = variant(dimensions={"x": 16, "y": 8, "z": 16},
                       liquids=[{"name": "magma", "char": "M", "placement": "flood", "level": 3}])
        w = World(parse_rules(data), seed=2)
        w.generate()
        for x in range(16):
            for z in range(16):
                for y in range(4):
                    c = w.cell(x, y, z)
                    if c["cave"]:
                        self.assertEqual(c["liquid"], 1, (x, y, z))
                for y in range(4, 8):
                    self.assertEqual(w.cell(x, y, z)["liquid"], 0)

    def test_vein_size_bounds_ore_count(self):
        data = variant(dimensions={"x": 10, "y": 8, "z": 10}, ores=[{"name": "x", "char": "x", "depth_types": ["low"],
                                    "chance": 0.02, "vein_size": 5}])
        w = World(parse_rules(data), seed=3)
        s = w.generate()
        self.assertGreater(s.ores["x"], 0)
        self.assertLessEqual(s.ores["x"], 5 * 10 * 10 * 3)

    def test_dimension_checks(self):
        r = parse_rules(MINIMAL)
        with self.assertRaises(ValueError):
            World(r, 0, 8, 4)
        with self.assertRaises(ValueError):
            World(r, 4, 1, 4)
        with self.assertRaises(ValueError):
            World(r, 4, 5, 4)     # base_height 5 does not fit in height 5
        w = World(r, 4, 6, 4, seed=0)
        w.generate()
        self.assertEqual(w.height_at(0, 0), 5)

    def test_cell_accessors(self):
        w = World(parse_rules(MINIMAL), seed=1)
        w.generate()
        self.assertEqual(set(w.cell(0, 0, 0)), {"depth", "cave", "liquid", "ore", "structure"})
        self.assertTrue(w.is_solid(0, 5, 0))
        self.assertFalse(w.is_solid(0, 6, 0))
        self.assertEqual(w.get("depth", 0, 5, 0), 1)
        self.assertEqual(w.get("depth", 0, 6, 0), AIR_ID)
        self.assertEqual(w.depth_below_surface(0, 2, 0), 3)
        with self.assertRaises(IndexError):
            w.get("depth", 4, 0, 0)
        with self.assertRaises(IndexError):
            w.get("depth", -1, 0, 0)


class WorldFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "w.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        w = World(load_rules("overworld"), 10, 48, 8, seed=11)
        w.generate()
        w.save(self.path)
        r = World.load(self.path)
        self.assertEqual(r.dimensions, w.dimensions)
        self.assertEqual(r.seed, 11)
        self.assertEqual(r.rules.name, "overworld")
        self.assertEqual(r.heightmap, w.heightmap)
        self.assertEqual(r.channels, w.channels)
        self.assertEqual(r.stats(), w.stats())

    def test_malformed(self):
        good = World(parse_rules(MINIMAL), seed=1)
        good.generate()
        base = good.to_dict()
        bad = [
            "nope",
            json.dumps([]),
            json.dumps({**base, "format": "x"}),
            json.dumps({**base, "dimensions": [4, 8]}),
            json.dumps({**base, "rules": {}}),
            json.dumps({**base, "heightmap": [0] * 3}),
            json.dumps({**base, "channels": {**base["channels"], "ore": [0.5] * good.cell_count}}),
            json.dumps({**base, "channels": {"depth": base["channels"]["depth"]}}),
            json.dumps({**base, "format": "world-generator-world/1"}),
            json.dumps({**base, "seed": "x"}),
        ]
        for text in bad:
            self.path.write_text(text)
            with self.assertRaises(WorldFileError, msg=text[:60]):
                World.load(self.path)
        with self.assertRaises(WorldFileError):
            World.load(self.path.with_name("missing.json"))


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.w = World(load_rules("overworld"), 12, 52, 9, seed=1)
        self.w.generate()

    def test_shapes(self):
        X, Y, Z = self.w.dimensions
        side = views.render_side(self.w, 3).splitlines()
        self.assertEqual(len(side), Y + 1)
        self.assertEqual(len(side[1].split("|")[1]), X)
        front = views.render_front(self.w, 3, "ore").splitlines()
        self.assertEqual(len(front), Y + 1)
        self.assertEqual(len(front[1].split("|")[1]), Z)
        top = views.render_top(self.w).splitlines()
        self.assertEqual(len(top), Z + 1)
        self.assertEqual(len(top[1].split("|")[1]), X)
        surface = views.render_surface(self.w).splitlines()
        self.assertEqual(len(surface), Z + 1)

    def test_side_view_matches_cells(self):
        pal = views.Palette(self.w.rules)
        z = 4
        lines = views.render_side(self.w, z).splitlines()[1:]
        for row, y in zip(lines, range(self.w.y - 1, -1, -1)):
            chars = row.split("|")[1]
            for x in range(self.w.x):
                c = self.w.cell(x, y, z)
                self.assertEqual(chars[x], pal.composite(c["depth"], c["cave"], c["liquid"], c["ore"]))

    def test_surface_view_shows_sea(self):
        w = World(load_rules("archipelago"), 16, 40, 16, seed=4)
        w.generate()
        text = views.render_surface(w)
        self.assertIn("~", text)
        # Every column at or below sea level must show the sea character.
        sea = w.rules.sea.level
        for z, line in enumerate(text.splitlines()[1:]):
            chars = line.split("|")[1]
            for x, ch in enumerate(chars):
                if w.height_at(x, z) < sea:
                    self.assertEqual(ch, "~", (x, z))

    def test_channel_views_and_errors(self):
        for ch in views.CHANNEL_VIEWS:
            self.assertTrue(views.render(self.w, "side", None, ch))
        with self.assertRaises(ValueError):
            views.render_side(self.w, 0, "bogus")
        with self.assertRaises(IndexError):
            views.render_side(self.w, 99)
        with self.assertRaises(IndexError):
            views.render_front(self.w, -1)
        with self.assertRaises(ValueError):
            views.render(self.w, "iso")

    def test_legend_lists_everything(self):
        text = views.legend(self.w.rules)
        for dt in self.w.rules.depth_types:
            self.assertIn(dt.name, text)
        for o in self.w.rules.ores:
            self.assertIn(o.name, text)
        for lq in self.w.rules.liquids:
            self.assertIn(lq.name, text)


if __name__ == "__main__":
    unittest.main()
