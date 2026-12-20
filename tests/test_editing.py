"""Tests for cell editing (world_generator.editing) and the worker edit-log replay."""

import tempfile
import unittest
from pathlib import Path

from world_generator import World, load_rules
from world_generator.editing import Hit, WorldEditor


def flat_world(seed=1):
    w = World(load_rules("flatland"), 6, 24, 6, seed=seed)
    w.generate()
    return w


class BrushTests(unittest.TestCase):
    def setUp(self):
        self.w = flat_world()
        self.ed = WorldEditor(self.w)
        self.top = (2, 16, 2)          # surface cell (flat world at y = 16)
        self.above = (2, 17, 2)
        self.below = (2, 10, 2)        # clay

    def test_brush_list(self):
        labels = [b[0] for b in self.ed.brushes()]
        self.assertEqual(labels[:2], ["air (remove)", "empty void (cave)"])
        self.assertIn("rock: bedrock", labels)
        self.assertIn("liquid: oil", labels)
        self.assertIn("ore: coal", labels)

    def test_place_rock_and_undo(self):
        self.assertEqual(self.ed.paint(self.above, ("depth", 1), self.top), 1)
        self.assertEqual(self.w.cell(*self.above)["depth"], 1)
        self.assertEqual(self.ed.log, [(self.w.index(*self.above), "depth", 1)])
        self.assertTrue(self.ed.dirty and self.ed.can_undo)
        self.assertEqual(self.ed.undo(), 1)
        self.assertEqual(self.w.cell(*self.above)["depth"], 0)
        self.assertEqual(len(self.ed.log), 2)                # undo appends the inverse
        self.assertEqual(self.ed.undo(), 0)

    def test_rock_clears_everything_else(self):
        i = self.w.index(*self.below)
        self.w.channels["ore"][i] = 1
        self.w.channels["cave"][i] = 1
        self.w.channels["liquid"][i] = 2
        self.ed.paint(self.below, ("depth", 4))
        self.assertEqual(self.w.cell(*self.below), {"depth": 4, "cave": 0, "liquid": 0, "ore": 0, "structure": 0})

    def test_void_air_liquid_and_ore(self):
        self.ed.paint(self.below, ("void", 0))
        self.assertEqual(self.w.cell(*self.below)["cave"], 1)
        self.assertEqual(self.w.cell(*self.below)["depth"], 3)     # stratum kept
        self.ed.paint(self.below, ("liquid", 1))
        self.assertEqual(self.w.cell(*self.below)["liquid"], 1)
        self.ed.paint(self.above, ("liquid", 2))                  # liquid in the air: allowed (sea-like)
        self.assertEqual(self.w.cell(*self.above), {"depth": 0, "cave": 0, "liquid": 2, "ore": 0, "structure": 0})
        self.ed.paint(self.below, ("ore", 2))                     # ore into a void: becomes rock again
        self.assertEqual(self.w.cell(*self.below), {"depth": 3, "cave": 0, "liquid": 0, "ore": 2, "structure": 0})
        self.ed.paint(self.above, ("ore", 1), self.top)           # ore in the air: rock of the reference
        self.assertEqual(self.w.cell(*self.above), {"depth": 1, "cave": 0, "liquid": 0, "ore": 1, "structure": 0})
        self.ed.paint(self.above, ("air", 0))
        self.assertEqual(self.w.cell(*self.above), {"depth": 0, "cave": 0, "liquid": 0, "ore": 0, "structure": 0})
        self.assertEqual(self.ed.paint(self.above, ("air", 0)), 0)  # no change, no group
        self.assertEqual(self.ed.paint((99, 0, 0), ("air", 0)), 0)  # outside: ignored
        with self.assertRaises(ValueError):
            self.ed.paint(self.below, ("bogus", 0))

    def test_paint_cube_is_one_undo_step(self):
        changed = self.ed.paint_cube((2, 18, 2), 3, ("depth", 4))
        self.assertEqual(changed, 27)                       # 3x3x3 air cells became rock
        self.assertTrue(self.ed.can_undo)
        self.assertEqual(self.ed.undo(), 27)
        self.assertFalse(self.ed.can_undo)
        self.assertEqual(self.w.cell(2, 18, 2)["depth"], 0)
        self.assertEqual(self.ed.paint_cube((0, 18, 0), 2, ("depth", 4)), 8)   # clipped at the edge: 2x2x2 inside
        self.assertEqual(self.ed.paint_cube((0, 18, 0), 1, ("depth", 4)), 0)   # already rock

    def test_pick_from_above_and_side(self):
        drawn = bytes(1 if d > 0 else 0 for d in self.w.channels["depth"])
        hit = self.ed.pick((2.5, 30.0, 2.5), (0, -1, 0), drawn)
        self.assertEqual(hit, Hit(2, 16, 2, (0, 1, 0)))
        self.assertEqual(hit.adjacent, (2, 17, 2))
        hit = self.ed.pick((-5.0, 10.5, 2.5), (1, 0, 0), drawn)      # from the -x side
        self.assertEqual(hit, Hit(0, 10, 2, (-1, 0, 0)))
        hit = self.ed.pick((2.2, 10.2, 2.7), (0.3, -0.2, 0.9), drawn)  # starting inside a drawn cell
        self.assertEqual(hit.cell, (2, 10, 2))
        self.assertEqual(hit.normal, (0, 0, 0))
        self.assertIsNone(self.ed.pick((2.5, 30.0, 2.5), (0, 1, 0), drawn))     # away from the world
        self.assertIsNone(self.ed.pick((2.5, 30.0, 2.5), (0, 0, 0), drawn))
        self.assertIsNone(self.ed.pick((50.0, 30.0, 2.5), (0, -1, 0), drawn))   # misses the box
        # diagonal ray from outside, picking only the surface (drawn = surface layer)
        only_top = bytes(1 if (i // 6) % 24 == 16 and self.w.channels["depth"][i] else 0
                         for i in range(self.w.cell_count))
        hit = self.ed.pick((-3.0, 25.0, -3.0), (1.0, -1.0, 1.0), only_top)
        self.assertEqual(hit.y, 16)
        self.assertEqual(hit.normal, (0, 1, 0))

    def test_save_recomputes_heightmap_and_resets_log(self):
        self.ed.paint(self.above, ("depth", 1), self.top)
        self.ed.paint((0, 16, 0), ("air", 0))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "edited.json"
            self.ed.save(path)
            self.assertFalse(self.ed.dirty)
            self.assertEqual(self.ed.log, [])
            self.assertFalse(self.ed.can_undo)
            w2 = World.load(path)
            self.assertEqual(w2.height_at(2, 2), 17)
            self.assertEqual(w2.height_at(0, 0), 15)
            self.assertEqual(w2.cell(2, 17, 2)["depth"], 1)


class WorkerReplayTests(unittest.TestCase):
    def test_worker_faces_applies_edit_log_incrementally(self):
        try:
            from world_generator import glmesh
        except ImportError:
            self.skipTest("numpy not installed")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.json"
            w = flat_world()
            w.save(path)
            base = glmesh.GLMeshData.concat([glmesh.worker_faces(str(path), "composite", None, True, 1, True, k)
                                             for k in range(6)])
            ed = WorldEditor(World.load(path))
            ed.paint((2, 17, 2), ("depth", 1), (2, 16, 2))
            log = tuple(ed.log)
            edited = glmesh.GLMeshData.concat([glmesh.worker_faces(str(path), "composite", None, True, 1, True, k,
                                                                   log) for k in range(6)])
            # one block on a flat plain: 4 sides + its top + the ground's merged top run splits in two
            self.assertEqual(edited.face_count, base.face_count + 6)
            ed.undo()
            log2 = tuple(ed.log)                                          # longer log, same world
            undone = glmesh.GLMeshData.concat([glmesh.worker_faces(str(path), "composite", None, True, 1, True, k,
                                                                   log2) for k in range(6)])
            self.assertEqual(undone.face_count, base.face_count)
            # a shorter log (restart) replays from the file
            again = glmesh.GLMeshData.concat([glmesh.worker_faces(str(path), "composite", None, True, 1, True, k,
                                                                   log) for k in range(6)])
            self.assertEqual(again.face_count, base.face_count + 6)
            dims, _rules_raw, seed, _hm, channels = glmesh.worker_channels(str(path))
            self.assertEqual(dims, (6, 24, 6))
            self.assertEqual(seed, 1)
            self.assertEqual(set(channels), {"depth", "cave", "liquid", "ore", "structure"})
            stats = glmesh.worker_stats(str(path), log)
            self.assertIn("depth types:", stats)
            self.assertIn("surface", stats)


if __name__ == "__main__":
    unittest.main()
