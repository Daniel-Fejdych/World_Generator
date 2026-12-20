"""Tests for the numpy mesh generation (world_generator.glmesh), the worker
entry points, the shared viewer settings and a smoke test of the OpenGL
viewer (skipped without pyglet / a display)."""

import concurrent.futures
import json
import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import ClassVar

from tests.test_rules import MINIMAL, variant
from world_generator import RulesError, World, WorldMap, load_rules, parse_rules
from world_generator.viewer3d import (
    FACE_NORMALS,
    Material,
    Scene,
    downsample,
    exterior_empty,
)
from world_generator.viewer_settings import (
    DEFAULT_SETTINGS,
    load_settings,
    save_settings,
)

try:
    import numpy as np

    from world_generator import glmesh
except ImportError:  # pragma: no cover - numpy missing
    np = None
    glmesh = None


def brute_force_faces(dims, cells, see):
    X, Y, Z = dims
    out = set()
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                i = (x * Y + y) * Z + z
                if not cells[i]:
                    continue
                for d, (dx, dy, dz) in enumerate(FACE_NORMALS):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if not (0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z) or see[(nx * Y + ny) * Z + nz]:
                        out.add((x, y, z, d, cells[i]))
    return out


@unittest.skipIf(np is None, "numpy not installed")
class GLMeshTests(unittest.TestCase):
    mats: ClassVar[list] = [Material("a", "#ff0000"), Material("b", "#00ff00")]

    def unit_faces(self, mesh):
        """Expand merged rectangles back into (x, y, z, direction, material)."""
        table = glmesh.face_colors(self.mats, True)
        color_to = {tuple(table[m, d]): (m, d) for m in (1, 2) for d in range(6)}
        out = set()
        quads = mesh.positions.reshape(-1, 4, 3)
        cols = mesh.colors.reshape(-1, 4, 3)[:, 0]
        for quad, c in zip(quads, cols):
            mat, d = color_to[tuple(c)]
            lo, hi = quad.min(axis=0), quad.max(axis=0)
            axis = d // 2
            plane_cell = int(lo[axis]) - (1 if d % 2 == 0 else 0)
            ranges = [range(int(lo[a]), int(hi[a])) if a != axis else [plane_cell] for a in range(3)]
            for x in ranges[0]:
                for y in ranges[1]:
                    for z in ranges[2]:
                        out.add((x, y, z, d, mat))
        return out

    def test_faces_match_brute_force(self):
        rng = random.Random(5)
        for _ in range(20):
            dims = (rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 7))
            n = dims[0] * dims[1] * dims[2]
            cells = bytearray(rng.choice([0, 0, 1, 2]) for _ in range(n))
            grid = np.frombuffer(bytes(cells), np.uint8).reshape(dims)
            for cull in (True, False):
                see = exterior_empty(dims, cells) if cull else bytearray(0 if c else 1 for c in cells)
                mesh = glmesh.build_arrays(grid, self.mats, cull_enclosed=cull)
                self.assertEqual(self.unit_faces(mesh), brute_force_faces(dims, cells, see), (dims, cull))
                self.assertEqual(len(mesh.indices), 6 * mesh.face_count)
                self.assertEqual(len(mesh.positions), 4 * mesh.face_count)
                self.assertEqual(mesh.indices.dtype, np.uint32)
                self.assertEqual(mesh.positions.dtype, np.float32)
                self.assertEqual(mesh.colors.dtype, np.uint8)
                self.assertTrue(mesh.indices.max(initial=0) < max(len(mesh.positions), 1))

    def test_merging_reduces_faces(self):
        grid = np.ones((4, 3, 10), np.uint8)              # a solid slab
        mesh = glmesh.build_arrays(grid, self.mats)
        # +-x and +-y faces merge along z (4*3 each side), +-z faces merge along y
        self.assertEqual(mesh.face_count, 2 * 3 + 2 * 4 + 2 * 4)

    def test_grid_matches_pure_python(self):
        w = World(parse_rules(variant(dimensions={"x": 8, "y": 8, "z": 8})), seed=3)
        w.generate()
        scene = Scene.from_world(w)
        for view in scene.views:
            cells, _ = scene.cell_materials(view, y_clip=5)
            grid, _ = glmesh.material_grid(scene, view, y_clip=5)
            self.assertEqual(grid.shape, (8, 8, 8))
            self.assertEqual(grid.tobytes(), bytes(cells), view)
        cells, _ = scene.cell_materials("composite")
        grid, _ = glmesh.material_grid(scene, "composite")
        _, down = downsample(scene.dimensions, cells, 2)
        self.assertEqual(glmesh.downsample_grid(grid, 2).tobytes(), bytes(down))
        self.assertIs(glmesh.downsample_grid(grid, 1), grid)
        with self.assertRaises(ValueError):
            glmesh.downsample_grid(grid, 0)

    def test_legacy_grid(self):
        wm = WorldMap(4, 3, 5, seed=42)
        wm.generate()
        scene = Scene.from_worldmap(wm)
        grid, _ = glmesh.material_grid(scene, "height")
        cells, _ = scene.cell_materials("height")
        self.assertEqual(grid.tobytes(), bytes(cells))

    def test_concat_and_empty(self):
        empty = glmesh.GLMeshData.empty()
        self.assertEqual(glmesh.GLMeshData.concat([empty, empty]).face_count, 0)
        grid = np.ones((2, 2, 2), np.uint8)
        see = glmesh.see_through(grid, True)
        colors = glmesh.face_colors(self.mats, False)
        parts = [glmesh.build_direction(grid, see, colors, d) for d in range(6)]
        whole = glmesh.GLMeshData.concat(parts)
        self.assertEqual(whole.face_count, sum(p.face_count for p in parts))
        self.assertEqual(len(whole.indices), 6 * whole.face_count)
        self.assertEqual(int(whole.indices.max()), whole.vertex_count - 1)

    def test_workers_in_process_and_in_pool(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.json"
            w = World(load_rules("flatland"), 12, 24, 12, seed=1)
            w.generate()
            w.save(path)
            info = glmesh.worker_load(str(path))
            self.assertEqual(info.dimensions, (12, 24, 12))
            self.assertEqual(info.views, ("composite", "depth", "cave", "liquid", "ore", "structure"))
            self.assertEqual(info.rules_raw["name"], "flatland")
            parts = [glmesh.worker_faces(str(path), "composite", None, True, 1, True, dd) for dd in range(6)]
            direct = glmesh.build_gl_mesh(Scene.from_world(w), "composite")
            self.assertEqual(glmesh.GLMeshData.concat(parts).face_count, direct.face_count)
            # the same through a real process pool (what the viewer does)
            with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(glmesh.worker_faces, str(path), "ore", 10, False, 2, True, dd)
                        for dd in range(6)]
                total = glmesh.GLMeshData.concat([f.result(timeout=120) for f in futs])
            self.assertEqual(total.scale, 2)
            self.assertGreater(total.face_count, 0)
            # generation in a worker writes a loadable file (old call style)
            out = glmesh.worker_generate("flatland", 7, (8, 24, 8), d)
            self.assertTrue(Path(out).exists())
            self.assertEqual(glmesh.worker_load(out).dimensions, (8, 24, 8))
            with self.assertRaises(RulesError):
                glmesh.worker_generate("no-such-rules", 1, (None, None, None), d)

    def test_generate_requests(self):
        with tempfile.TemporaryDirectory() as d:
            # rules from a custom file, explicit size and seed
            custom = Path(d) / "my_rules.json"
            custom.write_text(json.dumps(MINIMAL))
            req = glmesh.GenerateRequest("rules", str(custom), 6, 8, 5, seed=3)
            out = glmesh.worker_generate(req, directory=d)
            self.assertEqual(Path(out).name, "world_t_6x8x5_seed3.json")
            info = glmesh.worker_load(out)
            self.assertEqual(info.dimensions, (6, 8, 5))
            self.assertEqual(info.rules_raw["name"], "t")
            # defaults from the rule set, random seed
            out = glmesh.worker_generate(glmesh.GenerateRequest("rules", "flatland"), directory=d)
            self.assertEqual(glmesh.worker_load(out).dimensions, (32, 24, 32))
            # legacy growth model with randomise passes
            out = glmesh.worker_generate(glmesh.GenerateRequest("legacy", x=5, y=4, z=6, seed=9,
                                                                randomise=2, offset=1), directory=d)
            self.assertEqual(Path(out).name, "legacy_5x4x6_seed9.json")
            info = glmesh.worker_load(out)
            self.assertEqual(info.views, ("height",))
            self.assertEqual(info.dimensions, (5, 4, 6))
            # validation
            for bad in (glmesh.GenerateRequest("rules", "flatland", x=0),
                        glmesh.GenerateRequest("rules", "flatland", y=1),
                        glmesh.GenerateRequest("legacy", randomise=-1),
                        glmesh.GenerateRequest("nope")):
                with self.assertRaises(ValueError):
                    bad.validate()
            with self.assertRaises(ValueError):      # height below base_height (World rejects)
                glmesh.worker_generate(glmesh.GenerateRequest("rules", "overworld", y=20), directory=d)
            with self.assertRaises(RulesError):      # unknown rule set / file
                glmesh.worker_generate(glmesh.GenerateRequest("rules", "no-such-rules"), directory=d)
            name, desc, dims, base = glmesh.rules_summary("overworld")
            self.assertEqual((name, dims, base), ("overworld", (64, 64, 48), 40))
            self.assertTrue(desc)


class LauncherTests(unittest.TestCase):
    def test_no_gl_flag_uses_tk_backend(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        try:
            import world_viewer
            calls = []
            original = world_viewer.fallback_to_tk
            world_viewer.fallback_to_tk = lambda argv, reason: calls.append((argv, reason)) or 0
            try:
                self.assertEqual(world_viewer.main(["--no-gl", "w.json", "--workers", "3"]), 0)
                self.assertEqual(world_viewer.main(["--backend", "tk"]), 0)
            finally:
                world_viewer.fallback_to_tk = original
            self.assertEqual(calls[0][0], ["w.json", "--workers", "3"])
            self.assertEqual(calls[1][0], [])
        finally:
            sys.path.pop(0)


class SettingsTests(unittest.TestCase):
    def test_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.json"
            self.assertEqual(load_settings(path), DEFAULT_SETTINGS)
            s = dict(DEFAULT_SETTINGS)
            s["invert_zoom"] = True
            s["quality"] = "low"
            save_settings(s, path)
            self.assertEqual(load_settings(path), s)
            path.write_text(json.dumps({"quality": "ultra", "rotate_speed": 3, "invert_zoom": "yes"}))
            loaded = load_settings(path)
            self.assertEqual(loaded["quality"], "high")
            self.assertEqual(loaded["rotate_speed"], "normal")
            self.assertFalse(loaded["invert_zoom"])
            path.write_text("garbage")
            self.assertEqual(load_settings(path), DEFAULT_SETTINGS)
            from world_generator.viewer_settings import remember_file
            s = dict(DEFAULT_SETTINGS)
            for name in ("a", "b", "a", "c"):
                remember_file(s, name)
            self.assertEqual(s["recent_files"], ["c", "a", "b"])
            for n in range(20):
                remember_file(s, str(n))
            self.assertEqual(len(s["recent_files"]), 8)
            path.write_text(json.dumps({"recent_files": ["x", 5, "y"]}))
            self.assertEqual(load_settings(path)["recent_files"], ["x", "y"])


class GLViewerSmokeTest(unittest.TestCase):
    def test_viewer_builds_and_draws(self):
        if np is None:
            self.skipTest("numpy not installed")
        try:
            from pyglet.gl import GL_RGBA, GL_UNSIGNED_BYTE, GLubyte, glReadPixels
        except ImportError as exc:
            self.skipTest(f"pyglet not installed: {exc}")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        try:
            import world_viewer

            from world_generator import viewer_settings
            with tempfile.TemporaryDirectory() as d:
                viewer_settings.SETTINGS_FILE = Path(d) / "settings.json"
                path = Path(d) / "w.json"
                w = World(load_rules("flatland"), 10, 24, 10, seed=1)
                w.generate()
                w.save(path)
                try:
                    app = world_viewer.Viewer(str(path), "composite", "high", 2)
                except Exception as exc:  # noqa: BLE001 - no display / no OpenGL
                    self.skipTest(f"cannot create an OpenGL window: {exc}")
                try:
                    deadline = time.time() + 120
                    while (app.info is None or app.mesh_futures or app.rebuild_at is not None
                           or app.mesh.count == 0) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertIsNotNone(app.info)
                    self.assertGreater(app.mesh.count, 0)
                    self.assertGreater(app.face_count, 0)
                    app.window.switch_to()
                    app.on_draw()
                    W, H = app.window.get_size()
                    buf = (GLubyte * 4)()
                    glReadPixels(W // 2, H // 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, buf)
                    self.assertNotEqual(list(buf[:3]), [0, 0, 0])          # something was drawn
                    # interactions
                    app.set_view("ore")
                    app.toggle_quality()
                    app.change_clip(-3)
                    app.toggle_perspective()
                    app.cam.orbit(50, -40)
                    app.zoom(1.5, at=(10, 10))
                    app.apply_held_keys(0.1)
                    deadline = time.time() + 120
                    while (app.mesh_futures or app.rebuild_at is not None) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertEqual(app.view, "ore")
                    self.assertEqual(app.y_clip, 20)
                    app.on_draw()
                    # overlays
                    app.open_main_menu()
                    self.assertIsNotNone(app.overlay)
                    app.overlay.move(1)
                    app.open_settings()
                    self.assertEqual(len(app.overlays), 2)
                    app.overlay.close()
                    app.show_help()
                    self.assertEqual(app.overlay.tag, "help")
                    app.show_help()                               # F1 again closes it
                    self.assertNotEqual(app.overlay.tag, "help")
                    app.close_all_overlays()
                    self.assertIsNone(app.overlay)
                    self.assertEqual(json.loads(viewer_settings.SETTINGS_FILE.read_text())["quality"], "low")
                    # held keys move the camera (key state handler must see events)
                    from pyglet.window import key as K
                    yaw = app.cam.yaw
                    app.keys.data[K.RIGHT] = True
                    app.apply_held_keys(0.1)
                    app.keys.data[K.RIGHT] = False
                    self.assertGreater(app.cam.yaw, yaw)
                    # cut slider
                    self.assertIsNotNone(app.cut_slider)
                    app.cut_slider.set_from_x(app.cut_slider.x)          # far left -> y = 0
                    self.assertEqual(app.y_clip, 0)
                    app.cut_slider.set_from_x(app.cut_slider.x + app.cut_slider.width)
                    self.assertIsNone(app.y_clip)
                    # generation form: typed fields and a request from it
                    world_viewer.GENERATED_DIR = Path(d) / "gen"
                    app._gen_defaults("flatland")
                    app.open_generate_menu()
                    self.assertEqual(app.overlay.tag, "generate")
                    app.overlay.selected = 2                              # width field
                    self.assertTrue(app.overlay.handles_text())
                    app.overlay.backspace()
                    app.overlay.backspace()
                    app.overlay.on_text("9x")                             # 'x' is filtered out
                    self.assertEqual(app.gen["x"], "9")
                    app.overlay.selected = len(app.overlay.items) - 2     # Generate
                    app.overlay.activate()
                    self.assertIsNone(app.overlay)
                    deadline = time.time() + 120
                    while (app.generate_future is not None or app.load_future is not None
                           or app.mesh_futures or app.rebuild_at is not None) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertEqual(app.info.dimensions, (9, 24, 32))
                    self.assertTrue(list((Path(d) / "gen").glob("world_flatland_9x24x32_seed*.json")))
                    # invalid input is reported, not raised
                    app.gen["x"] = "0"
                    app.generate_from_form()
                    self.assertEqual(app.overlay.title, "Generate")
                    app.close_all_overlays()
                    # edit mode: pick the centre, place, undo, save a copy
                    app.set_view("composite")
                    app.toggle_edit_mode()
                    deadline = time.time() + 120
                    while app.editor is None and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertTrue(app.edit_mode)
                    self.assertIsNotNone(app.editor)
                    app.fit()                                             # centre ray hits the world
                    W, H = app.window.get_size()
                    from pyglet.window import key as K2
                    app.brush, app.brush_label = ("ore", 1), "ore: coal"
                    self.assertTrue(app.edit_click(W / 2, H / 2, 1, K2.MOD_CTRL))   # replace the hit cell
                    self.assertIsNotNone(app.last_hit)
                    self.assertGreater(app.highlight.count, 0)
                    self.assertTrue(app.editor.dirty)
                    app.undo_edit()
                    self.assertFalse(app.editor.can_undo)
                    self.assertTrue(app.edit_click(W / 2, H / 2, 4, 0))       # right-click removes
                    copy_path = str(Path(d) / "edited.json")
                    app.save_world(copy_path)
                    self.assertTrue(Path(copy_path).exists())
                    self.assertEqual(app.info.path, copy_path)
                    deadline = time.time() + 120
                    while (app.mesh_futures or app.rebuild_at is not None) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    app.on_draw()
                    # hover outline + info, brush size, camera mode, stats, screenshot
                    app.hover_cell(W / 2, H / 2)
                    self.assertTrue(app.hover_info.startswith("("))
                    app.brush_size = 3
                    self.assertTrue(app.edit_click(W / 2, H / 2, 1, K2.MOD_CTRL))
                    app.undo_edit()
                    app.toggle_edit_mode()
                    self.assertFalse(app.edit_mode)
                    app.toggle_camera_mode()
                    self.assertEqual(app.cam.mode, "fly")
                    self.assertTrue(app.cam.perspective)
                    eye = app.cam.position()
                    app.turn(10, 0)
                    for a, b in zip(eye, app.cam.position()):
                        self.assertAlmostEqual(a, b)
                    app.keys.data[K.W] = True
                    app.apply_held_keys(0.1)
                    app.keys.data[K.W] = False
                    app.fit()
                    self.assertEqual(app.cam.mode, "orbit")
                    app.show_stats()
                    deadline = time.time() + 60
                    while app.stats_future is not None and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertEqual(app.overlay.title, "World statistics")
                    self.assertIn("depth types", app.overlay.text)
                    app.close_all_overlays()
                    old_cwd = Path.cwd()
                    os.chdir(d)
                    try:
                        app.screenshot()
                        self.assertTrue(list((Path(d) / "screenshots").glob("*.png")))
                    finally:
                        os.chdir(old_cwd)
                    self.assertIn(str(Path(copy_path).resolve()), app.settings["recent_files"])
                    # regenerate with a new seed, then delete the generated file via the menu action
                    app.regenerate()
                    deadline = time.time() + 120
                    while (app.generate_future is not None or app.load_future is not None or app.mesh_futures
                           or app.rebuild_at is not None) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    generated = Path(app.info.path)
                    self.assertTrue(generated.exists())
                    app.confirm_delete(generated)
                    app.overlay.selected = 0
                    app.overlay.activate()
                    self.assertFalse(generated.exists())
                    self.assertIsNone(app.info)
                    # after deleting the open world, quitting / loading must not fail (bool editor bug)
                    self.assertTrue(app.confirm_discard(lambda: None))
                    # structure session: create, paint, save, reopen standalone
                    app.gen_structure.update(name="tower", x="3", y="4", z="3", rules="flatland",
                                             path=str(Path(d) / "tower.json"))
                    app.create_structure_from_form()
                    deadline = time.time() + 120
                    while (app.editor is None or app.mesh_futures or app.rebuild_at is not None) \
                            and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertIsNotNone(app.structure)
                    self.assertTrue(app.editor.structure_mode)
                    self.assertEqual(app.info.dimensions, (3, 4, 3))
                    bricks = next(b for lbl, b, _c in app.editor.brushes() if lbl == "rock: bedrock")
                    for x in range(3):
                        app.editor.paint((x, 0, 1), bricks)
                    from world_generator.editing import Hit
                    app.last_hit = Hit(1, 0, 1, (0, 1, 0))
                    app.set_anchor()
                    self.assertEqual(app.structure["anchor"], (1, 0, 1))
                    app.save_structure()
                    self.assertTrue((Path(d) / "tower.json").exists())
                    self.assertFalse(app.editor.dirty)
                    from world_generator.structures import Structure
                    st = Structure.load(Path(d) / "tower.json")
                    self.assertEqual(st.cell_count, 3)
                    self.assertEqual(st.anchor, (1, 0, 1))
                    app.open_structure(str(Path(d) / "tower.json"), None)
                    deadline = time.time() + 120
                    while (app.editor is None or app.mesh_futures or app.rebuild_at is not None) \
                            and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertEqual(app.structure["path"], str(Path(d) / "tower.json"))
                    app.set_view("structure")
                    deadline = time.time() + 60
                    while (app.mesh_futures or app.rebuild_at is not None) and time.time() < deadline:
                        app.update(1 / 60)
                        time.sleep(0.02)
                    self.assertGreater(app.face_count, 0)
                    app.on_draw()
                    app.screenshot(with_interface=False)
                    app.editor.dirty = False
                finally:
                    app.workers.shutdown()
                    app.window.close()
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
