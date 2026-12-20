"""Tests for the 3-D viewer geometry (world_generator.viewer3d) and a smoke
test of the Tk GUI (skipped when no display is available)."""

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_rules import variant
from world_generator import World, WorldMap, load_rules, parse_rules
from world_generator.viewer3d import (
    FACE_BITS,
    FACE_NORMALS,
    Camera,
    Material,
    Scene,
    build_mesh,
    default_color,
    downsample,
    exterior_empty,
    load_scene,
    render,
    shade,
)


def small_world(seed=3):
    return World(parse_rules(variant(dimensions={"x": 8, "y": 8, "z": 8})), seed=seed)


class ColourTests(unittest.TestCase):
    def test_shade_and_defaults(self):
        self.assertEqual(shade("#808080", 0.5), "#404040")
        self.assertEqual(shade("#ffffff", 2.0), "#ffffff")
        self.assertEqual(default_color("liquid", "Deep Water", 0), "#3b7dd8")
        self.assertEqual(default_color("depth_type", "stratum", 2), "#8c8c8c")
        self.assertNotEqual(default_color("ore", "unobtainium", 0), default_color("ore", "unobtainium", 1))

    def test_rule_colours_are_used(self):
        rules = load_rules("overworld")
        scene = Scene.from_world(World(rules, 4, 48, 4, seed=1))
        mats, maps = scene.materials("composite")
        self.assertEqual(mats[maps["depth"][rules.depth_types[0].id] - 1].color, rules.depth_types[0].color)
        self.assertEqual(mats[maps["liquid"][rules.liquid_by_name("lava").id] - 1].color, "#ff5a1f")


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.world = small_world()
        self.world.generate()
        self.scene = Scene.from_world(self.world)

    def test_views_and_materials(self):
        self.assertEqual(self.scene.views, ("composite", "depth", "cave", "liquid", "ore", "structure"))
        depth_mats, _ = self.scene.materials("depth")
        self.assertEqual([m.name for m in depth_mats], ["top", "mid", "low"])
        cave_mats, _ = self.scene.materials("cave")
        self.assertEqual(len(cave_mats), 1)
        with self.assertRaises(ValueError):
            self.scene.materials("nope")

    def test_cell_materials_follow_channels(self):
        w = self.world
        for view in self.scene.views:
            cells, mats = self.scene.cell_materials(view)
            self.assertEqual(len(cells), w.cell_count)
            for i in range(0, w.cell_count, 7):
                d, cv, lq, o, st = (w.channels[c][i] for c in ("depth", "cave", "liquid", "ore", "structure"))
                m = cells[i]
                if view == "structure":
                    expect_drawn = bool(st)
                elif view == "composite":
                    expect_drawn = bool(lq) or (d > 0 and not cv)
                elif view == "depth":
                    expect_drawn = d > 0
                elif view == "cave":
                    expect_drawn = bool(cv)
                elif view == "liquid":
                    expect_drawn = bool(lq)
                else:
                    expect_drawn = bool(o)
                self.assertEqual(bool(m), expect_drawn, (view, i))
                if m:
                    self.assertTrue(1 <= m <= len(mats))

    def test_y_clip_hides_upper_cells(self):
        X, Y, Z = self.scene.dimensions
        cells, _ = self.scene.cell_materials("depth", y_clip=2)
        for x in range(X):
            for z in range(Z):
                for y in range(3, Y):
                    self.assertEqual(cells[(x * Y + y) * Z + z], 0)
        full, _ = self.scene.cell_materials("depth")
        self.assertEqual(full[(0 * Y + 2) * Z + 0], cells[(0 * Y + 2) * Z + 0])

    def test_legacy_scene(self):
        wm = WorldMap(4, 3, 5, seed=42)
        wm.generate()
        scene = Scene.from_worldmap(wm)
        self.assertEqual(scene.views, ("height",))
        cells, mats = scene.cell_materials("height")
        self.assertEqual(len(mats), 5)
        self.assertEqual(cells[scene.dimensions[1] * scene.dimensions[2] * 3 + 2 * 5 + 2], min(wm.world[3][2][2], 5))

    def test_load_scene_formats_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.json"
            self.world.save(p)
            self.assertEqual(load_scene(p).dimensions, (8, 8, 8))
            wm = WorldMap(3, 3, 3, seed=1)
            wm.generate()
            wm.save(p)
            self.assertEqual(load_scene(p).views, ("height",))
            p.write_text('{"format": "world-generator-world/1"}')
            with self.assertRaises(ValueError):
                load_scene(p)
            p.write_text('{"format": "world-generator-rules/2"}')
            with self.assertRaises(ValueError):
                load_scene(p)
            p.write_text("nope")
            with self.assertRaises(ValueError):
                load_scene(p)


class MeshTests(unittest.TestCase):
    def brute_force_faces(self, dims, cells, see):
        """Exposed (cell, direction) pairs computed the slow, obvious way."""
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
                            out.add((x, y, z, d))
        return out

    def strip_faces(self, mesh):
        out = set()
        for s in mesh.strips():
            for z in range(s.z0, s.z1 + 1):
                for d in range(4):
                    if s.faces & FACE_BITS[d]:
                        out.add((s.x, s.y, z, d))
            if s.faces & FACE_BITS[4]:
                out.add((s.x, s.y, s.z1, 4))
            if s.faces & FACE_BITS[5]:
                out.add((s.x, s.y, s.z0, 5))
        return out

    def test_strips_cover_the_exposed_faces(self):
        """Every exposed face is drawn; a strip's side face is drawn iff some
        cell of the run exposes it; end faces (+-z) are exact."""
        rng = random.Random(7)
        mats = [Material("a", "#ff0000"), Material("b", "#00ff00")]
        for _ in range(15):
            dims = (rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 9))
            n = dims[0] * dims[1] * dims[2]
            cells = bytearray(rng.choice([0, 0, 1, 2]) for _ in range(n))
            for cull in (True, False):
                mesh = build_mesh(dims, cells, mats, cull_enclosed=cull)
                see = exterior_empty(dims, cells) if cull else bytearray(0 if c else 1 for c in cells)
                expected = self.brute_force_faces(dims, cells, see)
                drawn = self.strip_faces(mesh)
                self.assertTrue(expected <= drawn, (dims, cull))
                for x, y, z, d in drawn - expected:
                    self.assertLess(d, 4, "end faces must be exact")
                self.assertEqual({f for f in drawn if f[3] >= 4}, {f for f in expected if f[3] >= 4})
                for s in mesh.strips():
                    base = (s.x * dims[1] + s.y) * dims[2]
                    run = range(s.z0, s.z1 + 1)
                    self.assertEqual({cells[base + z] for z in run}, {s.mat})
                    for d in range(4):
                        exposed_somewhere = any((s.x, s.y, z, d) in expected for z in run)
                        self.assertEqual(bool(s.faces & FACE_BITS[d]), exposed_somewhere)
                # drawn cells = cells with at least one exposed face
                self.assertEqual(mesh.cell_count, sum(s.z1 - s.z0 + 1 for s in mesh.strips()))
                self.assertGreaterEqual(mesh.cell_count, len({(x, y, z) for x, y, z, _ in expected}))

    def test_enclosed_cavity_is_culled(self):
        dims = (3, 3, 3)
        cells = bytearray([1] * 27)
        cells[(1 * 3 + 1) * 3 + 1] = 0                 # hollow centre
        culled = build_mesh(dims, cells, [Material("m", "#ffffff")], cull_enclosed=True)
        plain = build_mesh(dims, cells, [Material("m", "#ffffff")], cull_enclosed=False)
        self.assertEqual(len(self.strip_faces(culled)), 6 * 9)     # only the outer box
        # without culling the cavity walls are drawn too (plus overdraw along the strips)
        self.assertGreaterEqual(len(self.strip_faces(plain)), 6 * 9 + 6)
        self.assertLess(culled.face_count, len(self.strip_faces(culled)))   # strips merge faces

    def test_downsample(self):
        dims = (4, 3, 5)
        cells = bytearray(dims[0] * dims[1] * dims[2])
        cells[0] = 1                                   # block (0,0,0)
        cells[(3 * 3 + 2) * 5 + 4] = 2                 # last cell -> block (1,1,2)
        for i in range(3):
            cells[(0 * 3 + 0) * 5 + 2 + i] = 2         # z = 2,3,4 -> blocks (0,0,1) and (0,0,2)
        cells[(0 * 3 + 1) * 5 + 3] = 1                 # y = 1, z = 3 -> block (0,0,1): 2 wins (majority)
        d2, out = downsample(dims, cells, 2)
        self.assertEqual(d2, (2, 2, 3))
        self.assertEqual(out[0], 1)
        self.assertEqual(out[(0 * 2 + 0) * 3 + 1], 2)
        self.assertEqual(out[(0 * 2 + 0) * 3 + 2], 2)
        self.assertEqual(out[(1 * 2 + 1) * 3 + 2], 2)
        self.assertEqual(sum(1 for v in out if v), 4)
        self.assertEqual(downsample(dims, cells, 1), (dims, cells))
        with self.assertRaises(ValueError):
            downsample(dims, cells, 0)

    def test_lod_mesh_keeps_world_size(self):
        w = small_world()
        w.generate()
        scene = Scene.from_world(w)
        hi = scene.build_mesh("depth")
        lo = scene.build_mesh("depth", lod=2)
        self.assertEqual(lo.scale, 2)
        self.assertEqual(lo.dimensions, (4, 4, 4))
        self.assertLess(lo.strip_count, hi.strip_count)
        cam = Camera(yaw=35, pitch=30, zoom=10, target=[4, 4, 4])
        def bbox(polys):
            xs = [p for pts, _ in polys for p in pts[0::2]]
            ys = [p for pts, _ in polys for p in pts[1::2]]
            return min(xs), max(xs), min(ys), max(ys)
        for a, b in zip(bbox(render(hi, cam, 400, 400)), bbox(render(lo, cam, 400, 400))):
            self.assertAlmostEqual(a, b, delta=1e-6)     # same footprint on screen
        self.assertEqual(scene.low_quality_lod(), 2)

    def test_face_colours(self):
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#808080")], shaded=False)
        self.assertEqual(set(mesh.face_colors[1]), {"#808080"})
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#808080")], shaded=True)
        self.assertEqual(len(set(mesh.face_colors[1])), 6)     # every direction has its own shade


class CameraTests(unittest.TestCase):
    def test_basis_is_orthonormal(self):
        for yaw, pitch in ((0, 0), (35, 30), (200, -60), (90, 89), (-45, 10)):
            cam = Camera(yaw=yaw, pitch=pitch)
            r, u, f = cam.basis()
            for v in (r, u, f):
                self.assertAlmostEqual(math.sqrt(sum(c * c for c in v)), 1.0)
            self.assertAlmostEqual(sum(a * b for a, b in zip(r, u)), 0.0)
            self.assertAlmostEqual(sum(a * b for a, b in zip(r, f)), 0.0)
            self.assertAlmostEqual(sum(a * b for a, b in zip(u, f)), 0.0)
            if pitch > 0:
                self.assertLess(f[1], 0)          # looking down

    def test_clamp_and_orbit(self):
        cam = Camera()
        cam.orbit(400, 200)
        self.assertEqual(cam.yaw, 75.0)
        self.assertEqual(cam.pitch, 89.0)
        cam.zoom_by(1e9)
        self.assertEqual(cam.zoom, Camera.MAX_ZOOM)

    def test_fit_centres_world(self):
        cam = Camera(yaw=20, pitch=40)
        cam.fit((10, 20, 30), 800, 600)
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#ffffff")])
        # A cube at the world centre projects to the screen centre.
        cam.target = [5, 10, 15]
        polys = render(mesh, Camera(yaw=20, pitch=40, zoom=cam.zoom, target=[0.5, 0.5, 0.5]), 800, 600)
        xs = [p for pts, _ in polys for p in pts[0::2]]
        ys = [p for pts, _ in polys for p in pts[1::2]]
        self.assertAlmostEqual((min(xs) + max(xs)) / 2, 400, delta=cam.zoom)
        self.assertAlmostEqual((min(ys) + max(ys)) / 2, 300, delta=cam.zoom)

    def test_pan_keeps_point_under_cursor(self):
        cam = Camera(yaw=33, pitch=25, zoom=10, target=[4, 4, 4])
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#ffffff")])
        before = render(mesh, cam, 400, 400)[0][0]
        cam.pan_pixels(30, -20)
        after = render(mesh, cam, 400, 400)[0][0]
        self.assertAlmostEqual(after[0] - before[0], 30, places=6)
        self.assertAlmostEqual(after[1] - before[1], -20, places=6)

    def test_zoom_at_keeps_point_fixed(self):
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#ffffff")])
        cam = Camera(yaw=33, pitch=25, zoom=10, target=[4, 4, 4])
        before = render(mesh, cam, 400, 400)[0][0]
        # zoom about the cube's first corner (given relative to the screen centre)
        cam.zoom_at(1.5, before[0] - 200, before[1] - 200)
        after = render(mesh, cam, 400, 400)[0][0]
        self.assertAlmostEqual(after[0], before[0], places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(cam.zoom, 15.0)

    def test_fly_mode(self):
        cam = Camera(yaw=30, pitch=20, zoom=5, target=[10, 10, 10], perspective=True, distance=40)
        eye = cam.position()
        cam.look(45, -10)
        for a, b in zip(eye, cam.position()):
            self.assertAlmostEqual(a, b)                     # looking around keeps the eye fixed
        self.assertAlmostEqual(cam.yaw, 75.0)
        before = list(cam.target)
        cam.fly(0, 0, 10)
        _, _, f = cam.basis()
        for i in range(3):
            self.assertAlmostEqual(cam.target[i] - before[i], f[i] * 10)   # full 3-D forward
        cam.fly(0, 3, 0)
        self.assertAlmostEqual(cam.target[1] - before[1], f[1] * 10 + 3)
        dist = sum((cam.target[i] - cam.position()[i]) ** 2 for i in range(3)) ** 0.5
        self.assertAlmostEqual(dist, 40.0)
        cam.dolly(-4)
        self.assertAlmostEqual(sum((cam.target[i] - cam.position()[i]) ** 2 for i in range(3)) ** 0.5, 40.0)

    def test_move_is_horizontal_and_vertical(self):
        cam = Camera(yaw=0, pitch=45, target=[0, 0, 0])
        cam.move(0, 0, 1)
        self.assertAlmostEqual(cam.target[1], 0.0)
        self.assertAlmostEqual(cam.target[2], -1.0)     # forward at yaw 0 is -z
        cam.move(0, 2, 0)
        self.assertAlmostEqual(cam.target[1], 2.0)


class RenderTests(unittest.TestCase):
    def test_polygon_shape_and_backface_culling(self):
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#ffffff")], shaded=False)
        for persp in (False, True):
            cam = Camera(yaw=35, pitch=30, zoom=20, target=[0.5, 0.5, 0.5], perspective=persp, distance=50)
            polys = render(mesh, cam, 200, 200)
            self.assertEqual(len(polys), 3)                 # three faces of a cube
            self.assertTrue(all(len(pts) == 8 for pts, _ in polys))
            self.assertTrue(all(col == "#ffffff" for _, col in polys))
            cam.pitch = -30
            self.assertEqual(len(render(mesh, cam, 200, 200)), 3)
            cam.pitch = 0
            cam.yaw = 0
            self.assertEqual(len(render(mesh, cam, 200, 200)), 1)   # straight on: one face

    def test_offscreen_and_behind_camera_are_skipped(self):
        mesh = build_mesh((1, 1, 1), bytearray([1]), [Material("m", "#ffffff")])
        cam = Camera(zoom=20, target=[50.0, 0.5, 0.5])
        self.assertEqual(render(mesh, cam, 200, 200), [])
        cam = Camera(yaw=0, pitch=0, zoom=20, target=[0.5, 0.5, -10.0], perspective=True, distance=5)
        self.assertEqual(render(mesh, cam, 200, 200), [])   # cube is behind the camera

    # -- the central property: painter's order gives the same picture as a ray cast --
    def _reference_hit(self, cam, cells, dims, px, py, width, height):
        """Material of the nearest drawn cube along the ray through pixel (px, py),
        or 0. Returns None when the ray grazes a cube edge (ambiguous pixel)."""
        X, Y, Z = dims
        r, u, f = cam.basis()
        if cam.perspective:
            ox, oy, oz = cam.position()
            focal = cam.zoom * cam.distance
            sx, sy = (px - width / 2) / focal, -(py - height / 2) / focal
            d = [f[i] + sx * r[i] + sy * u[i] for i in range(3)]
        else:
            sx, sy = (px - width / 2) / cam.zoom, -(py - height / 2) / cam.zoom
            tx, ty, tz = cam.target
            ox, oy, oz = (tx + sx * r[0] + sy * u[0] - 1000 * f[0],
                          ty + sx * r[1] + sy * u[1] - 1000 * f[1],
                          tz + sx * r[2] + sy * u[2] - 1000 * f[2])
            d = list(f)
        origin = (ox, oy, oz)
        best = (math.inf, 0, None)
        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    m = cells[(x * Y + y) * Z + z]
                    if not m:
                        continue
                    t0, t1 = -math.inf, math.inf
                    for axis, lo in ((0, x), (1, y), (2, z)):
                        if abs(d[axis]) < 1e-12:
                            if not lo <= origin[axis] <= lo + 1:
                                t0, t1 = math.inf, -math.inf
                            continue
                        a = (lo - origin[axis]) / d[axis]
                        b = (lo + 1 - origin[axis]) / d[axis]
                        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
                    if t0 <= t1 and t0 > 0 and t0 < best[0]:
                        hit = [origin[i] + t0 * d[i] for i in range(3)]
                        best = (t0, m, hit)
        if best[2] is None:
            return 0
        # Ambiguous if the hit lies within 1e-3 of a cube edge on two axes.
        near_edge = sum(1 for c in best[2] if abs(c - round(c)) < 1e-3)
        return None if near_edge >= 2 else best[1]

    @staticmethod
    def _inside(points, px, py):
        """Point in convex quad (either winding)."""
        sign = 0
        for i in range(4):
            x0, y0 = points[2 * i], points[2 * i + 1]
            x1, y1 = points[(2 * i + 2) % 8], points[(2 * i + 3) % 8]
            cross = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
            if abs(cross) < 1e-9:
                return None          # on an edge: ambiguous
            s = 1 if cross > 0 else -1
            if sign == 0:
                sign = s
            elif s != sign:
                return False
        return True

    def test_painters_order_matches_ray_cast(self):
        rng = random.Random(11)
        dims = (5, 4, 6)
        n = dims[0] * dims[1] * dims[2]
        mats = [Material(f"m{i}", c) for i, c in enumerate(("#ff0000", "#00ff00", "#0000ff"))]
        color_to_mat = {m.color: i + 1 for i, m in enumerate(mats)}
        width = height = 36
        cameras = [(35, 30, False), (210, -35, False), (120, 5, False), (300, 80, False),
                   (35, 30, True), (250, -40, True), (10, -5, True)]
        checked = 0
        for trial in range(3):
            cells = bytearray(rng.choice([0, 0, 1, 2, 3]) for _ in range(n))
            mesh = build_mesh(dims, cells, mats, shaded=False, cull_enclosed=False)
            for yaw, pitch, persp in cameras:
                cam = Camera(yaw=yaw, pitch=pitch, zoom=4.0, target=[2.5, 2.0, 3.0],
                             perspective=persp, distance=14.0)
                polys = render(mesh, cam, width, height)
                for _ in range(60):
                    px, py = rng.uniform(2, width - 2), rng.uniform(2, height - 2)
                    expected = self._reference_hit(cam, cells, dims, px, py, width, height)
                    if expected is None:
                        continue
                    painted = 0
                    ambiguous = False
                    for pts, col in polys:
                        inside = self._inside(pts, px, py)
                        if inside is None:
                            ambiguous = True
                            break
                        if inside:
                            painted = color_to_mat[col]
                    if ambiguous:
                        continue
                    self.assertEqual(painted, expected, (trial, yaw, pitch, persp, px, py))
                    checked += 1
        self.assertGreater(checked, 500)


class GuiSmokeTest(unittest.TestCase):
    def test_app_loads_and_draws(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as exc:  # noqa: BLE001 - no display, no Tk: skip
            self.skipTest(f"no Tk display available: {exc}")
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
            import world_viewer_tk as world_viewer
            errors = []
            world_viewer.messagebox.showerror = lambda title, msg: errors.append(msg)   # no modal dialogs
            with tempfile.TemporaryDirectory() as d:
                world_viewer.SETTINGS_FILE = Path(d) / "settings.json"     # do not touch the real file
                path = Path(d) / "w.json"
                w = World(load_rules("flatland"), 10, 24, 10, seed=1)
                w.generate()
                w.save(path)
                root.withdraw()
                app = world_viewer.ViewerApp(root, quality="high")
                app.open_file(str(path))
                app._rebuild_now()
                self.assertIsNotNone(app.mesh)
                for view in app.scene.views:
                    app.view = view
                    app._rebuild_now()
                    n = app.draw()
                    self.assertEqual(n, app.pool.visible)
                    self.assertGreaterEqual(len(app.canvas.find_all()), n)
                app.view = "composite"
                app._rebuild_now()
                n_full = app.draw()
                self.assertGreater(n_full, 0)
                # pool shrinks/grows without leaking items
                pool_size = len(app.pool.ids)
                app.cam.zoom_by(8)                      # zoomed in: many polygons culled
                app.draw()
                self.assertEqual(len(app.pool.ids), pool_size)
                app.cam.zoom_by(1 / 8)
                self.assertEqual(app.draw(), n_full)
                # low quality uses blocks and fewer polygons
                app.quality_var.set("low")
                app.on_quality()
                app._rebuild_now()
                self.assertEqual(app.mesh.scale, 2)
                self.assertLess(app.draw(), n_full)
                self.assertEqual(json.loads(world_viewer.SETTINGS_FILE.read_text())["quality"], "low")
                app.quality_var.set("high")
                app.on_quality()
                app._rebuild_now()
                app.set_clip(12)
                app._rebuild_now()
                self.assertEqual(app.y_clip, 12)
                app.perspective.set(True)
                app.toggle_perspective()
                self.assertTrue(app.cam.perspective)
                self.assertGreater(app.draw(), 0)
                app.cam.orbit(90, -60)
                self.assertGreater(app.draw(), 0)
                # settings round trip and reset
                app.bool_vars["invert_rotate_x"].set(True)
                app.on_setting()
                self.assertTrue(world_viewer.load_settings()["invert_rotate_x"])
                app.reset_settings()
                self.assertFalse(world_viewer.load_settings()["invert_rotate_x"])
                app.open_file(str(Path(d) / "missing.json"))   # error path must not raise
                self.assertEqual(len(errors), 1)
        finally:
            root.destroy()
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
