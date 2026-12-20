"""Tests for the ASCII rendering helpers."""

import unittest

from world_generator import HEIGHT_CHARS, WorldMap, height_char, rendering


class HeightCharTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(len(HEIGHT_CHARS), 6)
        for h, ch in enumerate(HEIGHT_CHARS):
            self.assertEqual(height_char(h), ch)
        self.assertEqual(height_char(5), "@")
        self.assertEqual(height_char(100), "@")
        self.assertEqual(height_char(-1), "~")

    def test_legend_mentions_every_char(self):
        text = rendering.legend()
        for ch in HEIGHT_CHARS + "~":
            self.assertIn(ch, text)


class SliceTests(unittest.TestCase):
    def setUp(self):
        self.w = WorldMap(2, 3, 4)
        # make every cell unique-ish: value = i*100 + j*10 + k, kept small via %
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    self.w.world[i][j][k] = (i + j + k) % 6

    def test_axis_orientation(self):
        # axis j: rows i, columns k
        out = self.w.render_slice(0, "j").splitlines()
        self.assertEqual(out[0], "--- slice j=0 ---")
        self.assertEqual(len(out), 1 + self.w.x)
        self.assertEqual(len(out[1].split()[-1]), self.w.z)
        # axis i: rows j, columns k
        out = self.w.render_slice(0, "i").splitlines()
        self.assertEqual(len(out), 1 + self.w.y)
        self.assertEqual(len(out[1].split()[-1]), self.w.z)
        # axis k: rows i, columns j
        out = self.w.render_slice(0, "k").splitlines()
        self.assertEqual(len(out), 1 + self.w.x)
        self.assertEqual(len(out[1].split()[-1]), self.w.y)

    def test_cell_content(self):
        out = self.w.render_slice(1, "j").splitlines()
        self.assertEqual(out[1].split()[-1],
                         "".join(height_char((0 + 1 + k) % 6) for k in range(4)))

    def test_all_slices_count(self):
        self.assertEqual(self.w.render_all_slices("j").count("--- slice"), self.w.y)
        self.assertEqual(self.w.render_all_slices("I").count("--- slice"), self.w.x)
        self.assertEqual(self.w.render_all_slices("k").count("--- slice"), self.w.z)

    def test_errors(self):
        with self.assertRaises(ValueError):
            self.w.render_all_slices("q")
        with self.assertRaises(IndexError):
            self.w.render_slice(3, "j")
        with self.assertRaises(IndexError):
            self.w.render_slice(-1, "j")  # must not wrap around

    def test_format_rows(self):
        rows = rendering.format_rows(self.w.world).splitlines()
        self.assertEqual(len(rows), self.w.x * self.w.y)
        self.assertEqual(rows[0], str(self.w.world[0][0]))


if __name__ == "__main__":
    unittest.main()
