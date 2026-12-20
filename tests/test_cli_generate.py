"""Tests for the generate / view / rules commands."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from world_generator.cli import main


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class GenerateCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "w.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_command_is_generate(self):
        code, out, err = run("--rules", "flatland", "--seed", "1")
        self.assertEqual(code, 0, err)
        self.assertIn("rules 'flatland'", out)
        self.assertIn("--- side view", out)

    def test_explicit_generate_with_overrides_and_views(self):
        for view in ("side", "front", "top", "surface"):
            code, out, err = run("generate", "--rules", "overworld", "-x", "8", "-y", "48",
                                 "-z", "6", "--seed", "2", "--view", view, "--legend", "--stats")
            self.assertEqual(code, 0, err)
            self.assertIn("Generated 8x48x6", out)
            self.assertIn("legend:", out)
            self.assertIn("depth types:", out)

    def test_all_slices_and_channel(self):
        code, out, err = run("--rules", "flatland", "-x", "4", "-z", "3", "--seed", "1",
                             "--all", "--channel", "liquid")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.count("--- side view"), 3)

    def test_usage_errors(self):
        for argv in (["-x", "0"], ["-y", "1"], ["--view", "iso"],
                     ["--rules", "flatland", "--slice", "99"],
                     ["--rules", "flatland", "--view", "top", "--slice", "1"]):
            code, _, err = run(*argv)
            self.assertEqual(code, 2, argv)
            self.assertTrue(err.strip())

    def test_unknown_rules_is_runtime_error(self):
        code, _, err = run("--rules", "no-such-rules")
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("error:"))

    def test_save_and_view(self):
        code, _, err = run("--rules", "flatland", "-x", "5", "-z", "5", "--seed", "7",
                           "--save", self.path, "--quiet")
        self.assertEqual(code, 0, err)
        code, out, err = run("view", self.path, "--view", "surface", "--stats")
        self.assertEqual(code, 0, err)
        self.assertIn("Loaded 5x24x5", out)
        self.assertIn("--- surface view", out)
        Path(self.path).write_text("{}")
        code, _, err = run("view", self.path)
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("error:"))

    def test_rules_commands(self):
        code, out, _ = run("rules", "list")
        self.assertEqual(code, 0)
        self.assertIn("overworld", out)
        code, out, _ = run("rules", "list", "--time", "16")
        self.assertEqual(code, 2)                      # 16 < base_height + 1 of several sets
        code, out, _ = run("rules", "show", "flatland")
        self.assertEqual(code, 0)
        self.assertIn('"depth_types"', out)
        code, out, _ = run("rules", "validate", "mountains")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("OK:"))
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text('{"format": "world-generator-rules/2"}')
        code, _, err = run("rules", "validate", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("missing required key", err)


if __name__ == "__main__":
    unittest.main()
