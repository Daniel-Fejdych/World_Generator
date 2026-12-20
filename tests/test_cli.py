"""Tests for the legacy command of the command-line interface."""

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
            code = main(["legacy", *argv])
        except SystemExit as exc:  # argparse errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class LegacyCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "w.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_generate_default(self):
        code, out, _ = run("--seed", "1")
        self.assertEqual(code, 0)
        self.assertIn("Generated 11x11x11", out)
        self.assertEqual(out.count("--- slice"), 11)

    def test_axis_and_legend(self):
        code, out, _ = run("--seed", "1", "-x", "2", "-y", "3", "-z", "4",
                           "--axis", "k", "--legend")
        self.assertEqual(code, 0)
        self.assertEqual(out.count("--- slice k="), 4)
        self.assertIn("legend:", out)

    def test_print_rows(self):
        code, out, _ = run("--seed", "1", "-x", "2", "-y", "2", "-z", "2", "--print-rows")
        self.assertEqual(code, 0)
        self.assertNotIn("--- slice", out)
        self.assertEqual(sum(line.startswith("[") for line in out.splitlines()), 4)

    def test_usage_errors(self):
        for argv in (["-x", "0"], ["--randomise", "-1"],
                     ["--randomise", "1", "--randomise-offset", "-1"],
                     ["--axis", "q"]):
            code, _, err = run(*argv)
            self.assertEqual(code, 2, argv)
            self.assertTrue(err.strip(), argv)

    def test_save_then_load_with_randomise(self):
        code, _, _ = run("--seed", "3", "-x", "3", "-y", "3", "-z", "3",
                         "--save", self.path, "--quiet")
        self.assertEqual(code, 0)
        self.assertTrue(Path(self.path).exists())
        code, out, err = run("--load", self.path, "--randomise", "2", "--threshold", "1")
        self.assertEqual(code, 0, err)
        self.assertIn("Loaded 3x3x3", out)
        self.assertIn("Randomised x2", out)
        self.assertIn("threshold_hit=True", out)

    def test_load_warns_about_dimensions(self):
        run("--seed", "3", "-x", "2", "-y", "2", "-z", "2", "--save", self.path, "--quiet")
        code, _, err = run("--load", self.path, "-x", "5")
        self.assertEqual(code, 0)
        self.assertIn("ignored", err)

    def test_load_bad_file_is_clean_error(self):
        Path(self.path).write_text("{}")
        code, _, err = run("--load", self.path)
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("error:"))
        code, _, err = run("--load", self.path + ".missing")
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("error:"))


if __name__ == "__main__":
    unittest.main()
