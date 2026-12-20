"""Tests for the rule schema, the editor's document helpers and a Tk smoke
test of the editor (skipped without a display)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_rules import MINIMAL
from world_generator import rules_schema as schema
from world_generator.rules import builtin_rules, parse_rules


class SchemaTests(unittest.TestCase):
    def test_schema_covers_every_parser_field(self):
        # Adding a field to a rules dataclass without describing it here must fail.
        self.assertEqual(schema.schema_coverage(), {})

    def test_new_document_and_builtins_are_valid(self):
        self.assertIsNone(schema.validate_document(schema.new_document()))
        for name in builtin_rules():
            doc = schema.document_from_builtin(name)
            self.assertIsNone(schema.validate_document(doc), name)
            # cleaning must not change the meaning
            self.assertEqual(parse_rules(schema.clean_document(doc)).raw["name"], name)

    def test_validation_reports_errors(self):
        doc = schema.new_document()
        doc["depth_types"][1]["depth"] = [2, 3]
        self.assertIn("contiguous", schema.validate_document(doc))
        doc = schema.new_document()
        doc["ores"].append({"name": "x", "char": "x", "depth_types": ["rock"], "chance": 2})
        self.assertIn("chance", schema.validate_document(doc))

    def test_clean_document_strips_empty_optionals(self):
        doc = schema.new_document()
        doc["description"] = ""
        doc["depth_types"][0]["color"] = ""
        doc["depth_types"][0]["id"] = None
        doc["ores"].append({"name": "x", "char": "x", "depth_types": ["rock"], "chance": 0.1,
                            "depth": [None, None], "color": None})
        clean = schema.clean_document(doc)
        self.assertNotIn("description", clean)
        self.assertNotIn("color", clean["depth_types"][0])
        self.assertNotIn("id", clean["depth_types"][0])
        self.assertNotIn("depth", clean["ores"][0])
        self.assertNotIn("color", clean["ores"][0])
        self.assertEqual(doc["description"], "")                  # original untouched
        self.assertIsNone(schema.validate_document(clean))

    def test_make_bands_contiguous(self):
        bands = [{"depth": [0, 0]}, {"depth": [5, 9]}, {"depth": [3, None]}, {"depth": [2, 2]}]
        schema.make_bands_contiguous(bands)
        self.assertEqual([b["depth"] for b in bands], [[0, 0], [1, 9], [10, 10], [11, None]])
        bands = [{}]
        schema.make_bands_contiguous(bands)
        self.assertEqual(bands[0]["depth"], [0, None])

    def test_field_applies(self):
        level = next(f for f in schema.LIQUID_FIELDS if f.key == "level")
        self.assertTrue(schema.field_applies(level, {"placement": "sea"}))
        self.assertFalse(schema.field_applies(level, {"placement": "pools"}))
        name = next(f for f in schema.LIQUID_FIELDS if f.key == "name")
        self.assertTrue(schema.field_applies(name, {"placement": "pools"}))

    def test_load_and_save_document(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            p.write_text(json.dumps(MINIMAL))
            doc = schema.load_document(str(p))
            self.assertEqual(doc["name"], "t")
            schema.save_document(doc, str(p))
            self.assertIsNone(schema.validate_document(schema.load_document(str(p))))
            p.write_text("[1, 2]")
            with self.assertRaises(Exception):  # noqa: B017 - RulesError or ValueError both fine
                schema.load_document(str(p))


class EditorSmokeTest(unittest.TestCase):
    def test_editor_forms_and_list_operations(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"no Tk display available: {exc}")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        try:
            import rules_editor
            root.withdraw()
            rules_editor.messagebox.showinfo = lambda *a, **k: None
            rules_editor.messagebox.showerror = lambda *a, **k: None
            rules_editor.messagebox.askyesnocancel = lambda *a, **k: False     # "discard", never a modal dialog
            rules_editor.messagebox.askyesno = lambda *a, **k: True
            app = rules_editor.RulesEditor(root)
            root.update()
            self.assertIsNone(app.validate())
            # visit every node and build its form
            for node in app.tree.get_children(""):
                app.tree.selection_set(node)
                app.on_select()
                for child in app.tree.get_children(node):
                    app.tree.selection_set(child)
                    app.on_select()
            # add an ore, edit it through the document, validate
            app.tree.selection_set("ores")
            app.on_select()
            app.list_add()
            self.assertEqual(len(app.doc["ores"]), 1)
            self.assertTrue(app.modified)
            app.doc["ores"][0]["depth_types"] = ["rock"]
            app.changed()
            self.assertIsNone(app.validate())
            app.list_duplicate()
            self.assertEqual(len(app.doc["ores"]), 2)
            self.assertNotEqual(app.doc["ores"][0]["char"], app.doc["ores"][1]["char"])
            app.list_move(-1)
            self.assertEqual(app.selected, "ores:0")
            app.list_remove()
            self.assertEqual(len(app.doc["ores"]), 1)
            # depth types: add splits the last band; remove repairs bands
            app.tree.selection_set("depth_types:2")
            app.on_select()
            app.list_add()
            self.assertIsNone(app.validate())
            app.list_remove()
            self.assertIsNone(app.validate())
            # invalid value is reported, not raised
            app.doc["terrain"]["base_height"] = 500
            app.changed()
            self.assertIn("base_height", app.validate())
            app.doc["terrain"]["base_height"] = 28
            # preview and save
            app.preview()
            self.assertIn("side view", app.preview_text.get("1.0", "end"))
            with tempfile.TemporaryDirectory() as d:
                path = str(Path(d) / "out.json")
                self.assertTrue(app._write(path))
                self.assertFalse(app.modified)
                self.assertIsNone(schema.validate_document(schema.load_document(path)))
                app.open_file(path)
                self.assertEqual(app.path, path)
            app.new_from_builtin("volcanic")
            self.assertEqual(app.doc["name"], "volcanic")
            self.assertIsNone(app.validate())
            # undo / redo of a burst of edits
            app.doc["terrain"]["amplitude"] = 3
            app.changed()
            app.doc["terrain"]["amplitude"] = 4
            app.changed()
            app.undo()
            self.assertEqual(app.doc["terrain"]["amplitude"], 16)
            app.redo()
            self.assertEqual(app.doc["terrain"]["amplitude"], 4)
            app.undo()
            app.undo()                                         # nothing more: harmless
            self.assertEqual(app.doc["terrain"]["amplitude"], 16)
            app.preview_channel.set("ore")
            app.preview()
            self.assertIn("channel ore", app.preview_text.get("1.0", "end"))
            # structures list: add one (file widget), missing file / materials are reported
            app.new_file()
            app.tree.selection_set("structures")
            app.on_select()
            app.list_add()
            self.assertEqual(app.selected, "structures:0")
            self.assertIn("structure", app.validate())            # empty file reference
            app.doc["structures"][0]["file"] = "monolith"
            app.changed()
            self.assertIn("obsidian_block", app.validate())       # material missing from the rule set
            app.doc["depth_types"].append({"name": "obsidian_block", "char": "O", "structure_only": True})
            app.changed(structure=True)
            self.assertIsNone(app.validate())
            app.tree.selection_set("depth_types:3")
            app.on_select()                                        # form with the structure_only checkbox
            app.preview()
            self.assertIn("structures (cells)", app.preview_text.get("1.0", "end"))
        finally:
            root.destroy()
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
