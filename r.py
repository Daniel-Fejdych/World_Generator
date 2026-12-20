#!/usr/bin/env python3
"""
scanner.py

Walks the current directory (and all subdirectories) and writes everything
to a single text file: directory layout, file names, and file contents.

The output is JSON; file contents are Base64-encoded so the snapshot stays
valid text even when the original files are binary.
"""

import os
import sys
import json
import base64

OUTPUT_FILE = "snapshot.json"


def scan_tree(root="."):
    """Return a dict describing the directory tree under `root`."""
    directories = []
    files = []

    output_abs = os.path.abspath(os.path.join(root, OUTPUT_FILE))

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)

        # Record every non-root directory (so empty dirs are preserved)
        if rel_dir != ".":
            directories.append(rel_dir)

        for filename in filenames:
            full_path = os.path.join(dirpath, filename)

            # Skip the snapshot file itself
            if os.path.abspath(full_path) == output_abs:
                continue

            rel_path = os.path.relpath(full_path, root)

            with open(full_path, "rb") as f:
                raw = f.read()

            files.append({
                "path": rel_path,
                "content_b64": base64.b64encode(raw).decode("ascii"),
            })

    return {
        "version": 1,
        "directories": directories,
        "files": files,
    }


def main():
    data = scan_tree(".")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data['directories'])} directories and "
          f"{len(data['files'])} files to {OUTPUT_FILE!r}")


if __name__ == "__main__":
    main()