"""Reading and writing worlds as JSON files.

File format (``"format"`` was added in version 1; files written by the
original program lack ``"format"`` and ``"seed"`` and still load fine)::

    {
      "format": "world-generator/1",
      "dimensions": [x, y, z],
      "threshold": 9,
      "seed": 42,            # or null when the world was not seeded
      "world": [[[0, 1, ...], ...], ...]     # cells[i][j][k], plain ints
    }

This module only deals with the *data*; it has no knowledge of
:class:`~world_generator.worldmap.WorldMap`, which keeps the import graph a
simple tree (``worldmap`` -> ``storage``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_TAG = "world-generator/1"


class WorldFileError(ValueError):
    """Raised when a world file (legacy or rule-based) is missing, malformed
    or inconsistent."""


@dataclass
class WorldData:
    """Validated contents of a world file."""

    dimensions: tuple[int, int, int]
    threshold: int
    seed: int | None
    cells: list  # cells[i][j][k]


def _is_int(value: Any) -> bool:
    # bool is a subclass of int in Python; reject it so "true" in a JSON file
    # is not silently treated as a height of 1.
    return isinstance(value, int) and not isinstance(value, bool)


def validate_cells(cells: Any, dimensions: tuple[int, int, int]) -> None:
    """Raise :class:`WorldFileError` unless ``cells`` is an x*y*z grid of ints."""
    x, y, z = dimensions
    if not isinstance(cells, list) or len(cells) != x:
        raise WorldFileError(f"'world' must be a list of {x} planes")
    for i, plane in enumerate(cells):
        if not isinstance(plane, list) or len(plane) != y:
            raise WorldFileError(f"plane {i} must contain {y} rows")
        for j, row in enumerate(plane):
            if not isinstance(row, list) or len(row) != z:
                raise WorldFileError(f"row ({i}, {j}) must contain {z} cells")
            for k, value in enumerate(row):
                if not _is_int(value):
                    raise WorldFileError(
                        f"cell ({i}, {j}, {k}) is {value!r}; cells must be integers")


def to_dict(dimensions: tuple[int, int, int], threshold: int,
            seed: int | None, cells: list) -> dict:
    """Build the JSON-serialisable dictionary for a world."""
    return {
        "format": FORMAT_TAG,
        "dimensions": list(dimensions),
        "threshold": threshold,
        "seed": seed,
        "world": cells,
    }


def from_dict(data: Any, default_threshold: int) -> WorldData:
    """Validate a parsed JSON object and return :class:`WorldData`.

    ``threshold`` and ``seed`` are optional (older files lack ``seed``).
    """
    if not isinstance(data, dict):
        raise WorldFileError("top-level JSON value must be an object")

    dims = data.get("dimensions")
    if (not isinstance(dims, list) or len(dims) != 3
            or not all(_is_int(d) and d >= 1 for d in dims)):
        raise WorldFileError("'dimensions' must be a list of three positive integers")
    dimensions = (dims[0], dims[1], dims[2])

    threshold = data.get("threshold", default_threshold)
    if not _is_int(threshold):
        raise WorldFileError("'threshold' must be an integer")

    seed = data.get("seed")
    if seed is not None and not _is_int(seed):
        raise WorldFileError("'seed' must be an integer or null")

    if "world" not in data:
        raise WorldFileError("missing 'world' entry")
    validate_cells(data["world"], dimensions)

    return WorldData(dimensions=dimensions, threshold=threshold,
                     seed=seed, cells=data["world"])


def write_world_file(path: str | Path, dimensions: tuple[int, int, int],
                     threshold: int, seed: int | None, cells: list) -> None:
    """Serialise a world to ``path`` as JSON (overwrites silently)."""
    Path(path).write_text(json.dumps(to_dict(dimensions, threshold, seed, cells)),
                          encoding="utf-8")


def read_world_file(path: str | Path, default_threshold: int) -> WorldData:
    """Load and validate a world file.

    Raises:
        WorldFileError: if the file cannot be read, is not valid JSON, or does
            not describe a consistent world.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WorldFileError(f"cannot read {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WorldFileError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return from_dict(data, default_threshold)
    except WorldFileError as exc:
        raise WorldFileError(f"{path}: {exc}") from exc


# --------------------------------------------------------------------------
# Generic JSON helpers (used by the rule-based World as well)
# --------------------------------------------------------------------------
def write_json(path: str | Path, data: Any) -> None:
    """Write ``data`` as compact JSON to ``path`` (overwrites silently)."""
    Path(path).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    """Read a JSON file; raises ``ValueError`` with a clear message on failure."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
