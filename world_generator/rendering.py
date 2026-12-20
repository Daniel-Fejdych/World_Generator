"""ASCII rendering of a world.

A world is a 3-D grid ``cells[i][j][k]`` of small integers ("heights"). The
only visual output the program supports is text: the grid is cut into 2-D
slices along one axis and every cell is drawn as a single character.

Height-to-character mapping (see :data:`HEIGHT_CHARS`)::

    value:  <0   0   1   2   3   4   >=5
    char:    ~   .   :   o   O   #    @

Slice orientation - which coordinate runs down the page (rows) and which runs
across it (columns) for each slicing axis:

    axis   one block per   rows   columns
    ----   -------------   ----   -------
     i          i            j       k
     j          j            i       k      (default; matches the original program)
     k          k            i       j

Nothing in this module depends on the rest of the package, so it can be used
on any nested list of ints.
"""

from __future__ import annotations

HEIGHT_CHARS = ".:oO#@"
"""Characters for heights 0, 1, 2, 3, 4 and >= 5 (index clamped to the last)."""

NEGATIVE_CHAR = "~"
"""Character used for negative heights (only possible after unclamped smoothing)."""

AXES = ("i", "j", "k")


def height_char(h: int) -> str:
    """Return the single character that represents height ``h``."""
    if h < 0:
        return NEGATIVE_CHAR
    return HEIGHT_CHARS[min(h, len(HEIGHT_CHARS) - 1)]


def legend() -> str:
    """Return a one-line legend describing the character mapping."""
    parts = [f"{NEGATIVE_CHAR}=<0"]
    for h, ch in enumerate(HEIGHT_CHARS):
        label = f">={h}" if h == len(HEIGHT_CHARS) - 1 else str(h)
        parts.append(f"{ch}={label}")
    return "legend: " + "  ".join(parts)


def dimensions(cells: list) -> tuple[int, int, int]:
    """Return ``(x, y, z)`` for a non-empty ``cells[i][j][k]`` structure."""
    return len(cells), len(cells[0]), len(cells[0][0])


def render_slice(cells: list, index: int, axis: str = "j") -> str:
    """Render one 2-D slice of ``cells`` as text.

    Args:
        cells: the ``cells[i][j][k]`` structure.
        index: position of the slice along ``axis`` (``0 <= index < size``).
        axis:  ``"i"``, ``"j"`` or ``"k"`` (case-insensitive).

    Raises:
        ValueError: for an unknown axis.
        IndexError: for an out-of-range index (negative indices are rejected
            rather than wrapping around as plain list indexing would).
    """
    axis = axis.lower()
    x, y, z = dimensions(cells)
    size = {"i": x, "j": y, "k": z}.get(axis)
    if size is None:
        raise ValueError(f"Unknown axis: {axis!r} (expected one of {AXES})")
    if not 0 <= index < size:
        raise IndexError(f"slice {axis}={index} out of range (0..{size - 1})")

    lines = [f"--- slice {axis}={index} ---"]
    if axis == "j":
        for i in range(x):
            row = "".join(height_char(cells[i][index][k]) for k in range(z))
            lines.append(f"i={i:3d}  {row}")
    elif axis == "i":
        for j in range(y):
            row = "".join(height_char(cells[index][j][k]) for k in range(z))
            lines.append(f"j={j:3d}  {row}")
    else:  # axis == "k"
        for i in range(x):
            row = "".join(height_char(cells[i][j][index]) for j in range(y))
            lines.append(f"i={i:3d}  {row}")
    return "\n".join(lines)


def render_all_slices(cells: list, axis: str = "j") -> str:
    """Render every slice along ``axis``, separated by blank lines."""
    axis = axis.lower()
    x, y, z = dimensions(cells)
    size = {"i": x, "j": y, "k": z}.get(axis)
    if size is None:
        raise ValueError(f"Unknown axis: {axis!r} (expected one of {AXES})")
    return "\n\n".join(render_slice(cells, n, axis) for n in range(size))


def format_rows(cells: list) -> str:
    """Legacy output: every ``cells[i][j]`` row printed as a Python list.

    This reproduces the very first version of the program's output and is
    mainly useful for debugging or for pasting into a Python session.
    """
    return "\n".join(str(row) for plane in cells for row in plane)
