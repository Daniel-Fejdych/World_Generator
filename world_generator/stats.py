"""Summary statistics for a world.

This module is deliberately free of dependencies on the rest of the package:
it only knows about the raw ``cells`` structure (a nested ``list`` indexed as
``cells[i][j][k]``) and a threshold value.
"""

from __future__ import annotations

from dataclasses import dataclass

Cells = list  # type alias for readability: list[list[list[int]]]


@dataclass
class GenerateStats:
    """Summary of a world's contents.

    Attributes:
        threshold_hit: ``True`` if at least one cell has a value ``>= threshold``.
        max_height:    the largest cell value in the world.
        mean_height:   the arithmetic mean of all cell values.
        population:    the number of cells with a value ``> 0``.

    Note:
        ``bool(stats)`` is ``True`` only when the threshold was hit. This keeps
        backwards compatibility with the original program, where ``generate()``
        returned a bare boolean. Be careful: a perfectly good world whose peak
        did not reach the threshold is *falsy*, so do not write ``if stats:``
        to check whether generation succeeded.
    """

    threshold_hit: bool
    max_height: int
    mean_height: float
    population: int

    def __bool__(self) -> bool:
        return self.threshold_hit


def compute_stats(cells: Cells, threshold: int) -> GenerateStats:
    """Compute :class:`GenerateStats` for a ``cells[i][j][k]`` structure.

    Works for any cell values, including negative ones (which can only occur
    after ``WorldMap.randomise(clamp=False)``).
    """
    values = [v for plane in cells for row in plane for v in row]
    if not values:
        # Cannot normally happen (WorldMap rejects empty dimensions), but keep
        # the function total so it is safe to call on anything.
        return GenerateStats(threshold_hit=False, max_height=0,
                             mean_height=0.0, population=0)
    return GenerateStats(
        threshold_hit=any(v >= threshold for v in values),
        max_height=max(values),
        mean_height=sum(values) / len(values),
        population=sum(1 for v in values if v > 0),
    )
