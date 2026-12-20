"""The :class:`WorldMap` class: a 3-D grid of integer "heights" plus the
probabilistic growth model that fills it and the noise pass that perturbs it.

The generation model (unchanged from the original program)
-----------------------------------------------------------
The grid is ``cells[i][j][k]`` with ``0 <= i < x``, ``0 <= j < y``,
``0 <= k < z``. Planes are processed in order of increasing ``i``; every cell
in plane ``i`` depends only on plane ``i - 1``, so plane ``i - 1`` is always
complete when plane ``i`` is generated.

For each cell ``(i, j, k)``::

    base = cells[i-1][j][k]            # 0 for the first plane
    p    = GROWTH_PROBABILITY[base]    # 0.25 / 0.33 / 0.50 / 0.60 for base 0..3,
                                       # GROWTH_PROBABILITY_DEFAULT (0.01) otherwise
    if cells[i-1][j-1][k] > 0 or cells[i-1][j][k-1] > 0:
        p *= DIAGONAL_BONUS            # x3 - growth "spreads" from populated
                                       # neighbours in the previous plane
    p = min(p, 1.0)
    cells[i][j][k] = base + 1 with probability p, otherwise base

Consequences worth knowing:

* Values never decrease along the x-axis (``i``), and ``cells[i][j][k] <= i + 1``.
* Once a column has reached height 4 its growth probability collapses to
  1 % (3 % with a populated diagonal), so heights above 4 are rare and the
  default threshold of 9 is practically never reached in small worlds.
* Only two of the four diagonal neighbours (``j-1`` and ``k-1``) are checked,
  which biases growth towards increasing ``j`` and ``k``. This asymmetry is
  part of the original model and is kept deliberately; see the README.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import ClassVar

from . import rendering, storage
from .stats import GenerateStats, compute_stats


class WorldMap:
    """3-D world generator with probabilistic growth along the x-axis.

    Args:
        x, y, z:   grid dimensions (all ``>= 1``).
        seed:      seed for the internal random generator. Two ``WorldMap``
                   objects with the same dimensions and seed that perform the
                   same sequence of operations produce identical results.
        threshold: height at which :attr:`GenerateStats.threshold_hit` becomes
                   ``True``. It does not influence generation in any way.

    The grid is exposed as :attr:`world` (``world[i][j][k]``) and can also be
    indexed directly: ``w[i][j][k]``.
    """

    DEFAULT_THRESHOLD = 9

    #: Growth probability indexed by the height of the cell in the previous
    #: plane. Heights not listed use :attr:`GROWTH_PROBABILITY_DEFAULT`.
    GROWTH_PROBABILITY: ClassVar[dict[int, float]] = {0: 0.25, 1: 0.33, 2: 0.50, 3: 0.60}
    GROWTH_PROBABILITY_DEFAULT = 0.01
    #: Multiplier applied when a diagonal neighbour in the previous plane is populated.
    DIAGONAL_BONUS = 3.0

    def __init__(self, x: int, y: int, z: int,
                 seed: int | None = None,
                 threshold: int = DEFAULT_THRESHOLD):
        if x < 1 or y < 1 or z < 1:
            raise ValueError(f"Dimensions must be positive, got ({x}, {y}, {z})")
        self.x, self.y, self.z = x, y, z
        self.threshold = threshold
        self.seed = seed
        self.rng = random.Random(seed)
        self.world: list = [[[0] * z for _ in range(y)] for _ in range(x)]

    # ------------------------------------------------------------------ access
    @property
    def dimensions(self) -> tuple[int, int, int]:
        return self.x, self.y, self.z

    def _in_bounds(self, i: int, j: int, k: int) -> bool:
        return 0 <= i < self.x and 0 <= j < self.y and 0 <= k < self.z

    def get(self, i: int, j: int, k: int, default: int = 0) -> int:
        """Return ``world[i][j][k]``, or ``default`` when the index is outside
        the grid. Unlike plain list indexing, negative indices do *not* wrap."""
        return self.world[i][j][k] if self._in_bounds(i, j, k) else default

    def __getitem__(self, idx):
        return self.world[idx]

    def _neighbour_values(self, i: int, j: int, k: int) -> Iterator[int]:
        """Yield the values of the (up to) six face-adjacent neighbours that
        lie inside the grid. Out-of-grid neighbours are skipped, not treated
        as 0, so boundary cells are not dragged towards zero."""
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0),
                           (0, 1, 0), (0, -1, 0),
                           (0, 0, 1), (0, 0, -1)):
            ni, nj, nk = i + di, j + dj, k + dk
            if self._in_bounds(ni, nj, nk):
                yield self.world[ni][nj][nk]

    # -------------------------------------------------------------- generation
    def _probability_for(self, i: int, j: int, k: int) -> float:
        """Growth probability for cell ``(i, j, k)``; always within ``[0, 1]``."""
        height = self.get(i - 1, j, k)
        p = self.GROWTH_PROBABILITY.get(height, self.GROWTH_PROBABILITY_DEFAULT)
        if self.get(i - 1, j - 1, k) > 0 or self.get(i - 1, j, k - 1) > 0:
            p *= self.DIAGONAL_BONUS
        # The original code could return 1.8 here. Clamping does not change the
        # outcome (random() < 1.8 and random() < 1.0 are both always true) but
        # keeps the value an actual probability.
        return min(p, 1.0)

    def _grow(self, i: int, j: int, k: int, probability: float) -> None:
        base = self.get(i - 1, j, k)  # 0 for the first plane
        self.world[i][j][k] = base + 1 if self.rng.random() < probability else base

    def generate(self) -> GenerateStats:
        """Fill the whole grid using the growth model (overwriting any
        existing contents) and return :class:`GenerateStats`.

        Calling ``generate()`` twice on the same object gives two *different*
        worlds, because the random generator continues from where it left off.
        """
        for i, j, k in product(range(self.x), range(self.y), range(self.z)):
            self._grow(i, j, k, self._probability_for(i, j, k))
        return self.stats()

    def stats(self) -> GenerateStats:
        """Statistics for the current grid contents."""
        return compute_stats(self.world, self.threshold)

    # ------------------------------------------------------------------- noise
    def randomise(self, max_offset: int = 1, iterations: int = 1,
                  clamp: bool = True, simultaneous: bool = False) -> None:
        """Re-draw every cell uniformly from the range spanned by its
        face-adjacent neighbours, widened by ``max_offset`` on both sides.

        Despite being called "smoothing" in earlier versions this is really a
        *noise* pass: each new value is ``randint(min(nbrs) - max_offset,
        max(nbrs) + max_offset)``. With ``max_offset=0`` values are confined to
        the local neighbourhood and the world does get smoother; larger
        offsets add noise. After a pass the monotonic-along-x property of
        generated worlds no longer holds.

        Every cell is processed, including cells on the boundary of the grid
        (which only see their in-grid neighbours). Worlds with any dimension
        equal to 1 are therefore handled too.

        Args:
            max_offset:   extra range added below the minimum and above the
                          maximum of the neighbours (``>= 0``).
            iterations:   number of passes (``>= 0``; 0 is a no-op).
            clamp:        keep values ``>= 0``. With ``clamp=False`` negative
                          heights can appear (rendered as ``~``).
            simultaneous: if ``True`` every pass reads the grid as it was at
                          the start of the pass (unbiased). If ``False`` (the
                          default, original behaviour) cells are updated in
                          place, so cells later in ``i, j, k`` order already
                          see their predecessors' new values; this makes the
                          result drift in the direction of iteration.
        """
        if max_offset < 0:
            raise ValueError("max_offset must be >= 0")
        if iterations < 0:
            raise ValueError("iterations must be >= 0")

        for _ in range(iterations):
            if simultaneous:
                # Build the whole new grid from the old one, then swap. Every
                # cell is written, so nothing is accidentally reset to 0.
                self.world = [[[self._draw(i, j, k, max_offset, clamp)
                                for k in range(self.z)]
                               for j in range(self.y)]
                              for i in range(self.x)]
            else:
                for i, j, k in product(range(self.x), range(self.y), range(self.z)):
                    self.world[i][j][k] = self._draw(i, j, k, max_offset, clamp)

    def _draw(self, i: int, j: int, k: int, max_offset: int, clamp: bool) -> int:
        """Draw the new value for one cell during :meth:`randomise`."""
        nbrs = list(self._neighbour_values(i, j, k))
        if not nbrs:  # a 1x1x1 world: nothing to draw from, keep the value
            nbrs = [self.world[i][j][k]]
        lo = min(nbrs) - max_offset
        hi = max(nbrs) + max_offset
        if clamp and lo < 0:
            lo = 0
            # If every neighbour is negative (possible after an unclamped
            # pass) ``hi`` can be below 0 too; keep the range valid.
            hi = max(hi, lo)
        return self.rng.randint(lo, hi)

    # --------------------------------------------------------------- rendering
    def render_slice(self, index: int, axis: str = "j") -> str:
        """Text rendering of one slice; see :mod:`world_generator.rendering`."""
        return rendering.render_slice(self.world, index, axis)

    def render_all_slices(self, axis: str = "j") -> str:
        """Text rendering of every slice along ``axis`` (``"i"``, ``"j"`` or ``"k"``)."""
        return rendering.render_all_slices(self.world, axis)

    def print_map(self, axis: str = "j") -> None:
        print(self.render_all_slices(axis))

    def print_world(self) -> None:
        """Legacy output: print every ``world[i][j]`` row as a Python list."""
        print(rendering.format_rows(self.world))

    # ---------------------------------------------------------------------- IO
    def save(self, path: str | Path) -> None:
        """Write the world (dimensions, threshold, seed and cells) as JSON."""
        storage.write_world_file(path, self.dimensions, self.threshold,
                                 self.seed, self.world)

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> WorldMap:
        """Load a world written by :meth:`save`.

        The random generator is seeded with the seed stored in the file (so a
        loaded world behaves like a freshly generated one with that seed), or
        with ``seed`` if given. Note that the stored seed reproduces the
        *generation*; if the saved world had already been randomised the
        generator state is not restored.

        Raises:
            storage.WorldFileError: if the file is unreadable or malformed.
        """
        data = storage.read_world_file(path, cls.DEFAULT_THRESHOLD)
        x, y, z = data.dimensions
        w = cls(x, y, z, seed=data.seed if seed is None else seed,
                threshold=data.threshold)
        w.world = data.cells
        return w
