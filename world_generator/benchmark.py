"""Timing helpers: how large a cubic world can a rule set generate in a
given number of seconds, and how fast is each rule set?

Generation time grows roughly with the number of cells (n³ for a cube), so
:func:`largest_cube` extrapolates from a small measurement with cubic
scaling, then narrows the bracket between the largest cube that fit and the
smallest that did not. Every measurement is a full generation, so the whole
search costs a handful of runs of up to the budget each.

The smallest valid cube for a rule set is ``base_height + 1`` (the surface
must fit inside the world); rule sets with a tall ``base_height`` cannot
produce small cubes at all.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .rules import RuleSet
from .world import World


@dataclass(frozen=True)
class Measurement:
    n: int
    seconds: float

    @property
    def cells(self) -> int:
        return self.n ** 3

    @property
    def cells_per_second(self) -> float:
        return self.cells / self.seconds if self.seconds > 0 else float("inf")


@dataclass
class CubeResult:
    rules: RuleSet
    budget: float
    min_cube: int
    max_n: int = 1024
    measurements: list[Measurement] = field(default_factory=list)
    best: Measurement | None = None        # largest cube within the budget
    too_slow: Measurement | None = None    # smallest cube over the budget

    @property
    def exact(self) -> bool:
        """True when the bracket is tight: ``too_slow.n == best.n + 1``."""
        return (self.best is not None and self.too_slow is not None
                and self.too_slow.n == self.best.n + 1)

    @property
    def bracketed(self) -> bool:
        """True when both a fitting and a too-slow cube were measured."""
        return self.best is not None and self.too_slow is not None


def min_cube(rules: RuleSet) -> int:
    """Edge length of the smallest cube the rule set can generate."""
    return max(2, rules.terrain.base_height + 1)


def time_cube(rules: RuleSet, n: int, seed: int = 0) -> Measurement:
    """Generate an ``n x n x n`` world and return how long it took."""
    world = World(rules, n, n, n, seed=seed)
    start = time.perf_counter()
    world.generate()
    return Measurement(n, time.perf_counter() - start)


def largest_cube(rules: RuleSet, seconds: float, seed: int = 0, max_n: int = 1024,
                 max_measurements: int = 10, tolerance: float = 0.02,
                 progress: Callable[[Measurement], None] | None = None) -> CubeResult:
    """Find the largest ``n`` such that an ``n³`` world generates within
    ``seconds`` (for one seed, on this machine, right now).

    ``best`` is ``None`` if even the smallest valid cube is too slow. The
    search stops when the bracket ``(best.n, too_slow.n)`` is closed to
    within ``tolerance`` (relative) or one cell, or after
    ``max_measurements`` generations; ``best`` is then a lower bound and
    ``too_slow`` (if any) an upper bound.
    """
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    result = CubeResult(rules, seconds, min_cube(rules), max_n)

    def measure(n: int) -> Measurement:
        m = time_cube(rules, n, seed)
        result.measurements.append(m)
        if progress is not None:
            progress(m)
        return m

    m = measure(result.min_cube)
    if m.seconds > seconds:
        result.too_slow = m
        return result
    result.best = m
    if result.min_cube >= max_n:
        return result

    while len(result.measurements) < max_measurements:
        lo, hi = result.best, result.too_slow
        # Cubic-scaling estimate of the edge that would take exactly `seconds`.
        estimate = int(lo.n * (seconds / max(lo.seconds, 1e-6)) ** (1 / 3))
        if hi is None:
            # Grow by at least 5% so the search cannot creep upwards one cell
            # at a time, and by at most 3x so a bad estimate cannot explode.
            n = min(max(estimate, lo.n + max(1, lo.n // 20)), lo.n * 3, max_n)
        else:
            gap = hi.n - lo.n
            if gap <= 1 or gap <= lo.n * tolerance:
                break
            # Blend the model estimate with plain bisection: the estimate is
            # usually close, the bisection guarantees the bracket shrinks.
            n = min(max((estimate + (lo.n + hi.n) // 2) // 2, lo.n + 1), hi.n - 1)
        m = measure(n)
        if m.seconds <= seconds:
            result.best = m
            if n >= max_n:
                break
        else:
            result.too_slow = m
    return result
