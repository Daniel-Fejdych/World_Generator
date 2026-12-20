"""Seeded fractal value noise in 2-D and 3-D, pure Python.

Value noise places a random value on every point of a coarse lattice and
interpolates smoothly between them; several such lattices ("octaves") with
decreasing spacing and amplitude are summed to get detail at multiple scales.
It is not as pretty as Perlin/simplex noise but it is simple, dependency-free
and fast enough for the grid sizes this program targets.

All randomness comes from the :class:`random.Random` passed in, so the field
is fully determined by the seed and the parameters.

Performance notes: lattice values are stored as flat lists and ``sample2`` /
``sample3`` are written with local variables only. Expect roughly 1-2 µs per
octave per sample in CPython.
"""

from __future__ import annotations

import random
from math import prod


class ValueNoise:
    """Fractal value noise over a finite integer domain ``[0, shape[d])``.

    Args:
        rng:         random source for the lattice values.
        shape:       domain size per axis (2 or 3 entries).
        scale:       spacing of the coarsest lattice, in cells. Larger values
                     give larger, smoother features.
        octaves:     number of lattices to sum (``>= 1``).
        persistence: amplitude multiplier between successive octaves.
        lacunarity:  spacing divisor between successive octaves.

    Samples are in ``[0, 1]``. Because they are weighted sums of uniform
    values they cluster around 0.5; callers that need a specific range
    should normalise (see :func:`normalised_field`).
    """

    def __init__(self, rng: random.Random, shape: tuple[int, ...], scale: float,
                 octaves: int, persistence: float, lacunarity: float):
        if len(shape) not in (2, 3):
            raise ValueError("shape must have 2 or 3 entries")
        if scale <= 0 or octaves < 1 or persistence <= 0 or lacunarity < 1:
            raise ValueError("invalid noise parameters")
        self.shape = tuple(shape)
        self.octaves: list[tuple[float, tuple[int, ...], list[float], float]] = []
        amplitude = 1.0
        amp_sum = 0.0
        spacing = float(scale)
        for _ in range(octaves):
            spacing = max(spacing, 1.0)  # never finer than one cell
            lattice = tuple(int(n / spacing) + 2 for n in shape)
            values = [rng.random() for _ in range(prod(lattice))]
            self.octaves.append((1.0 / spacing, lattice, values, amplitude))
            amp_sum += amplitude
            amplitude *= persistence
            spacing /= lacunarity
        self.amp_sum = amp_sum

    def sample2(self, x: float, z: float) -> float:
        """Noise value at ``(x, z)``; ``0 <= x < shape[0]``, ``0 <= z < shape[1]``."""
        total = 0.0
        for inv, (_, lz), vals, amp in self.octaves:
            fx = x * inv
            ix = int(fx)
            tx = fx - ix
            tx = tx * tx * (3.0 - 2.0 * tx)      # smoothstep
            fz = z * inv
            iz = int(fz)
            tz = fz - iz
            tz = tz * tz * (3.0 - 2.0 * tz)
            base = ix * lz + iz
            v00 = vals[base]
            v01 = vals[base + 1]
            v10 = vals[base + lz]
            v11 = vals[base + lz + 1]
            a = v00 + (v01 - v00) * tz
            b = v10 + (v11 - v10) * tz
            total += (a + (b - a) * tx) * amp
        return total / self.amp_sum

    def sample3(self, x: float, y: float, z: float) -> float:
        """Noise value at ``(x, y, z)``, each within its axis' domain."""
        total = 0.0
        for inv, (_, ly, lz), vals, amp in self.octaves:
            fx = x * inv
            ix = int(fx)
            tx = fx - ix
            tx = tx * tx * (3.0 - 2.0 * tx)
            fy = y * inv
            iy = int(fy)
            ty = fy - iy
            ty = ty * ty * (3.0 - 2.0 * ty)
            fz = z * inv
            iz = int(fz)
            tz = fz - iz
            tz = tz * tz * (3.0 - 2.0 * tz)
            sx = ly * lz
            base = ix * sx + iy * lz + iz
            v000 = vals[base]
            v001 = vals[base + 1]
            v010 = vals[base + lz]
            v011 = vals[base + lz + 1]
            v100 = vals[base + sx]
            v101 = vals[base + sx + 1]
            v110 = vals[base + sx + lz]
            v111 = vals[base + sx + lz + 1]
            a = v000 + (v001 - v000) * tz
            b = v010 + (v011 - v010) * tz
            c = v100 + (v101 - v100) * tz
            d = v110 + (v111 - v110) * tz
            e = a + (b - a) * ty
            f = c + (d - c) * ty
            total += (e + (f - e) * tx) * amp
        return total / self.amp_sum


def normalised_field(noise: ValueNoise, width: int, depth: int) -> list[float]:
    """Sample a 2-D noise over ``width x depth`` and rescale to exactly ``[0, 1]``.

    Returns a flat list indexed ``x * depth + z``. A constant field (only
    possible with a degenerate lattice) maps to all 0.5.
    """
    values = [noise.sample2(x, z) for x in range(width) for z in range(depth)]
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.5] * len(values)
    span = hi - lo
    return [(v - lo) / span for v in values]
