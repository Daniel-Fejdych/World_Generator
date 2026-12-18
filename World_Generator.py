#!/usr/bin/env python3
"""
3D probabilistic world generator - improved and expanded.

Original model preserved: values grow along the x-axis, with growth probability
depending on the height of the previous plane and on whether diagonal neighbors
in the previous plane were already populated.

Additions:
- Safe bounds handling (no negative-index wrapping)
- Seeded RNG for reproducibility
- Configurable threshold
- Generation stats returned as GenerateStats (truthy when threshold hit)
- Smoothing (randomise) with optional simultaneous update & clamping
- ASCII rendering across i / j / k axes
- JSON save / load
- Command-line interface
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterator

HEIGHT_CHARS = ".:oO#@"  # 0..6, index clamped; >= 6 shows '@'


def height_char(h: int) -> str:
    if h < 0:
        return "~"
    return HEIGHT_CHARS[min(h, len(HEIGHT_CHARS) - 1)]


@dataclass
class GenerateStats:
    threshold_hit: bool
    max_height: int
    mean_height: float
    population: int

    def __bool__(self) -> bool:  # truthy when the threshold was reached
        return self.threshold_hit


class WorldMap:
    """3D world generator with probabilistic growth along the x-axis."""

    DEFAULT_THRESHOLD = 9

    def __init__(self, x: int, y: int, z: int,
                 seed: int | None = None,
                 threshold: int = DEFAULT_THRESHOLD):
        if x < 1 or y < 1 or z < 1:
            raise ValueError(f"Dimensions must be positive, got ({x}, {y}, {z})")
        self.x, self.y, self.z = x, y, z
        self.threshold = threshold
        self.rng = random.Random(seed)
        self.world = [[[0] * z for _ in range(y)] for _ in range(x)]

    # ------------------------------------------------------------------ access
    def _in_bounds(self, i: int, j: int, k: int) -> bool:
        return 0 <= i < self.x and 0 <= j < self.y and 0 <= k < self.z

    def get(self, i: int, j: int, k: int, default: int = 0) -> int:
        return self.world[i][j][k] if self._in_bounds(i, j, k) else default

    def __getitem__(self, idx):
        return self.world[idx]

    def _six_neighbors(self, i: int, j: int, k: int) -> Iterator[int]:
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0),
                           (0, 1, 0), (0, -1, 0),
                           (0, 0, 1), (0, 0, -1)):
            yield self.get(i + di, j + dj, k + dk)

    # -------------------------------------------------------------- generation
    def _grow(self, i: int, j: int, k: int, probability: float) -> None:
        base = self.get(i - 1, j, k)          # safe at i == 0 -> 0
        self.world[i][j][k] = base + 1 if self.rng.random() < probability else base

    def _probability_for(self, i: int, j: int, k: int) -> float:
        base = 1.0
        if self.get(i - 1, j - 1, k) > 0 or self.get(i - 1, j, k - 1) > 0:
            base *= 3
        height = self.get(i - 1, j, k)
        table = {0: 0.25, 1: 0.33, 2: 0.50, 3: 0.60}
        return table.get(height, 0.01) * base

    def generate(self) -> GenerateStats:
        """Fill the world by growth along x. Returns stats (truthy if threshold hit)."""
        for i, j, k in product(range(self.x), range(self.y), range(self.z)):
            self._grow(i, j, k, self._probability_for(i, j, k))
        return self._stats()

    def _stats(self) -> GenerateStats:
        max_h = 0
        total = 0
        pop = 0
        hit = False
        for plane in self.world:
            for row in plane:
                for v in row:
                    if v > max_h:
                        max_h = v
                    total += v
                    if v > 0:
                        pop += 1
                    if v >= self.threshold:
                        hit = True
        n = self.x * self.y * self.z
        return GenerateStats(
            threshold_hit=hit,
            max_height=max_h,
            mean_height=total / n if n else 0.0,
            population=pop,
        )

    # --------------------------------------------------------------- smoothing
    def randomise(self, max_offset: int = 1, iterations: int = 1,
                  clamp: bool = True, simultaneous: bool = False) -> None:
        """Smooth using 6-connected neighbor min/max.

        Args:
            max_offset:    spread around the neighbor range
            iterations:    number of passes
            clamp:         clamp lower bound at 0 (prevents negative heights)
            simultaneous:  compute a fresh buffer per pass (unbiased); the
                           original in-place behavior is directional
        """
        if max_offset < 0:
            raise ValueError("max_offset must be >= 0")
        for _ in range(iterations):
            buffer = (
                [[[0] * self.z for _ in range(self.y)] for _ in range(self.x)]
                if simultaneous else None
            )
            for i in range(1, self.x - 1):
                for j in range(1, self.y - 1):
                    for k in range(1, self.z - 1):
                        nbrs = list(self._six_neighbors(i, j, k))
                        lo = min(nbrs) - max_offset
                        hi = max(nbrs) + max_offset
                        if clamp and lo < 0:
                            lo = 0
                        new_val = self.rng.randint(lo, hi)
                        if simultaneous:
                            buffer[i][j][k] = new_val
                        else:
                            self.world[i][j][k] = new_val
            if simultaneous:
                self.world = buffer

    # --------------------------------------------------------------- rendering
    def render_slice(self, j: int) -> str:
        lines = [f"--- slice j={j} ---"]
        for i in range(self.x):
            row = "".join(height_char(self.world[i][j][k]) for k in range(self.z))
            lines.append(f"i={i:3d}  {row}")
        return "\n".join(lines)

    def render_all_slices(self, axis: str = "j") -> str:
        axis = axis.lower()
        blocks: list[str] = []
        if axis == "j":
            for j in range(self.y):
                blocks.append(self.render_slice(j))
        elif axis == "i":
            for i in range(self.x):
                lines = [f"--- slice i={i} ---"]
                for j in range(self.y):
                    row = "".join(height_char(self.world[i][j][k]) for k in range(self.z))
                    lines.append(f"j={j:3d}  {row}")
                blocks.append("\n".join(lines))
        elif axis == "k":
            for k in range(self.z):
                lines = [f"--- slice k={k} ---"]
                for i in range(self.x):
                    row = "".join(height_char(self.world[i][j][k]) for j in range(self.y))
                    lines.append(f"i={i:3d}  {row}")
                blocks.append("\n".join(lines))
        else:
            raise ValueError(f"Unknown axis: {axis!r}")
        return "\n\n".join(blocks)

    def print_world(self) -> None:
        """Legacy: print every row as a Python list."""
        for i in range(self.x):
            for j in range(self.y):
                print(self.world[i][j])

    def print_map(self, axis: str = "j") -> None:
        print(self.render_all_slices(axis))

    # ---------------------------------------------------------------------- IO
    def save(self, path: str | Path) -> None:
        data = {
            "dimensions": [self.x, self.y, self.z],
            "threshold": self.threshold,
            "world": self.world,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path) -> "WorldMap":
        data = json.loads(Path(path).read_text())
        x, y, z = data["dimensions"]
        w = cls(x, y, z, threshold=data.get("threshold", cls.DEFAULT_THRESHOLD))
        w.world = data["world"]
        return w


# --------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="3D probabilistic world generator")
    p.add_argument("-x", type=int, default=11)
    p.add_argument("-y", type=int, default=11)
    p.add_argument("-z", type=int, default=11)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--threshold", type=int, default=WorldMap.DEFAULT_THRESHOLD)
    p.add_argument("--randomise", type=int, metavar="N", default=None,
                   help="run N smoothing passes after generation")
    p.add_argument("--randomise-offset", type=int, default=1)
    p.add_argument("--simultaneous", action="store_true",
                   help="unbiased (buffered) smoothing instead of in-place")
    p.add_argument("--axis", choices=("i", "j", "k"), default="j",
                   help="which axis to slice for rendering")
    p.add_argument("--print-rows", action="store_true",
                   help="use the legacy print_world output")
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--load", type=str, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.load:
        w = WorldMap.load(args.load)
        print(f"Loaded world from {args.load}")
    else:
        w = WorldMap(args.x, args.y, args.z, seed=args.seed, threshold=args.threshold)
        stats = w.generate()
        print(f"Generated {args.x}x{args.y}x{args.z} "
              f"(threshold_hit={stats.threshold_hit}, "
              f"max={stats.max_height}, mean={stats.mean_height:.2f}, "
              f"population={stats.population})")
        if args.randomise is not None:
            w.randomise(max_offset=args.randomise_offset,
                        iterations=args.randomise,
                        simultaneous=args.simultaneous)
            print(f"Smoothed x{args.randomise} "
                  f"(simultaneous={args.simultaneous})")

    if args.print_rows:
        w.print_world()
    else:
        w.print_map(axis=args.axis)

    if args.save:
        w.save(args.save)
        print(f"Saved to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())