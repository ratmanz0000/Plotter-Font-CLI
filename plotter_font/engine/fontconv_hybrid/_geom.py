"""Shared 2D geometry helpers for the hybrid engine.

Kept dependency-free so arcs / centerline / routing can share one
implementation instead of maintaining near-identical copies.
"""

from __future__ import annotations

from math import hypot
from collections.abc import Sequence

Point = tuple[float, float]


class PixelTransformer:
    """Maps source-image pixel coordinates (y-down, origin top-left) to the
    millimetre space used by LFF (y-up). Single place for the invariant
    ``mm = (x*scale, (height - y)*scale)`` so the flip is never repeated or
    inverted by hand across pipeline stages.
    """

    __slots__ = ("scale", "height")

    def __init__(self, scale: float, height: float):
        self.scale = scale
        self.height = height

    def to_mm(self, point: Point) -> Point:
        x, y = point
        return (x * self.scale, (self.height - y) * self.scale)

    def to_mm_many(self, points: Sequence[Point]) -> list[Point]:
        return [self.to_mm(p) for p in points]


def dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def point_seg_dist(p: Point, a: Point, b: Point) -> float:
    """Distance from point ``p`` to the segment ``a-b`` (clamped projection)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def dedupe(points: Sequence[Point], min_distance: float = 1e-6) -> list[Point]:
    """Drop consecutive points closer than ``min_distance`` (first kept)."""
    out: list[Point] = []
    for point in points:
        if not out or dist(point, out[-1]) >= min_distance:
            out.append(point)
    return out


def unit(dx: float, dy: float, fallback: Point = (1.0, 0.0)) -> Point:
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else fallback


def path_len(points: Sequence[Point]) -> float:
    return sum(dist(a, b) for a, b in zip(points, points[1:]))
