"""Small polygon cleanup layer for TTF/CFF outlines.

This is the useful, low-risk part of Clipper-style preprocessing. Boolean
clipping is deliberately not implemented here: the rasterizer already applies
the font fill rule, while this module makes its input deterministic.
"""

from __future__ import annotations

from math import hypot
from collections.abc import Sequence

Point = tuple[float, float]
Contour = list[Point]


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def signed_area(path: Sequence[Point]) -> float:
    if len(path) < 3:
        return 0.0
    return 0.5 * sum(
        path[i][0] * path[(i + 1) % len(path)][1]
        - path[(i + 1) % len(path)][0] * path[i][1]
        for i in range(len(path))
    )


def _bbox(path: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    return min(xs), min(ys), max(xs), max(ys)


def clean_closed_contour(path: Sequence[Point], epsilon: float = 0.01) -> Contour:
    """Remove duplicate, tiny and collinear vertices from a closed contour."""
    if not path:
        return []
    eps = max(float(epsilon), 1e-9)
    pts: Contour = []
    for point in path:
        p = (float(point[0]), float(point[1]))
        if not pts or hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > eps:
            pts.append(p)
    if len(pts) > 1 and hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= eps:
        pts.pop()
    if len(pts) < 3:
        return []

    changed = True
    while changed and len(pts) >= 3:
        changed = False
        out: Contour = []
        n = len(pts)
        for i, point in enumerate(pts):
            prev = pts[i - 1]
            nxt = pts[(i + 1) % n]
            if hypot(point[0] - prev[0], point[1] - prev[1]) <= eps:
                changed = True
                continue
            if hypot(nxt[0] - point[0], nxt[1] - point[1]) <= eps:
                changed = True
                continue
            ab = (point[0] - prev[0], point[1] - prev[1])
            bc = (nxt[0] - point[0], nxt[1] - point[1])
            scale = max(hypot(*ab) * hypot(*bc), 1.0)
            if abs(_cross(prev, point, nxt)) <= eps * scale and ab[0] * bc[0] + ab[1] * bc[1] >= -eps:
                changed = True
                continue
            out.append(point)
        pts = out
    if len(pts) < 3 or abs(signed_area(pts)) <= eps * eps:
        return []
    return pts


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> int:
    """Return -1 outside, 0 on edge, 1 inside."""
    inside = False
    x, y = point
    n = len(polygon)
    if n < 3:
        return -1
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % n]
        if abs(_cross(a, b, point)) <= 1e-9:
            if min(a[0], b[0]) - 1e-9 <= x <= max(a[0], b[0]) + 1e-9 and min(a[1], b[1]) - 1e-9 <= y <= max(a[1], b[1]) + 1e-9:
                return 0
        if (a[1] > y) != (b[1] > y):
            at_x = (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
            if x < at_x:
                inside = not inside
    return 1 if inside else -1


def normalize_contours(
    contours: Sequence[Sequence[Point]],
    *,
    epsilon: float = 0.01,
    fill_rule: str = "nonzero",
) -> list[Contour]:
    """Clean contours and orient them according to their nesting depth.

    Even-odd rasterization only needs clean paths. For non-zero outlines,
    nesting orientation is made explicit: outer contours are CCW and holes CW.
    """
    cleaned = [clean_closed_contour(c, epsilon) for c in contours]
    cleaned = [c for c in cleaned if c]
    if not cleaned:
        return []
    areas = [abs(signed_area(c)) for c in cleaned]
    parents: list[int | None] = [None] * len(cleaned)
    for i, contour in enumerate(cleaned):
        probe = contour[0]
        best: tuple[float, int] | None = None
        for j, candidate in enumerate(cleaned):
            if i == j or areas[j] <= areas[i]:
                continue
            bx0, by0, bx1, by1 = _bbox(candidate)
            if not (bx0 <= probe[0] <= bx1 and by0 <= probe[1] <= by1):
                continue
            if point_in_polygon(probe, candidate) == 1:
                item = (areas[j], j)
                if best is None or item[0] < best[0]:
                    best = item
        parents[i] = best[1] if best else None

    for i, contour in enumerate(cleaned):
        depth = 0
        parent = parents[i]
        while parent is not None:
            depth += 1
            parent = parents[parent]
        want_ccw = depth % 2 == 0
        is_ccw = signed_area(contour) > 0
        if (fill_rule.lower() == "nonzero") and is_ccw != want_ccw:
            contour.reverse()
    return cleaned
