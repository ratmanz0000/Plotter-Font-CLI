"""Векторизация полилиний: отрезки + круговые дуги.

Полилайн -> последовательность примитивов ("L" / "A") жадным фитом:
самый длинный спан, укладывающийся в допуск отклонения tol. Затем
пересэмплинг: прямые - 2 точки, дуги - равномерный шаг по sagitta.
Итог: гладкие дуги без джиттера скелета, прямые остаются прямыми.

Защиты от известных артефактов:
  * дуга проверяется на монотонность углов (без петель/разворотов);
  * дуга > pi требует >= 5 точек (иначе «длинная сторона» на складке);
  * длина дуги <= 1.3 * длина спана (складка/разворот отбрасывается).
"""

from __future__ import annotations

from math import acos, atan2, cos, degrees, hypot, pi, radians, sin
from collections.abc import Sequence

from ._geom import dist, point_seg_dist

Point = tuple[float, float]
# ("L", p0, p1) | ("A", (cx, cy), r, a0, sweep, p0, p1)
Primitive = tuple


def _dist(a: Point, b: Point) -> float:
    return dist(a, b)


def _point_line_dist(p: Point, a: Point, b: Point) -> float:
    return point_seg_dist(p, a, b)


def _solve_3x3(matrix: list[list[float]], vector: list[float]) -> tuple[float, float, float] | None:
    """Small Gaussian elimination helper, avoiding a numerical dependency."""
    rows = [matrix[i][:] + [vector[i]] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-10:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [value / divisor for value in rows[column]]
        for row in range(3):
            if row == column:
                continue
            factor = rows[row][column]
            if abs(factor) > 1e-15:
                rows[row] = [
                    rows[row][j] - factor * rows[column][j]
                    for j in range(4)
                ]
    return rows[0][3], rows[1][3], rows[2][3]


def _circle_fit_from_sums(sums: Sequence[float]) -> tuple[float, float, float] | None:
    """Least-squares circle fit from precomputed span sums.

    ``sums`` follows the same order as ``_circle_fit``: index 0..8 =
    sum(x²), sum(xy), sum(x), sum(y²), sum(y), n, sum(xq), sum(yq), sum(q).
    """
    solution = _solve_3x3(
        [
            [sums[0], sums[1], sums[2]],
            [sums[1], sums[3], sums[4]],
            [sums[2], sums[4], sums[5]],
        ],
        [sums[6], sums[7], sums[8]],
    )
    if solution is None:
        return None
    twice_cx, twice_cy, constant = solution
    cx, cy = twice_cx / 2.0, twice_cy / 2.0
    radius2 = cx * cx + cy * cy + constant
    if radius2 <= 1e-12:
        return None
    radius = radius2 ** 0.5
    if radius < 1e-6 or radius > 1e5:
        return None
    return cx, cy, radius


def _circle_fit(pts: Sequence[Point]) -> tuple[float, float, float] | None:
    """Least-squares circle fit over the complete candidate span."""
    if len(pts) < 3:
        return None
    # x² + y² = 2*cx*x + 2*cy*y + c
    sums = [0.0] * 9
    for x, y in pts:
        q = x * x + y * y
        sums[0] += x * x
        sums[1] += x * y
        sums[2] += x
        sums[3] += y * y
        sums[4] += y
        sums[5] += 1.0
        sums[6] += x * q
        sums[7] += y * q
        sums[8] += q
    return _circle_fit_from_sums(sums)


def _ang(cx: float, cy: float, p: Point) -> float:
    return atan2(p[1] - cy, p[0] - cx)


def _sweep(a0: float, a1: float, am: float) -> float:
    """Знаковый разворот a0->a1, проходящий через am."""
    tau = 2.0 * pi
    d = (a1 - a0) % tau
    m = (am - a0) % tau
    return d if m <= d else d - tau


def _monotonic(cx: float, cy: float, seg: list[Point], sweep: float) -> bool:
    """Углы точек идут монотонно от 0 к sweep (без петель/разворотов)."""
    tau = 2.0 * pi
    a0 = _ang(cx, cy, seg[0])
    prev = 0.0
    eps = 1e-6
    for p in seg[1:]:
        t = (_ang(cx, cy, p) - a0) % tau
        if sweep < 0:
            t -= tau
        if sweep >= 0:
            if t < prev - eps or t > sweep + eps:
                return False
        else:
            if t > prev + eps or t < sweep - eps:
                return False
        prev = t
    return True


def _turn_angles(points: Sequence[Point]) -> list[float]:
    """Signed local heading changes, in degrees."""
    turns: list[float] = []
    for a, b, c in zip(points, points[1:], points[2:]):
        abx, aby = b[0] - a[0], b[1] - a[1]
        bcx, bcy = c[0] - b[0], c[1] - b[1]
        if hypot(abx, aby) < 1e-9 or hypot(bcx, bcy) < 1e-9:
            continue
        cross = abx * bcy - aby * bcx
        dot = abx * bcx + aby * bcy
        turns.append(degrees(atan2(cross, dot)))
    return turns


def _has_corner(points: Sequence[Point], max_turn_deg: float) -> bool:
    turns = _turn_angles(points)
    if len(turns) < 2:
        return False
    for index, turn in enumerate(turns):
        if abs(turn) <= max_turn_deg:
            continue
        neighbors = []
        if index:
            neighbors.append(turns[index - 1])
        if index + 1 < len(turns):
            neighbors.append(turns[index + 1])
        # A smooth, sparsely sampled arc can have every local turn above the
        # threshold. Treat it as a curve; reject isolated spikes and sign
        # changes, which are the actual polyline corners.
        if not neighbors:
            return True
        if any(turn * neighbor < 0 for neighbor in neighbors if abs(neighbor) >= 0.5):
            return True
        if all(abs(turn) > abs(neighbor) * 1.8 for neighbor in neighbors if abs(neighbor) >= 0.5):
            return True
    return False


def _curve_is_consistent(
    points: Sequence[Point],
    *,
    max_turn_ratio: float = 3.5,
    min_turn_ratio: float = 0.2,
) -> bool:
    """Reject a circle that merely explains one sharp corner."""
    turns = [turn for turn in _turn_angles(points) if abs(turn) >= 0.5]
    if len(turns) < 2:
        return False
    signs = {1 if turn > 0 else -1 for turn in turns}
    if len(signs) != 1:
        return False
    magnitudes = sorted(abs(turn) for turn in turns)
    median = magnitudes[len(magnitudes) // 2]
    if median <= 1e-9:
        return False
    return (
        magnitudes[-1] / median <= max_turn_ratio
        and magnitudes[0] / median >= min_turn_ratio
    )


def _try_fit(
    seg: list[Point],
    tol: float,
    *,
    min_arc_points: int = 5,
    max_corner_turn_deg: float = 18.0,
    line_bias: float = 1.4,
    span_sums: Sequence[float] | None = None,
) -> Primitive | None:
    a, b = seg[0], seg[-1]
    if len(seg) == 2:
        return ("L", a, b)
    dev_line = max(_point_line_dist(p, a, b) for p in seg[1:-1])
    # Prefer a straight segment when pixel noise is the only deviation.
    if dev_line <= tol * line_bias:
        return ("L", a, b)
    # A real corner must terminate the current primitive. Never explain it
    # with a circle spanning across the corner.
    if _has_corner(seg, max_corner_turn_deg):
        return None
    if len(seg) < min_arc_points:
        return None
    c = (
        _circle_fit_from_sums(span_sums)
        if span_sums is not None
        else _circle_fit(seg)
    )
    if c is None:
        return None
    cx, cy, r = c
    a0 = _ang(cx, cy, a)
    a1 = _ang(cx, cy, b)
    am = _ang(cx, cy, seg[len(seg) // 2])
    sweep = _sweep(a0, a1, am)
    if abs(sweep) > 2.0 * pi - 1e-3:
        sweep = 2.0 * pi if sweep > 0 else -2.0 * pi
    if abs(sweep) < 1e-3:
        return None
    if not _curve_is_consistent(seg):
        return None
    if abs(sweep) < radians(12.0):
        return None
    # Полуокружность и больше требуют нескольких контрольных точек.
    if abs(sweep) > pi and len(seg) < 5:
        return None
    if not _monotonic(cx, cy, seg, sweep):
        return None
    deviations = [abs(hypot(p[0] - cx, p[1] - cy) - r) for p in seg]
    dev_arc = max(deviations)
    mean_dev = sum(deviations) / len(deviations)
    if dev_arc > tol or mean_dev > tol * 0.55:
        return None
    # An arc must be materially better than a line. This prevents a gently
    # bent or angled stroke from becoming a sequence of circular fragments.
    if dev_arc > dev_line * 0.65:
        return None
    # Дуга - сглаживание спана, а не новый путь: длина ~ длина спана.
    # Иначе (складка/разворот) отбрасываем.
    span_len = sum(_dist(seg[k], seg[k + 1]) for k in range(len(seg) - 1))
    if abs(sweep) * r > span_len * 1.3 + 2.0 * tol:
        return None
    # Keep the original graph samples at primitive boundaries.  The fitted
    # circle is allowed to move by ``tol`` in its interior, but neighbouring
    # primitives must still share the exact same node.
    return ("A", (cx, cy), r, a0, sweep, a, b)


def fit_line_arcs(
    pts: list[Point],
    tol: float,
    *,
    min_arc_points: int = 5,
    max_corner_turn_deg: float = 18.0,
) -> list[Primitive]:
    """Greedy line/arc fit with conservative corner protection."""
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        return [("L", pts[0], pts[1])]
    # Prefix sums of circle-fit statistics: looking up the sums of any span
    # [i..j] is O(1), so extending a candidate does not rescan the whole span
    # to re-fit the circle on every step.
    prefix: list[Sequence[float]] = []
    acc = [0.0] * 9
    prefix.append(tuple(acc))
    for x, y in pts:
        q = x * x + y * y
        acc = [
            acc[0] + x * x,
            acc[1] + x * y,
            acc[2] + x,
            acc[3] + y * y,
            acc[4] + y,
            acc[5] + 1.0,
            acc[6] + x * q,
            acc[7] + y * q,
            acc[8] + q,
        ]
        prefix.append(tuple(acc))

    def _span_sums(i: int, j: int) -> list[float]:
        hi, lo = prefix[j + 1], prefix[i]
        return [hi[m] - lo[m] for m in range(9)]

    prims: list[Primitive] = []
    i = 0
    while i < n - 1:
        best_j = i + 1
        best_prim: Primitive = ("L", pts[i], pts[i + 1])
        j = i + 2
        while j < n:
            candidate = pts[i:j + 1]
            prim = _try_fit(
                candidate,
                tol,
                min_arc_points=min_arc_points,
                max_corner_turn_deg=max_corner_turn_deg,
                span_sums=_span_sums(i, j),
            )
            if prim is None:
                # A short prefix cannot form an arc yet. Keep extending it
                # unless it already contains a recognizable corner.
                if len(candidate) < min_arc_points and not _has_corner(
                    candidate, max_corner_turn_deg
                ):
                    j += 1
                    continue
                break
            best_j = j
            best_prim = prim
            j += 1
        prims.append(best_prim)
        i = best_j
    return prims


def _step_angle(r: float, sagitta: float) -> float:
    if r <= 0 or sagitta <= 0:
        return pi / 4.0
    x = 1.0 - sagitta / r
    if x <= -1.0:
        return pi / 2.0
    return max(2.0 * acos(x), 0.05)


def resample_primitives(
    prims: list[Primitive],
    sagitta: float,
    min_arc_steps: int = 4,
) -> list[Point]:
    """Примитивы -> полилайн: прямые 2 точки, дуги - шаг по sagitta."""
    pts: list[Point] = []
    for prim in prims:
        if prim[0] == "L":
            if not pts:
                pts.append(prim[1])
            pts.append(prim[2])
            continue
        _, (cx, cy), r, a0, sweep, *endpoints = prim
        if endpoints:
            start, end = endpoints
        else:
            # Accept the compact form for callers constructing primitives
            # directly (the fitted path itself always carries endpoints).
            start = (cx + r * cos(a0), cy + r * sin(a0))
            end_angle = a0 + sweep
            end = (cx + r * cos(end_angle), cy + r * sin(end_angle))
        if not pts:
            pts.append(start)
        steps = max(2, int(abs(sweep) / _step_angle(r, sagitta)) + 1)
        steps = max(steps, min_arc_steps if abs(sweep) > pi else min_arc_steps // 2)
        for k in range(1, steps):
            a = a0 + sweep * k / steps
            pts.append((cx + r * cos(a), cy + r * sin(a)))
        # Do not leave a fitted endpoint behind.  This is important when the
        # next primitive starts at the same graph node.
        pts.append(end)
    return pts


def smooth_by_arcs(
    pts: list[Point],
    *,
    tol: float,
    sagitta: float,
    min_arc_points: int = 5,
    max_corner_turn_deg: float = 18.0,
) -> list[Point]:
    """Полилайн -> гладкий полилайн через фит дуг/прямых.

    Концы сохраняются. Если фит деградировал - вернуть исходные точки.
    """
    if len(pts) < 3:
        return list(pts)
    closed = _dist(pts[0], pts[-1]) <= max(tol, 1e-3)

    # A complete ring has no natural end point.  The greedy open-span fitter
    # sees the duplicated first point as a sharp turn and consequently leaves
    # a circular skeleton as many short lines.  Fit the complete contour first
    # and only accept it when every point is close to the same circle.
    if closed and len(pts) >= max(6, min_arc_points + 1):
        ring = pts[:-1]
        circle = _circle_fit(ring)
        if circle is not None:
            cx, cy, radius = circle
            deviations = [abs(hypot(x - cx, y - cy) - radius) for x, y in ring]
            if max(deviations, default=float("inf")) <= tol:
                area = sum(
                    a[0] * b[1] - b[0] * a[1]
                    for a, b in zip(ring, ring[1:] + ring[:1])
                )
                sweep = 2.0 * pi if area >= 0.0 else -2.0 * pi
                a0 = _ang(cx, cy, pts[0])
                out = resample_primitives(
                    [("A", (cx, cy), radius, a0, sweep, pts[0], pts[0])], sagitta
                )
                if len(out) >= 3:
                    out[0] = pts[0]
                    out[-1] = pts[0]
                    return out

    prims = fit_line_arcs(
        pts,
        tol,
        min_arc_points=min_arc_points,
        max_corner_turn_deg=max_corner_turn_deg,
    )
    out = resample_primitives(prims, sagitta)
    if len(out) < 2:
        return list(pts)
    out[0] = pts[0]
    out[-1] = pts[-1]
    if closed:
        out[-1] = out[0]
    return out


def vectorize_strokes(
    strokes: Sequence[Sequence[Point]],
    *,
    tol: float,
    sagitta: float,
    min_arc_points: int = 5,
    max_corner_turn_deg: float = 18.0,
) -> list[list[Point]]:
    """Convert traced skeleton strokes to line/arc-resampled polylines.

    The function intentionally keeps stroke boundaries and endpoints.  A
    caller can therefore use it on graph edges without introducing a bridge
    between neighbouring branches.  Closed strokes that are circular become
    one sampled ring; all other strokes use the conservative line/arc fitter.
    """
    return [
        smooth_by_arcs(
            list(stroke),
            tol=tol,
            sagitta=sagitta,
            min_arc_points=min_arc_points,
            max_corner_turn_deg=max_corner_turn_deg,
        )
        for stroke in strokes
        if len(stroke) >= 2
    ]
