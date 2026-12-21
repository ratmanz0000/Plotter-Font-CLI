"""Polyline simplify + smooth (RDP, Chaikin, colinear, min-seg)."""

from __future__ import annotations

from math import acos, degrees, hypot

Point = tuple[float, float]


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _dist_point_seg(p: Point, a: Point, b: Point) -> float:
    x, y = p
    x1, y1 = a
    x2, y2 = b
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 0:
        return hypot(x - x1, y - y1)
    t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length_sq))
    return hypot(x - (x1 + t * dx), y - (y1 + t * dy))


def rdp(points: list[Point], tolerance: float = 1.5) -> list[Point]:
    if len(points) < 3:
        return list(points)
    start, end = points[0], points[-1]
    dmax, idx = 0.0, 0
    for i in range(1, len(points) - 1):
        d = _dist_point_seg(points[i], start, end)
        if d > dmax:
            dmax, idx = d, i
    if dmax > tolerance:
        left = rdp(points[: idx + 1], tolerance)
        right = rdp(points[idx:], tolerance)
        return left[:-1] + right
    return [start, end]


def chaikin(points: list[Point], iterations: int = 1, closed: bool = False) -> list[Point]:
    """Chaikin corner-cutting. Ends of open path preserved."""
    if iterations <= 0 or len(points) < 3:
        return list(points)
    pts = list(points)
    if closed and pts[0] == pts[-1]:
        if len(pts) < 4:
            return pts
        pts.pop()
    for _ in range(iterations):
        if len(pts) < 3:
            break
        if closed and len(pts) >= 3:
            nxt: list[Point] = []
            n = len(pts)
            for i in range(n):
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
                nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
            pts = nxt
        else:
            nxt = [pts[0]]
            for i in range(len(pts) - 1):
                p0, p1 = pts[i], pts[i + 1]
                q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
                r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
                nxt.append(q)
                nxt.append(r)
            nxt.append(pts[-1])
            pts = nxt
    if closed:
        pts.append(pts[0])
    return pts


def moving_average(points: list[Point], window: int = 3) -> list[Point]:
    if window < 3 or len(points) < window:
        return list(points)
    w = window if window % 2 == 1 else window + 1
    half = w // 2
    out: list[Point] = [points[0]]
    n = len(points)
    for i in range(1, n - 1):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        xs = [points[j][0] for j in range(lo, hi)]
        ys = [points[j][1] for j in range(lo, hi)]
        out.append((sum(xs) / len(xs), sum(ys) / len(ys)))
    out.append(points[-1])
    return out


def prune_spikes(points: list[Point], min_seg: float = 1.2, sharp_cos: float = -0.2) -> list[Point]:
    """
    Убрать только короткие складки (spikes скелета): вершина с острым углом,
    у которой ХОТЯ БЫ ОДИН соседний сегмент короткий.
    Длинные пики (вершина M, дно O) — это буква, не мусор: не трогаем.
    """
    if len(points) < 4:
        return list(points)
    out = [points[0]]
    i = 1
    while i < len(points) - 1:
        p0, p1, p2 = out[-1], points[i], points[i + 1]
        d01 = _dist(p0, p1)
        d12 = _dist(p1, p2)
        ax, ay = p1[0] - p0[0], p1[1] - p0[1]
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        la, lb = hypot(ax, ay), hypot(bx, by)
        if la > 1e-9 and lb > 1e-9:
            c = (ax * bx + ay * by) / (la * lb)
            # складка только если острый угол И короткое плечо
            if c < sharp_cos and (d01 < min_seg or d12 < min_seg):
                i += 1
                continue
        out.append(p1)
        i += 1
    out.append(points[-1])
    return out


def remove_short_folds(points: list[Point], arm_max: float = 0.4, fold_cos: float = -0.3) -> list[Point]:
    """
    Убрать короткие «туда-обратно» (backtrack/шпора): вершина с резким
    разворотом, у которой ОБА плеча короткие (< arm_max). Длинные плечи
    (пики М/О, стенки, петли) не трогаем — это форма буквы.
    """
    if len(points) < 3:
        return list(points)
    pts = list(points)
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        out = [pts[0]]
        i = 1
        while i < len(pts) - 1:
            p0, p1, p2 = out[-1], pts[i], pts[i + 1]
            d01 = _dist(p0, p1)
            d12 = _dist(p1, p2)
            if 1e-9 < d01 < arm_max and 1e-9 < d12 < arm_max:
                ax, ay = p1[0] - p0[0], p1[1] - p0[1]
                bx, by = p2[0] - p1[0], p2[1] - p1[1]
                c = (ax * bx + ay * by) / (d01 * d12)
                if c < fold_cos:
                    changed = True
                    i += 1
                    continue
            out.append(p1)
            i += 1
        out.append(pts[-1])
        pts = out
    return pts if len(pts) >= 2 else list(points)[:2]


def remove_hairpins(points: list[Point], max_cos: float = -0.35) -> list[Point]:
    """Убрать вершины с почти разворотным углом (дёрг после simplify)."""
    if len(points) < 3:
        return list(points)
    changed = True
    pts = list(points)
    while changed and len(pts) >= 3:
        changed = False
        out = [pts[0]]
        i = 1
        while i < len(pts) - 1:
            p0, p1, p2 = out[-1], pts[i], pts[i + 1]
            ax, ay = p1[0] - p0[0], p1[1] - p0[1]
            bx, by = p2[0] - p1[0], p2[1] - p1[1]
            la, lb = hypot(ax, ay), hypot(bx, by)
            if la > 1e-9 and lb > 1e-9:
                c = (ax * bx + ay * by) / (la * lb)
                if c <= max_cos:
                    changed = True
                    i += 1
                    continue
            out.append(p1)
            i += 1
        out.append(pts[-1])
        pts = out
    return pts if len(pts) >= 2 else list(points)[:2]


def is_nearly_closed(points: list[Point], eps: float = 2.5) -> bool:
    if len(points) < 4:
        return False
    return _dist(points[0], points[-1]) <= eps


def merge_colinear(points: list[Point], max_deg: float = 10.0) -> list[Point]:
    """Drop interior points almost on a straight line."""
    if len(points) < 3:
        return list(points)
    out = [points[0]]
    for i in range(1, len(points) - 1):
        p0, p1, p2 = out[-1], points[i], points[i + 1]
        ax, ay = p1[0] - p0[0], p1[1] - p0[1]
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        la, lb = hypot(ax, ay), hypot(bx, by)
        if la < 1e-12 or lb < 1e-12:
            continue
        c = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
        ang = degrees(acos(c))
        if ang <= max_deg:
            continue  # skip p1
        out.append(p1)
    out.append(points[-1])
    return out


def merge_min_seg(points: list[Point], min_len: float) -> list[Point]:
    """Merge vertices closer than min_len (keep ends)."""
    if len(points) < 3 or min_len <= 0:
        return list(points)
    out = [points[0]]
    for p in points[1:-1]:
        if _dist(out[-1], p) >= min_len:
            out.append(p)
    if _dist(out[-1], points[-1]) < 1e-12 and len(out) > 1:
        out[-1] = points[-1]
    else:
        out.append(points[-1])
    # if last segment too short after - drop penultimate interior
    if len(out) >= 3 and _dist(out[-2], out[-1]) < min_len * 0.5:
        out = out[:-2] + [out[-1]]
    return out if len(out) >= 2 else list(points)[:2]


def cap_points(points: list[Point], max_n: int = 18) -> list[Point]:
    """Hard cap vertex count via progressive RDP."""
    if max_n < 2 or len(points) <= max_n:
        return list(points)
    tol = 0.5
    pts = list(points)
    for _ in range(24):
        pts = rdp(points, tol)
        if len(pts) <= max_n:
            return pts
        tol *= 1.35
    if len(points) <= max_n:
        return list(points)
    step = (len(points) - 1) / (max_n - 1)
    out = [points[int(round(i * step))] for i in range(max_n)]
    out[0], out[-1] = points[0], points[-1]
    return out


def laplacian_smooth(
    points: list[Point],
    *,
    iterations: int = 2,
    lam: float = 0.4,
) -> list[Point]:
    """
    Сглаживание углов (концы фиксированы) — убирает «дёрг» скелета/RDP.
    lam 0.25–0.5: больше = мягче.
    Экстремумы bbox (края буквы) НЕ двигаем — иначе кривые сжимаются (C/O).
    """
    if iterations <= 0 or len(points) < 3:
        return list(points)
    pts = list(points)

    def _extreme_ids(p: list[Point]) -> set:
        xs = [q[0] for q in p]
        ys = [q[1] for q in p]
        ids = set()
        for i, q in enumerate(p):
            if q[0] in (min(xs), max(xs)) or q[1] in (min(ys), max(ys)):
                ids.add(i)
        return ids

    for _ in range(iterations):
        keep = _extreme_ids(pts)
        nxt = [pts[0]]
        for i in range(1, len(pts) - 1):
            if i in keep:
                nxt.append(pts[i])
                continue
            mx = 0.5 * (pts[i - 1][0] + pts[i + 1][0])
            my = 0.5 * (pts[i - 1][1] + pts[i + 1][1])
            nxt.append((pts[i][0] + lam * (mx - pts[i][0]), pts[i][1] + lam * (my - pts[i][1])))
        nxt.append(pts[-1])
        pts = nxt
    return pts


def smooth_polyline(
    points: list[Point],
    *,
    chaikin_iters: int = 0,
    avg_window: int = 0,
    prune: bool = True,
    rdp_tol: float = 3.0,
    colinear_deg: float = 10.0,
    min_seg: float = 1.5,
    max_pts: int = 18,
    laplace_iters: int = 0,
) -> list[Point]:
    """
    Плавные кривые для плоттера:
      prune → MA (jitter) → мягкий RDP → chaikin (сглаживание углов, ×4 точек)
      → thin RDP (прореживаем только прямые) → laplacian → colinear(прямые)
      → min_seg → cap (страховка).
    Кривые сохраняют высокую плотность точек, прямые — 2 точки.
    """
    pts = list(points)
    if len(pts) < 2:
        return pts
    closed = is_nearly_closed(pts)
    if prune:
        pts = prune_spikes(pts, min_seg=max(1.0, min_seg * 0.7))
    # убрать пиксельный джиттер до векторизации
    if avg_window and avg_window >= 3 and len(pts) >= avg_window:
        pts = moving_average(pts, window=avg_window)
    # мягкое упрощение перед сглаживанием
    mild = max(rdp_tol * 0.5, 1.0) if rdp_tol > 0 else 0.0
    if mild > 0 and len(pts) >= 3:
        pts = rdp(pts, mild)
    # сглаживание углов — даёт плотные точки на кривых
    if chaikin_iters > 0 and len(pts) >= 3:
        pts = chaikin(pts, iterations=min(int(chaikin_iters), 2), closed=closed)
    # проредить: малая толерантность = снимаем только избыток на прямых
    if rdp_tol > 0 and len(pts) >= 3:
        pts = rdp(pts, max(0.9, rdp_tol * 0.3))
    if laplace_iters > 0 and len(pts) >= 3:
        pts = laplacian_smooth(pts, iterations=int(laplace_iters), lam=0.3)
    # colinear только для почти-прямых участков (не трогает кривые)
    if colinear_deg > 0:
        pts = merge_colinear(pts, max_deg=colinear_deg)
    if min_seg > 0:
        pts = merge_min_seg(pts, min_seg)
    # страховочный cap (не должен срабатывать на нормальных глифах)
    if max_pts and max_pts >= 2 and len(pts) > max_pts:
        pts = cap_points(pts, max_n=max_pts)
    if len(pts) < 2:
        return list(points)
    # A tiny closed loop can collapse to a zero-length line during RDP.
    if len(points) >= 4 and points[0] == points[-1] and len(pts) < 4:
        return list(points)
    return pts
