"""Центральная линия: облако точек (сканлайн) + наложение на скелет + разрывы.

Скелет даёт ТОПОЛОГИЮ (как линии соединяются), облако точек сканлайн-середин
даёт ГЕОМЕТРИЮ (точные позиции медиальной оси). Здесь: построение облака,
уточнение (снап) точек скелета к облаку и закрытие разрывов точкой облака.
"""

from __future__ import annotations

from math import acos, degrees, hypot
from collections.abc import Callable, Sequence

from ._geom import dedupe, dist, point_seg_dist

Point = tuple[float, float]
Stroke = list[Point]


def _d(a: Point, b: Point) -> float:
    return dist(a, b)


# ---------------------------------------------------------------------------
# Облако точек: середины залитых прогонов по строкам и столбцам.
# Пары пересечений (1-2, 3-4 ...) обрабатываются автоматически: каждый
# прогон между двумя пересечениями контура даёт свою середину, поэтому
# дырки («о», «в», «е») не ломают облако.
# ---------------------------------------------------------------------------
def build_point_cloud(binary: Sequence[Sequence[object]]) -> list[Point]:
    """Середины залитых прогонов: по строкам (верт. штрихи) и столбцам (гориз.)."""
    h = len(binary)
    if not h:
        return []
    w = len(binary[0])
    if not w:
        return []
    cloud: list[Point] = []
    # Горизонтальные прогоны (строка за строкой) -> центр вертикальных штрихов.
    for y in range(h):
        row = binary[y]
        x = 0
        while x < w:
            if row[x]:
                x0 = x
                while x < w and row[x]:
                    x += 1
                cloud.append(((x0 + x - 1) / 2.0, float(y)))
            else:
                x += 1
    # Вертикальные прогоны (столбец за столбцом) -> центр горизонтальных штрихов.
    for x in range(w):
        y = 0
        while y < h:
            if binary[y][x]:
                y0 = y
                while y < h and binary[y][x]:
                    y += 1
                cloud.append((float(x), (y0 + y - 1) / 2.0))
            else:
                y += 1
    return cloud


# ---------------------------------------------------------------------------
# Быстрый поиск ближайшей точки облака (сетка).
# ---------------------------------------------------------------------------
def _build_grid(cloud: Sequence[Point], cell: float) -> dict[tuple[int, int], list[int]]:
    grid: dict[tuple[int, int], list[int]] = {}
    for i, (x, y) in enumerate(cloud):
        key = (int(x // cell), int(y // cell))
        grid.setdefault(key, []).append(i)
    return grid


def _nearest_in_radius(
    cloud: Sequence[Point],
    grid: dict[tuple[int, int], list[int]],
    cell: float,
    x: float,
    y: float,
    radius: float,
) -> Point | None:
    gx = int(x // cell)
    gy = int(y // cell)
    best: Point | None = None
    best_d2 = radius * radius
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for i in grid.get((gx + dx, gy + dy), ()):
                cx, cy = cloud[i]
                d2 = (cx - x) * (cx - x) + (cy - y) * (cy - y)
                if d2 < best_d2:
                    best_d2 = d2
                    best = (cx, cy)
    return best


def _candidates_in_radius(
    cloud: Sequence[Point],
    grid: dict[tuple[int, int], list[int]],
    cell: float,
    x: float,
    y: float,
    radius: float,
) -> list[Point]:
    """Return nearby cloud points for direction-aware refinement."""
    gx = int(x // cell)
    gy = int(y // cell)
    r2 = radius * radius
    candidates: list[Point] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for i in grid.get((gx + dx, gy + dy), ()):
                point = cloud[i]
                if (point[0] - x) ** 2 + (point[1] - y) ** 2 <= r2:
                    candidates.append(point)
    return candidates


def _unit_tangent(stroke: Stroke, index: int) -> Point:
    """Estimate a tangent without changing the stroke orientation."""
    if len(stroke) < 2:
        return (1.0, 0.0)
    if index <= 0:
        a, b = stroke[0], stroke[1]
    elif index >= len(stroke) - 1:
        a, b = stroke[-2], stroke[-1]
    else:
        a, b = stroke[index - 1], stroke[index + 1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else (1.0, 0.0)


def _refine_stroke_by_cloud(
    stroke: Stroke,
    cloud: Sequence[Point],
    grid: dict[tuple[int, int], list[int]],
    cell: float,
    radius: float,
) -> Stroke:
    if len(stroke) < 3:
        return list(stroke)
    out: Stroke = [stroke[0]]
    previous = stroke[0]
    for index in range(1, len(stroke) - 1):
        origin = stroke[index]
        tangent = _unit_tangent(stroke, index)
        candidates = _candidates_in_radius(
            cloud, grid, cell, origin[0], origin[1], radius
        )
        if not candidates:
            out.append(origin)
            previous = origin
            continue

        best = origin
        best_cost = float("inf")
        for candidate in candidates:
            distance = hypot(candidate[0] - origin[0], candidate[1] - origin[1])
            # Scanline clouds contain transverse points at the middle of a
            # thick stroke. Reject candidates that leave the local tangent
            # corridor instead of allowing cumulative sideways drift.
            normal_offset = abs(
                (candidate[0] - origin[0]) * tangent[1]
                - (candidate[1] - origin[1]) * tangent[0]
            )
            if normal_offset > max(0.75, radius * 0.65):
                continue
            # Prefer points close to the local centerline and reject candidates
            # that would reverse the direction of the traced stroke.
            step_x = candidate[0] - previous[0]
            step_y = candidate[1] - previous[1]
            step_length = hypot(step_x, step_y)
            direction_penalty = 0.0
            if step_length > 1e-9:
                alignment = (step_x * tangent[0] + step_y * tangent[1]) / step_length
                if alignment < -0.15:
                    continue
                direction_penalty = (1.0 - max(-1.0, alignment)) * radius * 0.35
            cost = distance + direction_penalty
            if cost < best_cost:
                best = candidate
                best_cost = cost
        out.append(best)
        previous = best
    out.append(stroke[-1])
    return out


# ---------------------------------------------------------------------------
# Наложение: каждую точку трассировки скелета тянем к ближайшей точке облака
# в малом радиусе. Нет точки облака рядом -> остаётся позиция скелета
# (защищает разветвления Ж/Ш/К от «прыжков» на чужую ось).
# ---------------------------------------------------------------------------
def refine_by_cloud(
    strokes: Sequence[Stroke],
    cloud: Sequence[Point],
    radius: float,
) -> list[Stroke]:
    if not cloud or radius <= 0 or not strokes:
        return [list(s) for s in strokes]
    cell = max(radius, 1.0)
    grid = _build_grid(cloud, cell)
    return [
        _refine_stroke_by_cloud(s, cloud, grid, cell, radius)
        for s in strokes
    ]


def _point_line_distance(p: Point, a: Point, b: Point) -> float:
    return point_seg_dist(p, a, b)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _dedupe_stroke(stroke: Stroke, min_distance: float = 1e-6) -> Stroke:
    return dedupe(stroke, min_distance)


def _remove_local_spikes(stroke: Stroke, max_arm: float) -> Stroke:
    """Remove only short out-and-back spikes, preserving real corners."""
    if len(stroke) < 4:
        return list(stroke)
    out = [stroke[0]]
    for index in range(1, len(stroke) - 1):
        a, p, b = out[-1], stroke[index], stroke[index + 1]
        if _d(a, p) <= max_arm and _d(p, b) <= max_arm and _d(a, b) <= max_arm * 0.25:
            if _point_line_distance(p, a, b) >= max_arm * 0.65:
                continue
        out.append(p)
    out.append(stroke[-1])
    return out


def stabilize_strokes(
    strokes: Sequence[Stroke],
    *,
    smooth_window: int = 3,
    passes: int = 1,
    deviation_tol: float = 0.2,
    point_guard: Callable[[Point], bool] | None = None,
    segment_guard: Callable[[Point, Point], bool] | None = None,
) -> list[Stroke]:
    """Reduce centerline jitter while preserving endpoints and source corridors.

    ``point_guard`` is evaluated only for proposed interior points. It lets the
    caller constrain smoothing to the rasterized silhouette without changing
    graph endpoints or creating synthetic connectors.
    """
    if not strokes:
        return []
    window = max(3, int(smooth_window) | 1)
    half = window // 2
    out: list[Stroke] = []
    for source in strokes:
        stroke = _dedupe_stroke(list(source))
        if len(stroke) < 2:
            continue
        if len(stroke) < 5:
            out.append(stroke)
            continue
        despiked = _remove_local_spikes(stroke, max_arm=max(deviation_tol * 2.5, 0.5))
        if segment_guard is None or all(segment_guard(a, b) for a, b in zip(despiked, despiked[1:])):
            stroke = despiked
        for _ in range(max(0, int(passes))):
            smoothed = list(stroke)
            for index in range(1, len(stroke) - 1):
                lo = max(0, index - half)
                hi = min(len(stroke), index + half + 1)
                xs = [stroke[j][0] for j in range(lo, hi)]
                ys = [stroke[j][1] for j in range(lo, hi)]
                candidate = (_median(xs), _median(ys))
                if point_guard is not None and not point_guard(candidate):
                    continue
                # Do not flatten a genuine corner: the local chord must remain
                # close to the proposed point before it is moved.
                if _point_line_distance(candidate, stroke[lo], stroke[hi - 1]) <= deviation_tol:
                    smoothed[index] = candidate
            if segment_guard is None or all(segment_guard(a, b) for a, b in zip(smoothed, smoothed[1:])):
                stroke = smoothed

        reduced: Stroke = [stroke[0]]
        for index in range(1, len(stroke) - 1):
            if _point_line_distance(stroke[index], reduced[-1], stroke[index + 1]) > deviation_tol:
                reduced.append(stroke[index])
        reduced.append(stroke[-1])
        if segment_guard is not None and not all(segment_guard(a, b) for a, b in zip(reduced, reduced[1:])):
            reduced = stroke
        out.append(_dedupe_stroke(reduced))
    return out


def adaptive_resample(
    points: Stroke,
    *,
    max_step: float = 6.0,
    min_turn_deg: float = 12.0,
) -> Stroke:
    """Thin nearly straight runs while retaining geometric turns.

    This is deliberately a topology-neutral operation: only interior points
    are removed, and no new connector or endpoint is created. ``max_step``
    bounds the distance between retained samples on a straight run; a point
    with a turn above ``min_turn_deg`` is always retained.
    """
    if len(points) < 3 or max_step <= 0:
        return list(points)
    work = _dedupe_stroke(list(points))
    if len(work) < 3:
        return work

    kept: Stroke = [work[0]]
    distance_since_keep = 0.0
    for index in range(1, len(work) - 1):
        previous = work[index - 1]
        current = work[index]
        following = work[index + 1]
        distance_since_keep += _d(previous, current)

        incoming = (current[0] - previous[0], current[1] - previous[1])
        outgoing = (following[0] - current[0], following[1] - current[1])
        incoming_len = hypot(*incoming)
        outgoing_len = hypot(*outgoing)
        turn_deg = 0.0
        if incoming_len > 1e-9 and outgoing_len > 1e-9:
            dot = (
                incoming[0] * outgoing[0] + incoming[1] * outgoing[1]
            ) / (incoming_len * outgoing_len)
            turn_deg = degrees(acos(max(-1.0, min(1.0, dot))))

        if turn_deg >= min_turn_deg or distance_since_keep >= max_step:
            kept.append(current)
            distance_since_keep = 0.0

    kept.append(work[-1])
    return _dedupe_stroke(kept)


def compress_route(
    points: Stroke,
    *,
    max_deviation: float = 0.025,
    min_segment: float = 0.025,
    max_segment: float | None = None,
    segment_guard: Callable[[Point, Point], bool] | None = None,
    spike_amplitude: float | None = None,
) -> Stroke:
    """Remove dense near-line vertices after routes have been concatenated.

    Endpoints and corners stay fixed. Implementation is a corridor-guarded RDP
    simplification: every retained chord guarantees that ALL original points
    between its endpoints deviate by at most ``max_deviation`` (unlike a naive
    greedy pass, which only checked the point being removed). ``segment_guard``
    can reject a chord leaving the source ink corridor; ``max_segment`` bounds
    chord length. ``spike_amplitude`` additionally suppresses shallow zigzag
    "teeth" (local reverses wiggling sideways by less than this bound).
    """
    if len(points) < 3:
        return list(points)
    work = _dedupe_stroke(list(points), min_distance=1e-6)
    if len(work) < 3:
        return work
    kept = _rdp_keep(
        work,
        0,
        len(work) - 1,
        tol=max_deviation,
        min_segment=min_segment,
        max_segment=max_segment,
        guard=segment_guard,
    )
    if spike_amplitude is not None and spike_amplitude > 0:
        kept = _remove_tooth_points(
            work,
            kept,
            amplitude=spike_amplitude,
            max_deviation=max_deviation,
            max_chord=max_segment,
            guard=segment_guard,
        )
    reduced: Stroke = [work[i] for i in kept]
    return _dedupe_stroke(reduced, min_distance=1e-6)


def _rdp_keep(
    work: Stroke,
    start: int,
    end: int,
    *,
    tol: float,
    min_segment: float,
    max_segment: float | None,
    guard: Callable[[Point, Point], bool] | None,
) -> list[int]:
    """Recursive RDP: split at farthest point while the chord is not OK."""
    if end - start < 2:
        return [start, end]
    a = work[start]
    b = work[end]
    max_dev = -1.0
    split = -1
    for i in range(start + 1, end):
        d = _point_line_distance(work[i], a, b)
        if d > max_dev:
            max_dev = d
            split = i
    chord_len = _d(a, b)
    chord_ok = max_segment is None or chord_len <= max_segment
    if guard is not None:
        chord_ok = chord_ok and guard(a, b)
    if max_dev <= tol and chord_ok:
        return [start, end]
    # chance that split==-1: all points identical (deduped already) — keep both
    if split < 0:
        return [start, end]
    if max_dev <= tol:
        # Длинную прямую делим посередине, иначе RDP выбирает первую
        # точку и оставляет всю цепочку микросегментов.
        split = (start + end) // 2
    if min_segment > 0 and (
        _d(a, work[split]) < min_segment or _d(work[split], b) < min_segment
    ):
        # Предпочитаем разбиение без короткого плеча. Оба подотрезка
        # заново проверяются по всем точкам, включая исходный угол.
        candidates = (
            i for i in range(start + 1, end)
            if _d(a, work[i]) >= min_segment and _d(work[i], b) >= min_segment
        )
        split = min(candidates, key=lambda i: abs(i - split), default=split)
    left = _rdp_keep(
        work, start, split,
        tol=tol, min_segment=min_segment, max_segment=max_segment, guard=guard,
    )
    right = _rdp_keep(
        work, split, end,
        tol=tol, min_segment=min_segment, max_segment=max_segment, guard=guard,
    )
    return left[:-1] + right


def _remove_tooth_points(
    points: Stroke,
    indexes: list[int],
    *,
    amplitude: float,
    max_deviation: float,
    max_chord: float | None,
    guard: Callable[[Point, Point], bool] | None,
) -> list[int]:
    """Drop shallow zigzags while checking the complete original subpath."""
    work = list(indexes)
    if len(work) < 4:
        return work
    changed = True
    while changed and len(work) > 3:
        changed = False
        for index in range(1, len(work) - 1):
            start, middle, end = work[index - 1], work[index], work[index + 1]
            a, p, b = points[start], points[middle], points[end]
            deviation = _point_line_distance(p, a, b)
            if deviation >= amplitude:
                continue
            chord_len = _d(a, b)
            if chord_len <= 1e-9:
                continue
            if _d(a, p) > 0.8 * chord_len or _d(p, b) > 0.8 * chord_len:
                continue
            if max_chord is not None and chord_len > max_chord:
                continue
            if any(_point_line_distance(point, a, b) > max_deviation for point in points[start + 1:end]):
                continue
            if guard is not None and not guard(a, b):
                continue
            del work[index]
            changed = True
            break
    return work


# ---------------------------------------------------------------------------
# Слияние в узлах: цепляем штрихи, делящие общий конец (узел скелета), в
# непрерывные трейлы. ТОЛЬКО по точному совпадению концов (в пределах tol) —
# это сохраняет истинную топологию, в отличие от эвристического слияния по
# близости+направлению, которое может соединить «не те» штрихи и создать разрыв.
# ---------------------------------------------------------------------------
def _endpoint_tangent(stroke: Stroke, at_start: bool) -> Point:
    if len(stroke) < 2:
        return (1.0, 0.0)
    if at_start:
        a, b = stroke[0], stroke[1]
    else:
        a, b = stroke[-2], stroke[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else (1.0, 0.0)


def _join_angle(a: Stroke, b: Stroke, mode: str) -> float:
    if mode == "tail_head":
        ta = _endpoint_tangent(a, False)
        tb = _endpoint_tangent(b, True)
    elif mode == "head_tail":
        ta = _endpoint_tangent(a, True)
        tb = _endpoint_tangent(b, False)
    elif mode == "tail_tail":
        ta = _endpoint_tangent(a, False)
        tb = _endpoint_tangent(b, False)
        tb = (-tb[0], -tb[1])
    else:
        ta = _endpoint_tangent(a, True)
        ta = (-ta[0], -ta[1])
        tb = _endpoint_tangent(b, True)
    dot = max(-1.0, min(1.0, ta[0] * tb[0] + ta[1] * tb[1]))
    return degrees(acos(dot))


_STUB_MODES = (
    ("tail_head", 0),
    ("head_tail", 1),
    ("tail_tail", 2),
    ("head_head", 3),
)


def _stub_merge_candidate(
    a: Stroke,
    b: Stroke,
    tol: float,
    angle_deg: float,
    segment_guard: Callable[[Point, Point], bool] | None,
) -> Stroke | None:
    """Return merged stroke if stub ``a`` splices onto ``b``, else None."""
    for mode, kind in _STUB_MODES:
        if kind == 0:
            dd = _d(a[-1], b[0])
        elif kind == 1:
            dd = _d(a[0], b[-1])
        elif kind == 2:
            dd = _d(a[-1], b[-1])
        else:
            dd = _d(a[0], b[0])
        if dd >= tol:
            continue
        first = a[-1] if kind in (0, 2) else a[0]
        second = b[0] if kind in (0, 3) else b[-1]
        if dd > 1e-9 and segment_guard is not None and not segment_guard(first, second):
            continue
        if _join_angle(a, b, mode) > angle_deg:
            continue
        if kind == 0:
            return _concatenate_strokes(a, b)
        if kind == 1:
            return _concatenate_strokes(b, a)
        if kind == 2:
            return _concatenate_strokes(a, list(reversed(b)))
        return _concatenate_strokes(list(reversed(a)), b)
    return None


def _concatenate_strokes(first: Stroke, second: Stroke) -> Stroke:
    """Keep both endpoints of a nonzero connector."""
    return first + (second[1:] if _d(first[-1], second[0]) <= 1e-9 else second)


def merge_stub_into_neighbor(
    strokes: Sequence[Stroke],
    *,
    tol: float = 0.12,
    max_len: float = 0.45,
    angle_deg: float = 60.0,
    segment_guard: Callable[[Point, Point], bool] | None = None,
) -> list[Stroke]:
    """Splice tiny stub strokes onto a neighboring stroke endpoint.

    Stubs are short fragments (skeleton leftovers near branching nodes) that
    share an endpoint with a longer stroke. Merging them along the tangent
    removes stray "dots"/micro-strokes while keeping topology continuous.
    """
    work: list[Stroke] = [list(s) for s in strokes if len(s) >= 2]
    if len(work) <= 1:
        return work
    changed = True
    while changed:
        changed = False
        n = len(work)
        for i in range(n):
            a = work[i]
            a_len = sum(_d(x, y) for x, y in zip(a, a[1:]))
            if a_len > max_len:
                continue
            for j in range(n):
                if i == j:
                    continue
                merged = _stub_merge_candidate(a, work[j], tol, angle_deg, segment_guard)
                if merged is None:
                    continue
                for idx in sorted((i, j), reverse=True):
                    work.pop(idx)
                work.append(merged)
                changed = True
                break
            if changed:
                break
    return work


def merge_at_junctions(
    strokes: Sequence[Stroke],
    tol: float = 1.5,
    through_branch: bool = False,
    max_join_angle_deg: float = 25.0,
    segment_guard: Callable[[Point, Point], bool] | None = None,
) -> list[Stroke]:
    """Слить штрихи с общими концами (узлами) в непрерывные трейлы.

    Сшиваем только НЕветвящиеся узлы (конец делят ровно два штриха). Если узел
    ветвится (конец делят 3+ штрихов) — не сшиваем насквозь: узел должен
    остаться концом штриха, иначе фит дуг сдвинет его изнутри трейла и порвёт
    соседние штрихи, которые в этот узел упираются.
    """
    work: list[Stroke] = [list(s) for s in strokes if len(s) >= 2]
    if len(work) <= 1:
        return work
    changed = True
    while changed and len(work) > 1:
        changed = False
        best = None  # (dist, i, j, mode)
        n = len(work)
        for i in range(n):
            a = work[i]
            for j in range(i + 1, n):
                b = work[j]
                for mode, dd, shared, target in (
                    ("tail_head", _d(a[-1], b[0]), a[-1], b[0]),
                    ("head_tail", _d(a[0], b[-1]), a[0], b[-1]),
                    ("tail_tail", _d(a[-1], b[-1]), a[-1], b[-1]),
                    ("head_head", _d(a[0], b[0]), a[0], b[0]),
                ):
                    if dd >= tol:
                        continue
                    if dd > 1e-9 and segment_guard is not None and not segment_guard(shared, target):
                        continue
                    if _join_angle(a, b, mode) > max_join_angle_deg:
                        continue
                    # ветвящийся узел: этот конец делит ещё кто-то кроме i,j
                    if not through_branch:
                        branching = False
                        for k in range(n):
                            if k == i or k == j:
                                continue
                            c = work[k]
                            if _d(c[0], shared) < tol or _d(c[-1], shared) < tol:
                                branching = True
                                break
                        if branching:
                            continue
                    if best is None or dd < best[0]:
                        best = (dd, i, j, mode)
        if best is None:
            break
        _, i, j, mode = best
        a, b = work[i], work[j]
        if mode == "tail_head":
            merged = _concatenate_strokes(a, b)
        elif mode == "head_tail":
            merged = _concatenate_strokes(b, a)
        elif mode == "tail_tail":
            merged = _concatenate_strokes(a, list(reversed(b)))
        else:  # head_head
            merged = _concatenate_strokes(list(reversed(a)), b)
        for idx in sorted((i, j), reverse=True):
            work.pop(idx)
        work.append(merged)
        changed = True
    return work


# ---------------------------------------------------------------------------
# Закрытие разрывов: для пары близких концов (разных штрихов) ищем точку
# облака ПОСЕРЕДИНЕ между ними и соединяем через неё. Если точки облака нет,
# а разрыв совсем мал — соединяем напрямую.
# ---------------------------------------------------------------------------
def _point_seg_dist(p: Point, a: Point, b: Point) -> float:
    return point_seg_dist(p, a, b)


def _bridge_point(
    cloud: Sequence[Point],
    grid: dict[tuple[int, int], list[int]],
    cell: float,
    a: Point,
    b: Point,
    max_gap: float,
) -> Point | None:
    """Точка облака у середины отрезка a-b (в пределах max_gap/2 от него)."""
    mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
    cand = _nearest_in_radius(cloud, grid, cell, mx, my, max_gap * 0.75)
    if cand is None:
        return None
    # должна лежать близко к отрезку a-b (не сбоку)
    if _point_seg_dist(cand, a, b) > max_gap * 0.5:
        return None
    return cand


def close_breaks_by_cloud(
    strokes: Sequence[Stroke],
    cloud: Sequence[Point],
    max_gap: float,
    direct_gap: float | None = None,
) -> list[Stroke]:
    """Слить штрихи, чьи концы разделены разрывом <= max_gap, точкой облака."""
    work: list[Stroke] = [list(s) for s in strokes if len(s) >= 2]
    if len(work) <= 1 or not cloud or max_gap <= 0:
        return work
    if direct_gap is None:
        direct_gap = max_gap * 0.4
    cell = max(max_gap, 1.0)
    grid = _build_grid(cloud, cell)

    changed = True
    while changed and len(work) > 1:
        changed = False
        best = None  # (gap, i, j, mode, bridge)
        n = len(work)
        for i in range(n):
            for j in range(i + 1, n):
                a_st, b_st = work[i], work[j]
                # 4 комбинации концов
                combos = (
                    ("tail_head", a_st[-1], b_st[0]),
                    ("head_tail", a_st[0], b_st[-1]),
                    ("tail_tail", a_st[-1], b_st[-1]),
                    ("head_head", a_st[0], b_st[0]),
                )
                for mode, a, b in combos:
                    gap = hypot(a[0] - b[0], a[1] - b[1])
                    if gap > max_gap:
                        continue
                    br = _bridge_point(cloud, grid, cell, a, b, max_gap)
                    if br is None and gap > direct_gap:
                        continue
                    if best is None or gap < best[0]:
                        best = (gap, i, j, mode, br)
        if best is None:
            break
        _, i, j, mode, br = best
        a_st, b_st = work[i], work[j]
        if mode == "tail_head":
            merged = a_st + ([br] if br else []) + b_st
        elif mode == "head_tail":
            merged = b_st + ([br] if br else []) + a_st
        elif mode == "tail_tail":
            merged = a_st + ([br] if br else []) + list(reversed(b_st))
        else:  # head_head
            merged = list(reversed(a_st)) + ([br] if br else []) + b_st
        for idx in sorted((i, j), reverse=True):
            work.pop(idx)
        work.append(merged)
        changed = True
    return work


def _mask_corridor_score(
    binary: Sequence[Sequence[object]],
    a: Point,
    b: Point,
    *,
    radius: int = 2,
) -> float:
    height = len(binary)
    width = len(binary[0]) if height else 0
    if not width or not height:
        return 0.0
    distance = _d(a, b)
    count = max(8, int(distance * 1.5))
    supported = 0
    for index in range(count + 1):
        t = index / count
        x = round(a[0] + (b[0] - a[0]) * t)
        y = round(a[1] + (b[1] - a[1]) * t)
        found = False
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                px, py = x + dx, y + dy
                if 0 <= px < width and 0 <= py < height and binary[py][px]:
                    found = True
                    break
            if found:
                break
        supported += int(found)
    return supported / float(count + 1)


def _endpoint_outward(stroke: Stroke, at_start: bool) -> Point:
    if at_start:
        a, b = stroke[1], stroke[0]
    else:
        a, b = stroke[-2], stroke[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else (1.0, 0.0)


def close_breaks_by_mask(
    strokes: Sequence[Stroke],
    binary: Sequence[Sequence[object]],
    *,
    max_gap: float,
    min_coverage: float = 0.85,
    min_alignment: float = 0.8,
) -> list[Stroke]:
    """Join a short endpoint gap only when the bitmap contains the stroke."""
    work: list[Stroke] = [list(stroke) for stroke in strokes if len(stroke) >= 2]
    if len(work) < 2:
        return work
    while True:
        best = None
        for i, first in enumerate(work):
            for j in range(i + 1, len(work)):
                second = work[j]
                for first_mode, first_point in (("tail", first[-1]), ("head", first[0])):
                    for second_mode, second_point in (("tail", second[-1]), ("head", second[0])):
                        gap_x = second_point[0] - first_point[0]
                        gap_y = second_point[1] - first_point[1]
                        gap = hypot(gap_x, gap_y)
                        if gap <= 1e-9 or gap > max_gap:
                            continue
                        direction = (gap_x / gap, gap_y / gap)
                        first_tangent = _endpoint_outward(first, first_mode == "head")
                        second_tangent = _endpoint_outward(second, second_mode == "head")
                        first_alignment = first_tangent[0] * direction[0] + first_tangent[1] * direction[1]
                        second_alignment = second_tangent[0] * -direction[0] + second_tangent[1] * -direction[1]
                        if first_alignment < min_alignment or second_alignment < min_alignment:
                            continue
                        coverage = _mask_corridor_score(binary, first_point, second_point)
                        if coverage < min_coverage:
                            continue
                        candidate = (gap, i, j, first_mode, second_mode)
                        if best is None or candidate < best:
                            best = candidate
        if best is None:
            return work
        _, i, j, first_mode, second_mode = best
        first, second = work[i], work[j]
        if first_mode == "head":
            first = list(reversed(first))
        if second_mode == "tail":
            second = list(reversed(second))
        merged = first + second[1:]
        for index in sorted((i, j), reverse=True):
            work.pop(index)
        work.append(merged)
