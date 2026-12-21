"""
Minimize pen-up: graph chain + vector merge + order/flip.
Кириллица: ⊥ длинные (Е/Ж/Ш) не клеить; точки ё сохранить.
"""

from __future__ import annotations

from math import hypot
from collections.abc import Sequence

Point = tuple[float, float]
Stroke = list[Point]


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _path_len(s: Stroke) -> float:
    t = 0.0
    for i in range(1, len(s)):
        t += _dist(s[i - 1], s[i])
    return t


def _dedupe_pts(s: Stroke, eps: float = 1e-6) -> Stroke:
    if not s:
        return []
    out = [s[0]]
    for p in s[1:]:
        if _dist(out[-1], p) > eps:
            out.append(p)
    return out


def _bbox(s: Stroke) -> tuple[float, float, float, float]:
    xs = [p[0] for p in s]
    ys = [p[1] for p in s]
    return min(xs), min(ys), max(xs), max(ys)


def _unit(vx: float, vy: float) -> Point | None:
    length = hypot(vx, vy)
    if length < 1e-12:
        return None
    return (vx / length, vy / length)


def _start_dir(s: Stroke) -> Point | None:
    if len(s) < 2:
        return None
    return _unit(s[1][0] - s[0][0], s[1][1] - s[0][1])


def _end_dir(s: Stroke) -> Point | None:
    if len(s) < 2:
        return None
    return _unit(s[-1][0] - s[-2][0], s[-1][1] - s[-2][1])


def _cos(a: Point | None, b: Point | None) -> float:
    if a is None or b is None:
        return 0.0
    return a[0] * b[0] + a[1] * b[1]


def _is_dot_candidate(
    s: Stroke, glyph_ymin: float, glyph_ymax: float, em: float, has_body: bool = True
) -> bool:
    if len(s) < 2:
        return False
    xmin, ymin, xmax, ymax = _bbox(s)
    diag = hypot(xmax - xmin, ymax - ymin)
    h = max(glyph_ymax - glyph_ymin, em * 0.5, 1e-6)
    cy = 0.5 * (ymin + ymax)
    upper = cy >= glyph_ymin + 0.55 * h
    near_closed = _dist(s[0], s[-1]) <= em * 0.08 and len(s) >= 3
    # Allow isolated punctuation dots near baseline as well
    lower_punctuation = cy <= glyph_ymin + 0.35 * h and diag <= em * 0.25
    # Верхняя «точка» обязана быть замкнутым кружком (ё/й/i/j после
    # _extract_dots) — иначе это незамкнутая шпора-мусор, её не держим.
    if upper and near_closed:
        return True
    if lower_punctuation:
        # Отдельный знак (. , ; :) — тела нет, малый штрих и есть знак.
        # Внутри буквы с телом нижний малый штрих держим только замкнутый.
        if not has_body or near_closed:
            return True
    return False


def filter_strokes(
    strokes: Sequence[Stroke],
    *,
    drop_short: float,
    em: float,
) -> list[Stroke]:
    cleaned: list[Stroke] = []
    raw = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    raw = [s for s in raw if len(s) >= 2]
    if not raw:
        return []
    ys = [p[1] for s in raw for p in s]
    ymin, ymax = min(ys), max(ys)
    has_body = any(_path_len(s) >= em * 0.4 for s in raw)
    for s in raw:
        plen = _path_len(s)
        if plen >= drop_short:
            cleaned.append(s)
            continue
        if _is_dot_candidate(s, ymin, ymax, em, has_body):
            cleaned.append(s)
            continue
        if plen >= drop_short * 0.4 and len(s) >= 3:
            xmin, yminb, xmax, ymaxb = _bbox(s)
            diag = hypot(xmax - xmin, ymaxb - yminb)
            # держим только если bbox осмысленный ИЛИ штрих не «сложен» гармошкой
            if diag >= em * 0.04 or plen <= diag * 1.5:
                cleaned.append(s)
    return cleaned


def split_jump_segments(
    strokes: Sequence[Stroke],
    *,
    max_seg: float,
) -> list[Stroke]:
    """Рвёт только явные RDP-хорды (очень длинный сегмент)."""
    if max_seg <= 0:
        return [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    out: list[Stroke] = []
    for s in strokes:
        s = _dedupe_pts(list(s))
        if len(s) < 2:
            continue
        cur: Stroke = [s[0]]
        for i in range(1, len(s)):
            d = _dist(s[i - 1], s[i])
            if d > max_seg and len(cur) >= 2:
                out.append(cur)
                cur = [s[i]]
            else:
                cur.append(s[i])
        if len(cur) >= 2:
            out.append(cur)
    return out


def _append_join(a: Stroke, b: Stroke) -> Stroke:
    if _dist(a[-1], b[0]) < 1e-6:
        return _dedupe_pts(a + b[1:])
    return _dedupe_pts(a + b)


def chain_graph(
    strokes: Sequence[Stroke],
    *,
    join_tol: float,
    em: float,
    min_cos: float = 0.15,
) -> list[Stroke]:
    """
    Граф концов: жадный обход с продолжением по вектору.
    В узлах скелета (Ж/Ш) концы ≈0 — собираем цепочки, ⊥ long не в один паук.
    """
    work = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    work = [s for s in work if len(s) >= 2]
    if len(work) <= 1:
        return work

    # Identify dot candidates upfront before modifying/merging strokes
    ys = [p[1] for s in work for p in s]
    ymin, ymax = min(ys), max(ys)
    dot_indices = {i for i, s in enumerate(work) if _is_dot_candidate(s, ymin, ymax, em)}

    n = len(work)
    used = [False] * n
    long_len = max(em * 0.28, join_tol * 2.5)

    def try_pick(
        pos: Point,
        heading: Point | None,
        used_local: list[bool],
        curr_idx: int,
    ) -> tuple[int, bool] | None:
        best: tuple[int, bool] | None = None
        best_score = float("inf")
        for j in range(n):
            if used_local[j]:
                continue
            # Do not chain an isolated dot to an ordinary stem, or vice-versa
            if (curr_idx in dot_indices) != (j in dot_indices):
                continue
            for rev in (False, True):
                s = list(reversed(work[j])) if rev else work[j]
                gap = _dist(pos, s[0])
                if gap > join_tol:
                    continue
                ent = _start_dir(s)
                c = _cos(heading, ent) if heading is not None else 0.5
                lj = _path_len(work[j])
                longish = lj >= long_len
                if (
                    longish
                    and heading is not None
                    and c < min_cos
                    and gap > join_tol * 0.15
                ):
                    continue
                score = gap * 3.0 + (1.0 - max(c, -0.2)) * join_tol
                if gap <= join_tol * 0.12:
                    score *= 0.5
                if score < best_score:
                    best_score = score
                    best = (j, rev)
        return best

    chains: list[Stroke] = []
    order = sorted(range(n), key=lambda i: -_path_len(work[i]))

    for seed in order:
        if used[seed]:
            continue
        best_chain: Stroke = []
        best_ids: list[int] = []

        for seed_rev in (False, True):
            used_local = used[:]
            used_local[seed] = True
            path = list(reversed(work[seed])) if seed_rev else list(work[seed])
            ids = [seed]
            last_curr = seed

            while True:
                pick = try_pick(path[-1], _end_dir(path), used_local, last_curr)
                if pick is None:
                    break
                j, rev = pick
                nxt = list(reversed(work[j])) if rev else list(work[j])
                la, lb = _path_len(path), _path_len(nxt)
                c = _cos(_end_dir(path), _start_dir(nxt))
                if la >= long_len and lb >= long_len and c < min_cos:
                    if _dist(path[-1], nxt[0]) > join_tol * 0.2:
                        break
                used_local[j] = True
                ids.append(j)
                path = _append_join(path, nxt)
                last_curr = j

            path = list(reversed(path))
            last_curr = seed
            while True:
                pick = try_pick(path[-1], _end_dir(path), used_local, last_curr)
                if pick is None:
                    break
                j, rev = pick
                nxt = list(reversed(work[j])) if rev else list(work[j])
                la, lb = _path_len(path), _path_len(nxt)
                c = _cos(_end_dir(path), _start_dir(nxt))
                if la >= long_len and lb >= long_len and c < min_cos:
                    if _dist(path[-1], nxt[0]) > join_tol * 0.2:
                        break
                used_local[j] = True
                ids.append(j)
                path = _append_join(path, nxt)
                last_curr = j

            path = list(reversed(path))
            if len(path) > len(best_chain):
                best_chain = path
                best_ids = [i for i in ids]

        if best_chain:
            chains.append(_dedupe_pts(best_chain))
            for i in best_ids:
                used[i] = True

    for i in range(n):
        if not used[i]:
            chains.append(work[i])
    return chains


def absorb_stubs(
    strokes: Sequence[Stroke],
    *,
    join_tol: float,
    em: float,
    stub_frac: float = 0.22,
) -> list[Stroke]:
    """Короткие обрубки приклеить к ближайшему концу длинного."""
    work = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    if len(work) <= 1:
        return work

    # Do not absorb isolated dot candidates into neighboring stems
    ys = [p[1] for s in work for p in s]
    ymin, ymax = min(ys), max(ys)
    dot_indices = {i for i, s in enumerate(work) if _is_dot_candidate(s, ymin, ymax, em)}

    stub_max = max(em * stub_frac, join_tol * 1.5)
    changed = True
    while changed and len(work) > 1:
        changed = False
        lens = [_path_len(s) for s in work]
        stubs = sorted(
            (i for i, L in enumerate(lens) if L <= stub_max and i not in dot_indices),
            key=lambda i: lens[i],
        )
        if not stubs:
            break
        for si in stubs:
            stub = work[si]
            best_j = -1
            best_m = join_tol * 1.4
            best_merge: Stroke | None = None
            for j, host in enumerate(work):
                if j == si or j in dot_indices:
                    continue
                # attach by nearest tip pair
                tips = [
                    ("h1s0", _dist(host[-1], stub[0]), lambda host=host, stub=stub: _append_join(host, stub)),
                    ("h1s1", _dist(host[-1], stub[-1]), lambda host=host, stub=stub: _append_join(host, list(reversed(stub)))),
                    ("s1h0", _dist(stub[-1], host[0]), lambda host=host, stub=stub: _append_join(stub, host)),
                    ("s0h0", _dist(stub[0], host[0]), lambda host=host, stub=stub: _append_join(list(reversed(stub)), host)),
                ]
                for _, d, build in tips:
                    if d < best_m:
                        best_m = d
                        best_j = j
                        best_merge = build()
            if best_j < 0 or best_merge is None:
                continue
            for idx in sorted((si, best_j), reverse=True):
                work.pop(idx)
            work.append(best_merge)
            changed = True
            break
    return work


def merge_vector_chain(
    strokes: Sequence[Stroke],
    *,
    join_tol: float,
    em: float,
    min_cos: float = 0.35,
    bridge_cos: float = 0.75,
) -> list[Stroke]:
    work: list[Stroke] = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    work = [s for s in work if len(s) >= 2]
    if len(work) <= 1:
        return work

    ys = [p[1] for s in work for p in s]
    ymin, ymax = min(ys), max(ys)
    dot_indices = {i for i, s in enumerate(work) if _is_dot_candidate(s, ymin, ymax, em)}

    long_len = max(em * 0.32, join_tol * 3.0)
    max_bridge = join_tol * 2.8

    def _candidates(a: Stroke, b: Stroke):
        ed_b = _end_dir(b)
        sd_a = _start_dir(a)
        return (
            ("ab", _dist(a[-1], b[0]), _end_dir(a), _start_dir(b)),
            (
                "aBr",
                _dist(a[-1], b[-1]),
                _end_dir(a),
                None if ed_b is None else (-ed_b[0], -ed_b[1]),
            ),
            ("Ba", _dist(b[-1], a[0]), ed_b, sd_a),
            (
                "rAb",
                _dist(a[0], b[0]),
                None if sd_a is None else (-sd_a[0], -sd_a[1]),
                _start_dir(b),
            ),
        )

    changed = True
    while changed and len(work) > 1:
        changed = False
        best_i = best_j = -1
        best_mode = ""
        best_score = float("inf")
        n = len(work)
        for i in range(n):
            if i in dot_indices:
                continue
            for j in range(n):
                if i == j or j in dot_indices:
                    continue
                a, b = work[i], work[j]
                la, lb = _path_len(a), _path_len(b)
                both_long = la >= long_len and lb >= long_len
                for mode, gap, leave, enter in _candidates(a, b):
                    if gap > max_bridge:
                        continue
                    c = _cos(leave, enter)
                    if both_long and c < min_cos:
                        continue
                    if c < min_cos and gap > join_tol:
                        continue
                    if gap > join_tol and c < bridge_cos:
                        continue
                    if both_long and gap > join_tol * 0.85 and c < bridge_cos:
                        continue
                    score = gap / (0.12 + max(c, 0.0))
                    if gap <= join_tol * 0.25:
                        score *= 0.7
                    if score < best_score:
                        best_score = score
                        best_i, best_j, best_mode = i, j, mode
        if best_i < 0:
            break
        a, b = work[best_i], work[best_j]
        if best_mode == "ab":
            merged = _append_join(a, b)
        elif best_mode == "aBr":
            merged = _append_join(a, list(reversed(b)))
        elif best_mode == "Ba":
            merged = _append_join(b, a)
        else:
            merged = _append_join(list(reversed(a)), b)
        for idx in sorted((best_i, best_j), reverse=True):
            work.pop(idx)
        work.append(merged)
        changed = True
    return work


def drop_isolated_stubs(
    strokes: Sequence[Stroke],
    *,
    em: float,
    max_len: float | None = None,
    join_tol: float = 0.1,
) -> list[Stroke]:
    """Filter out short isolated micro-fragments left over from the medial axis.

    After routing/merging, thick serifs often leave tiny strokes (0.3–1 mm) with
    NO shared endpoint among the remaining strokes. They are pure noise (not
    spurs — no common junction, not dots) and force the pen to lift too often.
    We drop only strokes that are BOTH short AND isolated, so dots, junctions
    and meaningful short strokes survive.
    """
    work: list[Stroke] = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    if not work:
        return []
    if max_len is None:
        max_len = em * 0.10
    ys = [p[1] for s in work for p in s]
    ymin, ymax = (min(ys), max(ys)) if ys else (0.0, em)
    # Only suppress residuals inside a real glyph body. Standalone punctuation
    # (comma, apostrophe) is a single short stroke — must be kept.
    has_body = any(_path_len(s) >= em * 0.35 for s in work)
    keep: list[Stroke] = []
    for s in work:
        plen = _path_len(s)
        if plen >= max_len:
            keep.append(s)
            continue
        # short -> keep only if it touches (by endpoint) a LONG stroke (a real
        # feature), not another equally tiny residual (which would form a
        # micro-cluster and incorrectly "connect" everything together).
        connected = False
        for t in work:
            if t is s:
                continue
            if _path_len(t) < max_len:
                continue
            for ep in (s[0], s[-1]):
                for tp in (t[0], t[-1]):
                    if _dist(ep, tp) <= join_tol:
                        connected = True
                        break
                if connected:
                    break
            if connected:
                break
        if connected or _is_dot_candidate(s, ymin, ymax, em):
            keep.append(s)
            continue
        # isolated residual: drop only when a substantial body exists
        if not has_body:
            keep.append(s)
    return keep


def _point_seg_dist(p: Point, a: Point, b: Point) -> float:
    """Distance from point p to segment a-b."""
    ax, ay = a
    bx, by = b
    seg = hypot(bx - ax, by - ay)
    if seg < 1e-12:
        return hypot(p[0] - ax, p[1] - ay)
    t = ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / (seg * seg)
    t = max(0.0, min(1.0, t))
    px = ax + t * (bx - ax)
    py = ay + t * (by - ay)
    return hypot(p[0] - px, p[1] - py)


def _stroke_coverage(short: Stroke, long: Stroke, tol: float) -> float:
    """Fraction of `short`'s sampled points lying within `tol` of `long`."""
    if len(short) < 2 or len(long) < 1:
        return 0.0
    samples: list[tuple[float, float]] = []
    # sample along short generously
    n = max(3, len(short) * 4)
    total_len = _path_len(short)
    for i in range(n + 1):
        targ = total_len * i / n
        acc = 0.0
        for a, b in zip(short, short[1:]):
            seg = _dist(a, b)
            if acc + seg >= targ or (a is short[-2] and seg > 0):
                if seg == 0:
                    continue
                local = (targ - acc) / seg if seg else 0.0
                samples.append((a[0] + (b[0] - a[0]) * local, a[1] + (b[1] - a[1]) * local))
                break
            acc += seg
    if not samples:
        return 0.0
    # distance from each sample point to polyline `long`
    covered = 0
    for p in samples:
        md = min(_point_seg_dist(p, a, b) for a, b in zip(long, long[1:])) if len(long) >= 2 else _dist(p, long[0])
        if md <= tol:
            covered += 1
    return covered / len(samples)


def remove_endpoint_retraces(
    strokes: Sequence[Stroke], *, max_length: float, tolerance: float
) -> list[Stroke]:
    """Remove tiny end segments already retraced by the next long segment."""
    result: list[Stroke] = []
    for stroke in strokes:
        points = list(stroke)
        for reverse in (False, True):
            if reverse:
                points.reverse()
            while len(points) >= 3:
                first, junction, following = points[:3]
                short = _dist(first, junction)
                long = _dist(junction, following)
                if (
                    short <= 1e-9
                    or short > max_length
                    or long < short * 2.0
                    or _point_seg_dist(first, junction, following) > tolerance
                ):
                    break
                points.pop(0)
            if reverse:
                points.reverse()
        result.append(points)
    return result


def remove_overlapping_strokes(
    strokes: Sequence[Stroke],
    *,
    em: float,
    tol: float | None = None,
    min_coverage: float = 0.75,
    endpoint_tol: float | None = None,
) -> list[Stroke]:
    """Drop a stroke that nearly completely overlaps (retraces) another one.

    After skeletonizing thick strokes, the medial axis can produce a short
    stroke that lies almost entirely on top of a longer stroke (a duplicate of
    the same line). The plotter would draw that line twice and lift the pen for
    it — remove it. Crossings in Ж/Ш only touch at a single point, so their
    coverage is low and they are preserved.
    """
    work: list[Stroke] = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    if len(work) <= 1:
        return work
    if tol is None:
        tol = max(em * 0.015, 0.06)
    # Check short strokes against longer hosts, never the reverse: removing a
    # long host because part of it overlaps a short spur loses real ink.
    lengths = [_path_len(stroke) for stroke in work]
    by_len = sorted(range(len(work)), key=lambda i: (lengths[i], i))
    removed: set[int] = set()
    for si in by_len:
        if si in removed:
            continue
        for sj in reversed(by_len):
            if sj == si or sj in removed:
                continue
            if lengths[sj] < lengths[si] or (lengths[sj] == lengths[si] and sj > si):
                continue
            if endpoint_tol is not None and any(
                min(_point_seg_dist(endpoint, a, b) for a, b in zip(work[sj], work[sj][1:])) > endpoint_tol
                for endpoint in (work[si][0], work[si][-1])
            ):
                continue
            if _stroke_coverage(work[si], work[sj], tol) >= min_coverage:
                removed.add(si)
                break
    return [s for i, s in enumerate(work) if i not in removed]


def remove_out_and_back(
    strokes: Sequence[Stroke],
    *,
    loop_tol: float = 0.10,
    arm_tol: float = 0.30,
) -> list[Stroke]:
    """Remove micro out-and-back loops: A -> B -> A' where A' is almost A.

    The skeleton/raster pipeline sometimes leaves a tiny excursion that returns
    to (nearly) the previous point in the middle of a stroke (e.g. on serifs of
    к/в/м). The plotter would then draw the same short segment twice and lift
    the pen. We drop such a 3-point "return" when B is within ``arm_tol`` of the
    A--A' chord start AND the returning point A' is within ``loop_tol`` of A.
    """
    if loop_tol <= 0 or arm_tol <= 0:
        return [list(s) for s in strokes]
    out: list[Stroke] = []
    for s in strokes:
        pts = _dedupe_pts(list(s))
        if len(pts) < 3:
            out.append(pts)
            continue
        changed = True
        while changed and len(pts) >= 3:
            changed = False
            for i in range(1, len(pts) - 1):
                a = pts[i - 1]
                b = pts[i]
                c = pts[i + 1]
                if _dist(c, a) <= loop_tol and _dist(b, a) <= arm_tol:
                    # excursion a->b->c returns to a: drop b (and the duplicate)
                    pts = pts[:i] + pts[i + 1:]
                    # dedupe again (c == a)
                    pts = _dedupe_pts(pts)
                    changed = True
                    break
        out.append(pts)
    return [s for s in out if len(s) >= 2]


def order_strokes(
    strokes: Sequence[Stroke],
    *,
    start: Point | None = None,
    prefer_dir: bool = True,
) -> list[Stroke]:
    remaining: list[Stroke] = [_dedupe_pts(list(s)) for s in strokes if len(s) >= 2]
    remaining = [s for s in remaining if len(s) >= 2]
    if not remaining:
        return []
    if start is None:
        xs = [p[0] for s in remaining for p in s]
        ys = [p[1] for s in remaining for p in s]
        start = (min(xs), max(ys))
    ordered: list[Stroke] = []
    pos = start
    heading: Point | None = None
    while remaining:
        best_k = 0
        best_rev = False
        best_score = float("inf")
        for k, s in enumerate(remaining):
            for rev in (False, True):
                pts = list(reversed(s)) if rev else s
                d = _dist(pos, pts[0])
                ent = _start_dir(pts)
                c = _cos(heading, ent) if (prefer_dir and heading is not None) else 0.0
                score = d * (1.0 - 0.35 * max(c, 0.0))
                if score < best_score:
                    best_score = score
                    best_k, best_rev = k, rev
        s = remaining.pop(best_k)
        if best_rev:
            s = list(reversed(s))
        ordered.append(s)
        pos = s[-1]
        heading = _end_dir(s)
    return ordered


def optimize_strokes(
    strokes: Sequence[Stroke],
    *,
    join_tol: float = 0.55,
    drop_short: float = 0.1,
    em: float = 9.0,
    do_merge: bool = True,
) -> list[Stroke]:
    """
    1) filter
    2) split only huge RDP jumps
    3) graph chain (junction tips)
    4) absorb stubs
    5) vector merge residual
    6) order
    """
    cleaned = filter_strokes(strokes, drop_short=drop_short, em=em)
    cleaned = split_jump_segments(cleaned, max_seg=max(em * 0.55, join_tol * 8))
    if do_merge:
        jt = max(join_tol, em * 0.08)
        cleaned = chain_graph(cleaned, join_tol=jt, em=em)
        cleaned = absorb_stubs(cleaned, join_tol=jt * 1.25, em=em)
        cleaned = merge_vector_chain(cleaned, join_tol=jt, em=em)
    return order_strokes(cleaned, prefer_dir=True)


def normalize_cap_digit_heights(
    glyphs: dict,
    *,
    max_cap_to_x_ratio: float = 2.0,
    digit_tolerance: float = 1.05,
) -> dict:
    """Нормализация высот глифов (dict code -> list[Stroke]).

    Реализация — единая, в общем ядре ``engine.common.normalize``
    (single source of truth; см. там правила высот капов/цифр).
    """
    from ..common.normalize import normalize_cap_digit_heights as _impl

    return _impl(
        glyphs,
        max_cap_to_x_ratio=max_cap_to_x_ratio,
        digit_tolerance=digit_tolerance,
    )
