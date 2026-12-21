"""Extract closed outline contours from TTF/OTF via fontTools pens.

Returns List[Stroke] (each stroke = List[Point]) in font units, Y-up same as
TTF (baseline at 0). No raster yet.
Handles glyf (TrueType quadratic) and CFF (cubic) + composites via glyphSet.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

from fontTools.ttLib import TTFont

Point = tuple[float, float]
Stroke = list[Point]

# ---------- Bezier flatten ----------

def _dist_point_to_line(px, py, x0, y0, x1, y1) -> float:
    dx = x1 - x0
    dy = y1 - y0
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return math.hypot(px - x0, py - y0)
    t = ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    projx = x0 + t * dx
    projy = y0 + t * dy
    return math.hypot(px - projx, py - projy)


def _flat_q(p0, p1, p2, tol: float):
    d = _dist_point_to_line(p1[0], p1[1], p0[0], p0[1], p2[0], p2[1])
    return d <= tol


def _split_q(p0, p1, p2):
    mx0 = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
    mx1 = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    mid = ((mx0[0] + mx1[0]) * 0.5, (mx0[1] + mx1[1]) * 0.5)
    return (p0, mx0, mid), (mid, mx1, p2)


def flatten_quad(p0: Point, p1: Point, p2: Point, tol: float = 0.3) -> list[Point]:
    """Return polyline points including p2, excluding p0 (caller adds)."""
    stack = [(p0, p1, p2)]
    out: list[Point] = []
    # iterative avoiding recursion explosion
    while stack:
        a, b, c = stack.pop()
        if _flat_q(a, b, c, tol):
            out.append(c)
        else:
            left, right = _split_q(a, b, c)
            # push right then left to process left first (LIFO)
            stack.append(right)
            stack.append(left)
            if len(out) + len(stack) > 10000:
                logger.warning("Quadratic flatten limit reached; contour was approximated")
                out.append(c)
                break
    return out


def _flat_c(p0, p1, p2, p3, tol: float):
    d1 = _dist_point_to_line(p1[0], p1[1], p0[0], p0[1], p3[0], p3[1])
    d2 = _dist_point_to_line(p2[0], p2[1], p0[0], p0[1], p3[0], p3[1])
    return max(d1, d2) <= tol


def _split_c(p0, p1, p2, p3):
    m0 = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
    m1 = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    m2 = ((p2[0] + p3[0]) * 0.5, (p2[1] + p3[1]) * 0.5)
    m01 = ((m0[0] + m1[0]) * 0.5, (m0[1] + m1[1]) * 0.5)
    m12 = ((m1[0] + m2[0]) * 0.5, (m1[1] + m2[1]) * 0.5)
    mid = ((m01[0] + m12[0]) * 0.5, (m01[1] + m12[1]) * 0.5)
    left = (p0, m0, m01, mid)
    right = (mid, m12, m2, p3)
    return left, right


def flatten_cubic(p0: Point, p1: Point, p2: Point, p3: Point, tol: float = 0.3) -> list[Point]:
    stack = [(p0, p1, p2, p3)]
    out: list[Point] = []
    while stack:
        a, b, c, d = stack.pop()
        if _flat_c(a, b, c, d, tol):
            out.append(d)
        else:
            left_curve, r = _split_c(a, b, c, d)
            stack.append(r)
            stack.append(left_curve)
            if len(out) + len(stack) > 20000:
                logger.warning("Cubic flatten limit reached; contour was approximated")
                out.append(d)
                break
    return out


# ---------- Pen ----------

from fontTools.pens.basePen import BasePen  # noqa: E402 — тяжёлый импорт после геометрии
from ..common.contour_cleanup import normalize_contours  # noqa: E402

logger = logging.getLogger(__name__)


class OutlinePen(BasePen):
    def __init__(self, glyphSet, tolerance: float = 0.35):  # noqa: N803 — protocol fontTools Pen
        super().__init__(glyphSet)
        self.tol = tolerance
        self.contours: list[Stroke] = []
        self._current: Stroke = []
        self._start: Point | None = None
        self._cur: Point | None = None

    def _moveTo(self, p: Point):  # noqa: N802
        if self._current:
            # previous not closed (shouldn't happen)
            if len(self._current) >= 3:
                self.contours.append(self._current)
        self._current = [p]
        self._start = p
        self._cur = p

    def _lineTo(self, p: Point):  # noqa: N802
        if self._cur is None:
            self._current = [p]
            self._cur = p
            self._start = p
            return
        self._current.append(p)
        self._cur = p

    def _qCurveToOne(self, p1: Point, p2: Point):  # noqa: N802
        if self._cur is None:
            self._cur = p1
        pts = flatten_quad(self._cur, p1, p2, tol=self.tol)
        self._current.extend(pts)
        self._cur = p2

    def _curveToOne(self, p1: Point, p2: Point, p3: Point):  # noqa: N802
        if self._cur is None:
            self._cur = p1
        pts = flatten_cubic(self._cur, p1, p2, p3, tol=self.tol)
        self._current.extend(pts)
        self._cur = p3

    def _closePath(self):  # noqa: N802
        if self._current:
            # ensure closed
            if self._start and self._current[-1] != self._start:
                # close explicitly
                if math.hypot(self._current[-1][0] - self._start[0], self._current[-1][1] - self._start[1]) > 1e-9:
                    self._current.append(self._start)
                else:
                    # already near start, replace last with start for exact match
                    self._current[-1] = self._start
            self.contours.append(self._current)
        self._current = []
        self._cur = None
        self._start = None

    def _endPath(self):  # noqa: N802
        if self._current:
            self.contours.append(self._current)
        self._current = []
        self._cur = None
        self._start = None


def extract_contours(
    ttf_path: str | Path,
    codepoint: int,
    *,
    flatten_tol: float = 0.35,
) -> list[Stroke] | None:
    """Extract outline contours for a unicode codepoint.

    Returns None if glyph missing or empty.
    """
    ttf_path = Path(ttf_path)
    try:
        tt = TTFont(str(ttf_path), lazy=True)
    except Exception as exc:
        logger.warning("Cannot open font %s: %s", ttf_path, exc)
        return None
    try:
        cmap = tt.getBestCmap() or {}
        glyph_set = tt.getGlyphSet()
        return extract_contours_from_glyphset(glyph_set, cmap, codepoint, flatten_tol=flatten_tol)
    finally:
        try:
            tt.close()
        except Exception:
            pass


def extract_contours_from_glyphset(
    glyph_set,
    cmap,
    codepoint: int,
    *,
    flatten_tol: float = 0.35,
) -> list[Stroke] | None:
    """Extract one glyph from an already-open font.

    The converter processes many glyphs, so reusing the font/glyphset avoids
    reparsing the complete TTF/OTF file for every character.
    """
    glyph_name = cmap.get(codepoint)
    if not glyph_name or glyph_name not in glyph_set:
        return None
    pen = OutlinePen(glyph_set, tolerance=flatten_tol)
    try:
        glyph_set[glyph_name].draw(pen)
    except Exception as exc:
        logger.warning("Cannot draw glyph U+%04X: %s", codepoint, exc)
        return None
    contours = pen.contours
    if pen._current:
        contours.append(pen._current)
    if not contours:
        return None
    filtered: list[Stroke] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        xs = [p[0] for p in contour]
        ys = [p[1] for p in contour]
        if (max(xs) - min(xs)) < 1e-6 or (max(ys) - min(ys)) < 1e-6:
            continue
        filtered.append(contour)
    normalized = normalize_contours(filtered, epsilon=max(flatten_tol * 0.08, 0.01))
    return normalized or None
