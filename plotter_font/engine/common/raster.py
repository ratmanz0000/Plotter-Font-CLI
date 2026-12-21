"""Generic outline (closed polygon) → 1-bit bitmap raster with even-odd fill.

Used by:
- svg_outline_to_lff (SVG outlines)
- fontconv_contour (TTF outlines extracted via fontTools pens)

Even-odd via XOR preserves holes O/8/ё.
"""

from __future__ import annotations

import logging

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPolygonF

logger = logging.getLogger(__name__)

Point = tuple[float, float]
Stroke = list[Point]


def _is_area_contour(stroke: Stroke) -> bool:
    # Polygon contours may be normalized without repeating the first point at
    # the end. ImageDraw closes them implicitly, so calculate the closing edge
    # here as well.
    if len(stroke) < 3 or not _has_extent(stroke):
        return False
    area = 0.0
    for i, point in enumerate(stroke):
        nxt = stroke[(i + 1) % len(stroke)]
        area += point[0] * nxt[1] - nxt[0] * point[1]
    return abs(area) > 1e-6


def _has_extent(stroke: Stroke) -> bool:
    if not stroke:
        return False
    xs = [p[0] for p in stroke]
    ys = [p[1] for p in stroke]
    return (max(xs) - min(xs)) > 1e-6 and (max(ys) - min(ys)) > 1e-6


def outline_bitmap(
    contours: list[Stroke],
    *,
    size: int = 320,
    supersample: int = 2,
    pad: int = 4,
    max_width: int = 1024,
    crop: bool = True,
) -> tuple[list[list[int]], float, int, float, float, float, float] | None:
    """Closed contours → binary bitmap + transform info.

    Returns (bitmap, scale, pad_px, xmin, ymin, xmax, ymax) or None.
    bitmap is list[list[int]] 0/1, height first.
    Масштаб оставляем по source_h (как просил пользователь), но добавляем
    crop по ink bbox для ускорения пунктуации (- _ = | , .).
    """
    meaningful = [s for s in contours if _has_extent(s)]
    if not meaningful:
        return None
    closed = [s for s in meaningful if _is_area_contour(s)]
    # allow some open artifacts if most are closed — but require at least one closed
    if not closed:
        return None

    xs = [p[0] for s in closed for p in s]
    ys = [p[1] for s in closed for p in s]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    source_h = max(ymax - ymin, 1e-6)
    scale = (size * supersample) / source_h
    pad_px = pad * supersample
    ink_width = max(1, int(round((xmax - xmin) * scale)))
    width = ink_width + 2 * pad_px
    height = size * supersample + 2 * pad_px

    if width > max_width:
        available = max(1, max_width - 2 * pad_px)
        scale *= available / float(ink_width)
        width = available + 2 * pad_px
        logger.warning("Reducing raster scale for wide outline")

    # safety cap for huge width (dash) — prevent OOM, but keep scale
    # user said keep scale, so we only cap if width huge and would cause slowdown
    # still render full width but crop later; if width > max_width, we still render
    # but skeleton will work on cropped ink area
    qimg = QImage(width, height, QImage.Format.Format_Grayscale8)
    qimg.fill(0)
    p = QPainter(qimg)
    p.setBrush(QBrush(QColor(255, 255, 255)))
    p.setPen(Qt.PenStyle.NoPen)

    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    for contour in closed:
        poly_pts = [
            QPointF(
                (x - xmin) * scale + pad_px,
                (ymax - y) * scale + pad_px,
            )
            for x, y in contour
        ]
        if len(poly_pts) >= 3:
            path.addPolygon(QPolygonF(poly_pts))
    p.drawPath(path)
    p.end()

    ptr = qimg.bits()
    ptr.setsize(qimg.sizeInBytes())
    bpl = qimg.bytesPerLine()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, bpl))[:, :width]
    mask_bool = arr > 127
    if not np.any(mask_bool):
        return None

    bitmap = mask_bool.astype(np.int32).tolist()

    if crop:
        ys, xs = np.where(mask_bool)
        if len(xs) == 0 or len(ys) == 0:
            return None
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        min_x = max(0, min_x - pad_px)
        max_x = min(width - 1, max_x + pad_px)
        min_y = max(0, min_y - pad_px)
        max_y = min(height - 1, max_y + pad_px)
        cropped = [row[min_x : max_x + 1] for row in bitmap[min_y : max_y + 1]]

        new_xmin = xmin + (min_x - pad_px) / scale if scale > 1e-9 else xmin
        new_xmax = xmin + (max_x - pad_px) / scale if scale > 1e-9 else xmax
        new_ymax = ymax - (min_y - pad_px) / scale if scale > 1e-9 else ymax
        new_ymin = ymax - (max_y - pad_px) / scale if scale > 1e-9 else ymin
        return cropped, scale, pad_px, new_xmin, new_ymin, new_xmax, new_ymax

    return bitmap, scale, pad_px, xmin, ymin, xmax, ymax


# legacy name for svg_outline_to_lff compat
_outline_bitmap = outline_bitmap
