"""
Растеризация символов шрифта через PyQt6 (QFont / QImage) без внешней зависимости Pillow.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

Point = tuple[float, float]
Stroke = list[Point]


def render_char(
    ttf_path: str | Path,
    char: str,
    *,
    size: int = 120,
    supersample: int = 2,
    pad: int = 2,
    autocrop: bool = True,
) -> tuple[list[list[int]], int, int] | None:
    """Render character to 2D binary bitmap (0/1) via QFont/QImage (Pillow-free)."""
    try:
        from PyQt6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QImage, QPainter
        from PyQt6.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication([])

        font_id = QFontDatabase.addApplicationFont(str(ttf_path))
        if font_id == -1:
            return None
        families = QFontDatabase.applicationFontFamilies(font_id)
        if not families:
            return None

        font_size = size * supersample
        font = QFont(families[0])
        font.setPixelSize(font_size)

        fm = QFontMetrics(font)
        pad_px = pad * supersample
        tw = max(10, fm.horizontalAdvance(char) + 2 * pad_px)
        th = max(10, fm.height() + 2 * pad_px)

        qimg = QImage(tw, th, QImage.Format.Format_Grayscale8)
        qimg.fill(0)
        p = QPainter(qimg)
        p.setFont(font)
        p.setPen(QColor(255, 255, 255))
        p.drawText(pad_px, fm.ascent() + pad_px, char)
        p.end()

        ptr = qimg.bits()
        ptr.setsize(qimg.sizeInBytes())
        bpl = qimg.bytesPerLine()
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((th, bpl))[:, :tw]
        mask = arr > 127
        if not np.any(mask):
            return None

        bitmap = mask.astype(np.int32).tolist()
        return bitmap, (pad_px, pad_px, tw, th)
    except Exception as e:
        logger.debug("render_char exception: %s", e)
        return None


def convert_bitmap_to_strokes(
    bitmap: list[list[int]],
    *,
    min_length_px: float = 6.0,
) -> list[Stroke]:
    """Convert 2D binary bitmap to strokes via pure NumPy skeletonizer."""
    from .skeleton import skeleton_to_strokes
    arr = np.array(bitmap, dtype=bool)
    return skeleton_to_strokes(arr, min_length_px=min_length_px)
