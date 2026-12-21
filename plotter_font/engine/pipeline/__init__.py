"""Product TTF → LFF/GFont conversion pipeline (single path).

Stages live here; legacy engines remain under fontconv_* for scripts/tests.
"""

from __future__ import annotations

from .batch import convert_font, convert_font_report
from .config import (
    DEFAULT_CONFIG,
    STRICT_CODES,
    STRICT_CONFIG,
    ContourConfig,
    QualityPreset,
    resolve_quality,
)
from .glyph import convert_glyph, convert_glyph_contour
from .normalize_batch import normalize_batch, uniformize_glyph_widths

__all__ = [
    "ContourConfig",
    "DEFAULT_CONFIG",
    "STRICT_CODES",
    "STRICT_CONFIG",
    "QualityPreset",
    "resolve_quality",
    "convert_glyph",
    "convert_glyph_contour",
    "convert_font",
    "convert_font_report",
    "normalize_batch",
    "uniformize_glyph_widths",
]
