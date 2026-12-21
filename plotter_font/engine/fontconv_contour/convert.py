"""Contour TTF → LFF — thin compatibility facade over ``engine.pipeline``."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable, Sequence

from ..pipeline.batch import convert_font_report
from ..pipeline.config import (
    DEFAULT_CONFIG,
    DOT_COMPONENT_CODES,
    STRICT_CODES,
    STRICT_CONFIG,
    ContourConfig,
    StrictConfig,
)
from ..pipeline.glyph import convert_glyph, convert_glyph_contour
from ..pipeline.normalize_batch import (
    glyph_y_extent as _glyph_y_extent,
    median as _median,
    restore_glyph_proportions as _restore_glyph_proportions,
    uniformize_glyph_widths as _uniformize_glyph_widths,
)
from ..pipeline.roundtrip import load_roundtrip_strokes as _load_roundtrip_strokes
from ..pipeline.straighten import (
    remove_hairpins as _remove_hairpins,
    segment_inside_bitmap as _segment_inside_bitmap,
    straighten_mm as _straighten_mm,
    straighten_polyline as _straighten_polyline,
    straighten_px as _straighten_px,
)

STRAIGHT_TOL_MM = 0.03

__all__ = [
    "ContourConfig",
    "StrictConfig",
    "DEFAULT_CONFIG",
    "STRICT_CONFIG",
    "STRICT_CODES",
    "DOT_COMPONENT_CODES",
    "STRAIGHT_TOL_MM",
    "convert_glyph_contour",
    "convert_glyph",
    "convert_ttf_contour_to_lff_report",
    "_load_roundtrip_strokes",
    "_restore_glyph_proportions",
    "_uniformize_glyph_widths",
    "_median",
    "_glyph_y_extent",
    "_straighten_polyline",
    "_straighten_px",
    "_straighten_mm",
    "_remove_hairpins",
    "_segment_inside_bitmap",
]


def convert_ttf_contour_to_lff_report(
    ttf_path: str | Path,
    output_path: str | Path,
    *,
    font_size: int | None = None,
    lff_em: float = 9.0,
    codepoints: Sequence[int] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
    optimize: bool = True,
    supersample: int = 1,
    normalize_proportions: bool = True,
    config: ContourConfig = DEFAULT_CONFIG,
    flatten_tol: float = 0.3,
    quality: str = "balanced",
    uniform_widths: bool = False,
    parallel: bool = True,
    skeleton=None,
):
    return convert_font_report(
        ttf_path,
        output_path,
        fmt="lff",
        font_size=font_size,
        lff_em=lff_em,
        codepoints=codepoints,
        progress=progress,
        optimize=optimize,
        supersample=supersample,
        normalize_proportions=normalize_proportions,
        uniform_widths=uniform_widths,
        flatten_tol=flatten_tol,
        quality=quality,
        skeleton=skeleton,
        parallel=parallel,
        config=config,
    )
