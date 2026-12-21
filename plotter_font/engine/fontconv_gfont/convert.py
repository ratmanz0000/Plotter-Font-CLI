"""TTF outline → gfont — thin facade over ``engine.pipeline``."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable, Sequence

from ..pipeline.batch import convert_font_report
from ..pipeline.config import DEFAULT_CONFIG, ContourConfig

__all__ = [
    "convert_ttf_gfont_to_gfont_report",
]


def convert_ttf_gfont_to_gfont_report(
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
        fmt="gfont",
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
