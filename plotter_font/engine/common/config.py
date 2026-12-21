"""Unified conversion configuration for the TTF→LFF/GFont facade."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal


@dataclass
class ConversionConfig:
    ttf_path: str | Path
    output_path: str | Path
    font_size: int | None = None
    codepoints: Sequence[int] | None = None
    progress: Callable[[int, int, int], None] | None = None
    optimize: bool = True
    supersample: int | None = None
    normalize_proportions: bool = True
    uniform_widths: bool = False
    lff_em: float = 9.0
    flatten_tol: float | None = None
    format: Literal["lff", "gfont", "svg"] = "lff"
    quality: Literal["draft", "balanced", "print", "gd"] = "balanced"
    skeleton: Literal["zs", "grassfire", "gd"] | None = None
    mode: Literal["centerline", "outline"] = "centerline"
    parallel: bool = False
    # legacy engine override: contour | gfont | hybrid | legacy
    engine: str = "contour"

    def __post_init__(self) -> None:
        if not math.isfinite(self.lff_em) or self.lff_em <= 0:
            raise ValueError("lff_em must be a positive finite number")
        if self.supersample is not None and self.supersample < 1:
            raise ValueError("supersample must be at least 1")
        if self.flatten_tol is not None:
            if not math.isfinite(self.flatten_tol) or not 0.01 <= self.flatten_tol <= 10.0:
                raise ValueError("flatten_tol must be finite and in range 0.01..10")
        if self.engine not in {"hybrid", "contour", "gfont", "legacy"}:
            raise ValueError(f"unsupported conversion engine: {self.engine}")
        if self.format not in {"lff", "gfont", "svg"}:
            raise ValueError(f"unsupported format: {self.format}")
        if self.quality not in {"draft", "balanced", "print", "gd"}:
            raise ValueError(f"unsupported quality: {self.quality}")
        if self.skeleton is not None and self.skeleton not in {"zs", "grassfire", "gd"}:
            raise ValueError(f"unsupported skeleton: {self.skeleton}")
        if self.mode not in {"centerline", "outline"}:
            raise ValueError(f"unsupported conversion mode: {self.mode}")
