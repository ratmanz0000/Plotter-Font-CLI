"""Contour glyph config and quality presets for the product pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SkeletonMode = Literal["zs", "grassfire", "gd"]
QualityName = Literal["draft", "balanced", "print", "gd"]

STRAIGHT_TOL_MM = 0.03


@dataclass(frozen=True)
class ContourConfig:
    size: int = 400
    supersample: int = 1
    lff_em: float = 9.0
    spur_min_len: float = 3.0
    spur_max_radius: float = 2.5
    skel_radius: float = 2.5
    bridge_max_gap: float = 2.0
    junction_corridor_max_px: float = 6.0
    trace_min_len: float = 1.0
    refine_radius: float = 0.5
    stabilize_tol_px: float = 0.10
    curve_shift_mm: float = 0.12
    curve_error_mm: float = 0.014
    end_point_tol: float = 1.0
    drop_short_frac: float = 0.04
    sliver_min_frac: float = 0.03
    arc_tol_frac: float = 0.008
    arc_sagitta_frac: float = 0.003
    straight_tol_px: float = 0.6
    straight_tol_mm: float = STRAIGHT_TOL_MM
    min_stroke_mm: float = 0.42
    edge_min_seg_mm: float = 0.12
    edge_cap_points: int = 144
    compress_deviation_mm: float = 0.045
    compress_min_seg_mm: float = 0.15
    compress_max_seg_mm: float = 3.0
    min_turn_deg: float = 28.0
    tooth_amplitude_mm: float = 0.25
    stub_max_len_mm: float = 0.5
    stub_merge_angle_deg: float = 60.0
    endpoint_retrace_max_mm: float = 0.35
    endpoint_retrace_tol_mm: float = 0.05
    skeleton: SkeletonMode = "zs"


DEFAULT_CONFIG = ContourConfig()

STRICT_CODES = frozenset(
    {
        0x0430, 0x0440, 0x0443, 0x0444, 0x0434, 0x0446, 0x0449, 0x0437, 0x044A,
        0x0420, 0x0423, 0x0426, 0x0429, 0x0417, 0x0414, 0x0436,
        0x0067, 0x0070, 0x0071, 0x0079, 0x006A, 0x0066,
    }
)


@dataclass(frozen=True)
class StrictConfig(ContourConfig):
    size: int = 600
    supersample: int = 1
    spur_min_len: float = 2.0
    skel_radius: float = 2.5
    bridge_max_gap: float = 2.0
    trace_min_len: float = 1.0
    refine_radius: float = 0.3
    stabilize_tol_px: float = 0.05
    end_point_tol: float = 1.0
    drop_short_frac: float = 0.012
    sliver_min_frac: float = 0.008
    arc_tol_frac: float = 0.006
    arc_sagitta_frac: float = 0.002
    straight_tol_px: float = 0.7
    straight_tol_mm: float = STRAIGHT_TOL_MM
    min_stroke_mm: float = 0.35
    edge_min_seg_mm: float = 0.08
    edge_cap_points: int = 176
    compress_deviation_mm: float = 0.03
    compress_min_seg_mm: float = 0.09
    compress_max_seg_mm: float = 2.0
    min_turn_deg: float = 22.0
    tooth_amplitude_mm: float = 0.18
    stub_max_len_mm: float = 0.4
    stub_merge_angle_deg: float = 50.0
    endpoint_retrace_max_mm: float = 0.20
    endpoint_retrace_tol_mm: float = 0.03
    skeleton: SkeletonMode = "zs"


STRICT_CONFIG = StrictConfig()

DOT_COMPONENT_CODES = frozenset(
    ord(ch)
    for ch in ".,:;!?\"'`\u00a1\u00bf\u0130\u0401\u0439\u0451ij"
)


@dataclass(frozen=True)
class QualityPreset:
    name: QualityName
    size: int
    supersample: int
    flatten_tol: float
    skeleton: SkeletonMode


QUALITY_PRESETS: dict[QualityName, QualityPreset] = {
    # ZS is the stable product default (fewer pen-ups than grassfire on hand fonts).
    "draft": QualityPreset("draft", 140, 1, 0.35, "zs"),
    "balanced": QualityPreset("balanced", 220, 1, 0.3, "zs"),
    "print": QualityPreset("print", 320, 2, 0.25, "grassfire"),
    # GD = grassfire seed + mild perpendicular ridge snap (experimental).
    "gd": QualityPreset("gd", 220, 1, 0.3, "gd"),
}


def resolve_quality(
    quality: QualityName | str | None = "balanced",
    *,
    font_size: int | None = None,
    supersample: int | None = None,
    flatten_tol: float | None = None,
    skeleton: SkeletonMode | None = None,
) -> tuple[int, int, float, SkeletonMode]:
    """Merge quality preset with explicit overrides."""
    name = (quality or "balanced").lower()
    if name not in QUALITY_PRESETS:
        # Allow quality alias that only selects skeleton=gd
        if name == "gd_ridge":
            name = "gd"
        else:
            name = "balanced"
    preset = QUALITY_PRESETS[name]  # type: ignore[index]
    size = int(font_size) if font_size is not None else preset.size
    ss = int(supersample) if supersample is not None else preset.supersample
    flat = float(flatten_tol) if flatten_tol is not None else preset.flatten_tol
    skel: SkeletonMode = skeleton if skeleton is not None else preset.skeleton
    size = max(120, min(600, size))
    ss = max(1, ss)
    return size, ss, flat, skel
