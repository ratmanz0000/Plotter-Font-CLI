"""Per-glyph contour → centerline conversion."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path

from ..common.raster import outline_bitmap
from ..common.skeleton import (
    _as_binary,
    _bridge_endpoint_gaps,
    _bridge_endpoints_to_stems,
    _extract_dots,
    _fill_holes,
    _prune_spurs,
    _skeleton_radii,
    gd_skeletonize,
    grassfire_skeletonize,
    join_gaps_by_outline,
    join_nearby_strokes,
    normalize_line_thickness,
    skeleton_to_strokes,
)
from ..common.optimize import (
    drop_isolated_stubs,
    filter_strokes,
    order_strokes,
    remove_out_and_back,
    remove_endpoint_retraces,
    remove_overlapping_strokes,
)
from ..common.simplify import cap_points, merge_min_seg
from ..fontconv_contour.outline import extract_contours
from ..fontconv_hybrid.arcs import vectorize_strokes
from ..fontconv_hybrid.centerline import (
    adaptive_resample,
    build_point_cloud,
    compress_route,
    merge_at_junctions,
    merge_stub_into_neighbor,
    refine_by_cloud,
    stabilize_strokes,
)
from ..fontconv_hybrid.routing import GraphEdge, label_graph_edges, route_graph_edges
from .config import (
    DEFAULT_CONFIG,
    DOT_COMPONENT_CODES,
    STRICT_CODES,
    STRICT_CONFIG,
    ContourConfig,
    SkeletonMode,
)
from .straighten import remove_hairpins, straighten_mm, straighten_px
from .rust_centerline import skeletonize_centerline
from . import rust_native

logger = logging.getLogger(__name__)
Point = tuple[float, float]
Stroke = list[Point]
MAX_INK_JOIN_GAP_MM = 0.2


def _segment_inside_ink(
    bitmap: list[list[bool]], a: Point, b: Point, *, tolerance_px: int = 1
) -> bool:
    """Check the complete straight segment against the source ink mask."""
    height = len(bitmap)
    width = len(bitmap[0]) if height else 0
    steps = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) * 1.5)))
    for index in range(steps + 1):
        x = round(a[0] + (b[0] - a[0]) * index / steps)
        y = round(a[1] + (b[1] - a[1]) * index / steps)
        if not (0 <= x < width and 0 <= y < height):
            return False
        if not any(
            bitmap[ny][nx]
            for ny in range(max(0, y - tolerance_px), min(height, y + tolerance_px + 1))
            for nx in range(max(0, x - tolerance_px), min(width, x + tolerance_px + 1))
        ):
            return False
    return True


def _guard_stroke_reduction(
    original: Stroke,
    candidate: Stroke,
    segment_guard: Callable[[Point, Point], bool],
    stroke_guard: Callable[[Stroke], bool] | None = None,
) -> Stroke:
    """Keep a simplified stroke only when every replacement segment stays in ink."""
    if len(candidate) < 2:
        return original
    if stroke_guard is not None:
        if not stroke_guard(candidate):
            return original
        return candidate
    if not all(segment_guard(a, b) for a, b in zip(candidate, candidate[1:])):
        return original
    return candidate


def _outline_strokes(
    contours: list[Stroke],
    lff_em: float,
    *,
    y_origin: float | None = None,
    source_height: float | None = None,
) -> list[Stroke]:
    """Scale source outline contours into the LFF drawing coordinate system."""
    points = [point for contour in contours for point in contour]
    if not points:
        return []
    xmin = min(x for x, _ in points)
    ymin = min(y for _, y in points) if y_origin is None else y_origin
    ymax = max(y for _, y in points)
    height = source_height if source_height is not None else ymax - ymin
    scale = lff_em / max(height, 1e-9)
    result: list[Stroke] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        stroke = [(float((x - xmin) * scale), float((y - ymin) * scale)) for x, y in contour]
        if stroke[0] != stroke[-1]:
            stroke.append(stroke[0])
        result.append(stroke)
    return result


def convert_glyph(
    ttf_path: str | Path,
    code: int,
    *,
    size: int | None = None,
    supersample: int | None = None,
    lff_em: float = 9.0,
    optimize: bool = True,
    flatten_tol: float = 0.3,
    config: ContourConfig | None = None,
    contours: list[Stroke] | None = None,
    skeleton: SkeletonMode | None = None,
    mode: str = "centerline",
    outline_y_origin: float | None = None,
    outline_height: float | None = None,
) -> list[Stroke]:
    if config is None or config is DEFAULT_CONFIG:
        # Штатные пресеты: сложная кириллица получает более консервативный
        # StrictConfig. Явно переданный пользовательский config не должен
        # подменяться (важно для последовательного и параллельного режимов).
        if code in STRICT_CODES:
            config = STRICT_CONFIG
        else:
            config = DEFAULT_CONFIG

    if size is None:
        size = config.size
    if supersample is None:
        supersample = config.supersample
    skel_mode: SkeletonMode = skeleton if skeleton is not None else config.skeleton

    supersample = max(1, int(supersample))
    size = max(80, int(size))

    if contours is None:
        contours = extract_contours(ttf_path, code, flatten_tol=flatten_tol)
    if not contours:
        return []
    if mode == "outline":
        return _outline_strokes(
            contours,
            lff_em,
            y_origin=outline_y_origin,
            source_height=outline_height,
        )
    if mode != "centerline":
        raise ValueError(f"unsupported conversion mode: {mode}")

    raster_size = size
    if code in DOT_COMPONENT_CODES and code not in STRICT_CODES:
        raster_size = max(110, int(size * 0.6))

    rendered = outline_bitmap(contours, size=raster_size, supersample=supersample, pad=6, crop=True)
    if rendered is None:
        return []
    bitmap, scale_px, pad_px, _xmin, _ymin, _xmax, crop_ymax = rendered

    binary = _as_binary(bitmap)
    if not binary:
        return []
    binary = _fill_holes(binary)

    if code in DOT_COMPONENT_CODES:
        dot_max_dim = max(48, int(raster_size * 1.2))
        dot_max_area = int(dot_max_dim * dot_max_dim * 1.2)
        min_fill = 0.35
        if code == ord("."):
            # A few handwriting fonts expose the period with a large outline
            # bbox even though its visible raster mark is a compact dot.
            dot_max_dim = max(dot_max_dim, raster_size * 2)
    else:
        dot_max_dim = max(48, int(raster_size * 0.42))
        dot_max_area = int(dot_max_dim * dot_max_dim * 1.2)
        min_fill = 0.4

    dot_strokes_px: list[Stroke] = []
    if code != ord(","):
        binary, dot_strokes_px = _extract_dots(
            binary,
            max_dim=dot_max_dim,
            max_area=dot_max_area,
            min_fill=min_fill,
            scale=supersample,
            max_aspect=8.0 if code in {ord("."), ord(":")} else 3.0,
        )
    # Never force thicken for GD — merges nearby handwriting strokes.
    binary = normalize_line_thickness(binary, mode="auto", scale=supersample)

    cloud = build_point_cloud(binary)
    if skel_mode == "gd":
        skeleton_bin = gd_skeletonize(
            binary,
            seed="grassfire",
            scale=supersample,
            ensure_thickness=False,
            snap_junctions=False,
        )
    elif skel_mode == "grassfire":
        skeleton_bin = grassfire_skeletonize(binary)
    else:
        skeleton_bin = skeletonize_centerline(binary)
    if skeleton_bin:
        radius = _skeleton_radii(binary, skeleton_bin, config.skel_radius * supersample)
        skeleton_bin = _prune_spurs(
            skeleton_bin,
            min_len=config.spur_min_len * supersample,
            radius=radius,
            max_spur_radius=config.spur_max_radius * supersample,
        )
        skeleton_bin = _bridge_endpoint_gaps(
            skeleton_bin, max_gap=config.bridge_max_gap * supersample, ink_bitmap=binary
        )
        skeleton_bin = _bridge_endpoints_to_stems(
            skeleton_bin,
            binary,
            max_gap=int(round(config.bridge_max_gap * supersample * 1.5)),
        )

    threshold = config.trace_min_len * supersample
    raw = (
        skeleton_to_strokes(
            skeleton_bin,
            min_length_px=threshold,
            scale=supersample,
            junction_corridor_max_px=config.junction_corridor_max_px * supersample,
        )
        if skeleton_bin
        else []
    )

    if not raw and not dot_strokes_px:
        return []

    native_corridor = rust_native.enabled()

    def pixel_corridor_ok(a: Point, b: Point) -> bool:
        if native_corridor:
            return rust_native.segment_inside_ink(bitmap, a, b)
        return _segment_inside_ink(bitmap, a, b)

    raw = straighten_px(raw, tol_px=config.straight_tol_px, inside_check=pixel_corridor_ok)

    source_h = max(max(p[1] for p in contour) for contour in contours) - min(
        min(p[1] for p in contour) for contour in contours
    )
    base_scale_px = (raster_size * supersample) / max(source_h, 1e-9)
    scale_mm = lff_em / float(raster_size * supersample)
    if base_scale_px > 1e-9:
        scale_mm *= base_scale_px / scale_px
    target_px = crop_ymax * scale_px - pad_px
    if target_px <= 0:
        logger.warning("Glyph U+%04X has non-positive crop target; clamping", code)
        target_px = max(1.0, float(pad_px))

    if raw:
        refined_px = refine_by_cloud(raw, cloud, radius=config.refine_radius * supersample)

        def corridor_point(point: Point) -> bool:
            """Keep smoothed samples in or immediately beside source ink."""
            if native_corridor:
                return rust_native.point_in_corridor(bitmap, point[0], point[1])
            x, y = round(point[0]), round(point[1])
            height, width = len(bitmap), len(bitmap[0]) if bitmap else 0
            return any(
                0 <= ny < height
                and 0 <= nx < width
                and bitmap[ny][nx]
                for ny in range(y - 1, y + 2)
                for nx in range(x - 1, x + 2)
            )

        refined_px = stabilize_strokes(
            refined_px,
            smooth_window=5,
            passes=2,
            deviation_tol=max(0.05, config.stabilize_tol_px),
            point_guard=corridor_point,
            segment_guard=pixel_corridor_ok,
        )
        refined_px = straighten_px(
            refined_px, tol_px=config.straight_tol_px * 0.8, inside_check=pixel_corridor_ok
        )
        refined_px = join_nearby_strokes(
            refined_px,
            max_gap=max(2.5, config.bridge_max_gap * supersample),
            segment_guard=pixel_corridor_ok,
        )
        resampled_px: list[Stroke] = []
        for stroke in refined_px:
            candidate = adaptive_resample(
                stroke,
                max_step=6.0 * supersample,
                min_turn_deg=config.min_turn_deg,
            )
            if native_corridor and len(candidate) >= 2:
                inside = rust_native.stroke_inside_all(bitmap, candidate)
            else:
                inside = all(pixel_corridor_ok(a, b) for a, b in zip(candidate, candidate[1:]))
            if inside:
                resampled_px.append(candidate)
            else:
                resampled_px.append(stroke)
        refined_px = resampled_px
    else:
        refined_px = []

    graph_edges_px = label_graph_edges(refined_px, endpoint_tol=config.end_point_tol * supersample)

    tol = config.arc_tol_frac * lff_em
    sagitta = config.arc_sagitta_frac * lff_em

    def corridor_ok(a: Point, b: Point) -> bool:
        ax = a[0] / scale_mm + pad_px
        ay = target_px + pad_px - a[1] / scale_mm
        bx = b[0] / scale_mm + pad_px
        by = target_px + pad_px - b[1] / scale_mm
        if native_corridor:
            return rust_native.segment_inside_ink(bitmap, (ax, ay), (bx, by))
        return _segment_inside_ink(bitmap, (ax, ay), (bx, by))

    def stroke_corridor_all(stroke: Stroke) -> bool:
        """Batch corridor check for a whole mm-space stroke (native only)."""
        px_stroke = [
            (point[0] / scale_mm + pad_px, target_px + pad_px - point[1] / scale_mm)
            for point in stroke
        ]
        return rust_native.stroke_inside_all(bitmap, px_stroke)

    stroke_guard = stroke_corridor_all if native_corridor else None

    fitted_edges: list[GraphEdge] = []
    for edge in graph_edges_px:
        mm = [
            ((x - pad_px) * scale_mm, (target_px + pad_px - y) * scale_mm)
            for x, y in edge.points
        ]
        if len(mm) < 2:
            continue
        if tol > 1e-9 and sagitta > 1e-9:
            candidate = vectorize_strokes([mm], tol=tol, sagitta=sagitta)[0]
            if len(candidate) >= 2:
                if edge.start_point is not None:
                    candidate[0] = (
                        (edge.start_point[0] - pad_px) * scale_mm,
                        (target_px + pad_px - edge.start_point[1]) * scale_mm,
                    )
                if edge.end_point is not None:
                    candidate[-1] = (
                        (edge.end_point[0] - pad_px) * scale_mm,
                        (target_px + pad_px - edge.end_point[1]) * scale_mm,
                    )
            mm = _guard_stroke_reduction(mm, candidate, corridor_ok, stroke_guard=stroke_guard)
        mm = _guard_stroke_reduction(
            mm, merge_min_seg(mm, min_len=config.edge_min_seg_mm), corridor_ok, stroke_guard=stroke_guard
        )
        mm = _guard_stroke_reduction(
            mm, cap_points(mm, max_n=config.edge_cap_points), corridor_ok, stroke_guard=stroke_guard
        )
        if len(mm) >= 2:
            fitted_edges.append(
                GraphEdge(
                    edge_id=edge.edge_id,
                    points=mm,
                    start_node=edge.start_node,
                    end_node=edge.end_node,
                    start_point=mm[0],
                    end_point=mm[-1],
                )
            )

    try:
        routed = route_graph_edges(fitted_edges, max_turn_deg=120.0)
        # Один проход сжатия после очистки. Второй RDP теряет кривизну дуг.
        strokes: list[Stroke] = [list(route.points) for route in routed]
    except Exception as exc:
        logger.debug("routing failed for U+%04X, fallback: %s", code, exc)
        strokes = [e.points for e in fitted_edges]

    strokes = straighten_mm(
        strokes,
        bitmap=bitmap,
        pad=pad_px,
        scale_mm=scale_mm,
        target=target_px,
        tol_mm=config.straight_tol_mm,
    )
    strokes = [
        _guard_stroke_reduction(s, remove_hairpins(s, max_arm_mm=0.15, min_fold_deg=150.0), corridor_ok)
        for s in strokes
    ]
    strokes = [
        compress_route(
            s,
            max_deviation=config.compress_deviation_mm,
            min_segment=config.compress_min_seg_mm,
            max_segment=config.compress_max_seg_mm,
            segment_guard=corridor_ok,
            spike_amplitude=config.tooth_amplitude_mm,
        )
        for s in strokes
    ]

    dot_points: list[Stroke] = []
    for dot in dot_strokes_px:
        # Compact filled components are dots; hollow components are left for
        # normal tracing so a real ring does not turn into a pen tap.
        samples = dot[:-1] if len(dot) > 1 and dot[0] == dot[-1] else dot
        if not samples:
            continue
        cx = sum(x for x, _ in samples) / len(samples)
        cy = sum(y for _, y in samples) / len(samples)
        dot_points.append([(
            (cx - pad_px) * scale_mm,
            (target_px + pad_px - cy) * scale_mm,
        )])

    if optimize and strokes:
        strokes = filter_strokes(strokes, drop_short=config.drop_short_frac * lff_em, em=lff_em)
        strokes = order_strokes(strokes, prefer_dir=True)
        strokes = merge_stub_into_neighbor(
            strokes,
            tol=0.12,
            max_len=config.stub_max_len_mm,
            angle_deg=config.stub_merge_angle_deg,
            segment_guard=corridor_ok,
        )
        _through = True if code in STRICT_CODES else False
        strokes = merge_at_junctions(
            strokes, tol=0.1, through_branch=_through, max_join_angle_deg=120.0, segment_guard=corridor_ok
        )
        min_sliver = config.sliver_min_frac * lff_em
        strokes = [
            s
            for s in strokes
            if sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 for a, b in zip(s, s[1:])) >= min_sliver
        ]
        if code not in STRICT_CODES:
            strokes = drop_isolated_stubs(strokes, em=lff_em, max_len=config.min_stroke_mm)
            strokes = remove_overlapping_strokes(
                strokes, em=lff_em, tol=0.08, min_coverage=0.95, endpoint_tol=0.01
            )
        if code not in STRICT_CODES:
            strokes = remove_out_and_back(strokes, loop_tol=0.15, arm_tol=0.5)
        strokes = filter_strokes(strokes, drop_short=config.drop_short_frac * lff_em, em=lff_em)
        strokes = [
            s
            for s in strokes
            if sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(s, s[1:]))
            >= config.min_stroke_mm
        ]
    if strokes:
        # The generic helper accepts gaps up to 0.5 mm. That is useful for
        # damaged scans, but too permissive for handwritten TTF outlines:
        # nearby independent stems/serifs get connected by a visible diagonal
        # pen line (Hitch Hike: Q, K, f, #). Product output only repairs true
        # micro-breaks; larger gaps remain separate pen strokes.
        strokes = join_gaps_by_outline(
            strokes, corridor_ok, max_gap=MAX_INK_JOIN_GAP_MM
        )
        if optimize and code not in STRICT_CODES:
            strokes = remove_overlapping_strokes(
                strokes, em=lff_em, tol=0.08, min_coverage=0.95, endpoint_tol=0.01
            )
        if optimize:
            strokes = remove_endpoint_retraces(
                strokes,
                max_length=config.endpoint_retrace_max_mm,
                tolerance=config.endpoint_retrace_tol_mm,
            )
    if optimize and config.curve_shift_mm > 0:
        endpoints = {p for s in strokes if s for p in (s[0], s[-1])}
        strokes = [
            _round_centerline(s, endpoints, corridor_ok, config.curve_shift_mm, config.curve_error_mm)
            for s in strokes
        ]
    strokes.extend(dot_points)
    return strokes


def _round_centerline(
    points: Stroke, anchors: set[Point], inside: Callable[[Point, Point], bool],
    shift: float, error: float,
) -> Stroke:
    """Fit tangent quadratic arcs without moving tips, junctions or sharp corners."""
    if len(points) < 3 or error <= 0:
        return points
    out = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:]):
        left, right = math.dist(a, b), math.dist(b, c)
        if b in anchors or min(left, right) < error * 6:
            out.append(b)
            continue
        ux, uy = (a[0] - b[0]) / left, (a[1] - b[1]) / left
        vx, vy = (c[0] - b[0]) / right, (c[1] - b[1]) / right
        # Preserve square corners and reversals.
        if ux * vx + uy * vy >= -0.08:
            out.append(b)
            continue
        bend = math.hypot(ux + vx, uy + vy)
        radius = min(0.49 * min(left, right), 4 * shift / max(bend, 1e-9))
        deviation = radius * bend / 4
        if deviation <= error:
            out.append(b)
            continue
        steps = math.ceil(math.sqrt(deviation / error))
        # Always sample t=0.5, where the corner displacement is bounded by shift.
        steps += steps % 2
        arc = []
        for k in range(steps + 1):
            t = k / steps
            u, v = radius * (1 - t) ** 2, radius * t ** 2
            arc.append((b[0] + u * ux + v * vx, b[1] + u * uy + v * vy))
        if all(inside(p, q) for p, q in zip([out[-1], *arc], [*arc, c])):
            out.extend(arc)
        else:
            out.append(b)
    return [*out, points[-1]]


# Back-compat alias
convert_glyph_contour = convert_glyph
