"""Corridor-aware polyline straighten / hairpin removal."""

from __future__ import annotations

import math

from ..fontconv_hybrid._geom import point_seg_dist
from .config import STRAIGHT_TOL_MM

Point = tuple[float, float]
Stroke = list[Point]


def segment_inside_bitmap(
    a_mm: Point,
    b_mm: Point,
    bitmap: list[list[int]],
    pad: int,
    scale_mm: float,
    target: float,
    samples: int | None = None,
    radius: int = 1,
) -> bool:
    if not bitmap or scale_mm <= 1e-9:
        return True
    h = len(bitmap)
    w = len(bitmap[0]) if h else 0
    if w == 0:
        return True
    if samples is None:
        pixel_distance = math.hypot(b_mm[0] - a_mm[0], b_mm[1] - a_mm[1]) / scale_mm
        samples = max(10, int(math.ceil(pixel_distance * 1.5)))
    samples = max(1, int(samples))
    for s in range(samples + 1):
        t = s / samples
        mx = a_mm[0] + (b_mm[0] - a_mm[0]) * t
        my = a_mm[1] + (b_mm[1] - a_mm[1]) * t
        px = int(round(mx / scale_mm + pad))
        py = int(round(target + pad - my / scale_mm))
        if not (0 <= py < h and 0 <= px < w):
            return False
        if bitmap[py][px]:
            continue
        found = False
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny = py + dy
                nx = px + dx
                if 0 <= ny < h and 0 <= nx < w and bitmap[ny][nx]:
                    found = True
                    break
            if found:
                break
        if not found:
            return False
    return True


def straighten_polyline(
    points: list[Point],
    tol: float,
    inside_check=None,
) -> list[Point]:
    if len(points) < 3:
        return list(points)
    out = [points[0]]
    anchor_orig = 0
    i = 1
    while i < len(points) - 1:
        nxt = i + 1
        max_dev = 0.0
        bad = False
        for k in range(anchor_orig + 1, nxt):
            d = point_seg_dist(points[k], points[anchor_orig], points[nxt])
            if d > max_dev:
                max_dev = d
            if max_dev > tol:
                bad = True
                break
        if not bad and inside_check is not None:
            if not inside_check(points[anchor_orig], points[nxt]):
                bad = True
        if not bad:
            i += 1
        else:
            out.append(points[i])
            anchor_orig = i
            i += 1
    out.append(points[-1])
    return out


def straighten_px(strokes: list[Stroke], tol_px: float = 0.7, inside_check=None) -> list[Stroke]:
    return [straighten_polyline(s, tol=tol_px, inside_check=inside_check) for s in strokes]


def straighten_mm(
    strokes: list[Stroke],
    bitmap: list[list[int]] | None,
    pad: int,
    scale_mm: float,
    target: float,
    tol_mm: float = STRAIGHT_TOL_MM,
) -> list[Stroke]:
    if bitmap is None or tol_mm <= 0:
        return [straighten_polyline(s, tol=tol_mm) for s in strokes]

    def chk(a, b):
        return segment_inside_bitmap(a, b, bitmap, pad, scale_mm, target, radius=1)

    return [straighten_polyline(s, tol=tol_mm, inside_check=chk) for s in strokes]


def remove_hairpins(
    stroke: Stroke,
    max_arm_mm: float = 0.15,
    min_fold_deg: float = 150.0,
) -> Stroke:
    if len(stroke) < 3:
        return list(stroke)
    out = [stroke[0]]
    i = 1
    while i < len(stroke) - 1:
        a = out[-1]
        b = stroke[i]
        c = stroke[i + 1]
        ab = math.hypot(b[0] - a[0], b[1] - a[1])
        bc = math.hypot(c[0] - b[0], c[1] - b[1])
        if ab <= max_arm_mm and bc <= max_arm_mm:
            ux = a[0] - b[0]
            uy = a[1] - b[1]
            vx = c[0] - b[0]
            vy = c[1] - b[1]
            ul = math.hypot(ux, uy)
            vl = math.hypot(vx, vy)
            if ul > 1e-9 and vl > 1e-9:
                dot = (ux * vx + uy * vy) / (ul * vl)
                dot = max(-1.0, min(1.0, dot))
                ang = math.degrees(math.acos(dot))
                if ang >= min_fold_deg:
                    i += 1
                    continue
        out.append(b)
        i += 1
    out.append(stroke[-1])
    return out
