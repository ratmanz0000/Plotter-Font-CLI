"""Unified batch post-normalize for LFF and GFont (identical geometry)."""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Sequence

from ..common.normalize import normalize_cap_digit_heights
from ..fontconv_contour.outline import extract_contours
from .config import DOT_COMPONENT_CODES

Point = tuple[float, float]
Stroke = list[Point]
_HORIZONTAL_MARKS = frozenset((0x002D, 0x005F, 0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212))


def median(vals: list[float]) -> float:
    vals = sorted(v for v in vals if math.isfinite(v))
    if not vals:
        return 0.0
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def glyph_y_extent(ttf_path: str | Path, code: int):
    try:
        conts = extract_contours(ttf_path, code)
        if not conts:
            return None, None
        ys = [p[1] for c in conts for p in c]
        return (min(ys), max(ys)) if ys else (None, None)
    except Exception:
        return None, None


def restore_glyph_proportions(
    glyphs: dict,
    *,
    ttf_path: str | Path,
    em: float = 9.0,
    extents: dict[int, tuple[float, float]] | None = None,
) -> dict:
    """Restore per-glyph vertical proportions relative to the font's cap height."""
    out = dict(glyphs)
    if not out:
        return out

    upper = [
        c for c in out
        if isinstance(c, int) and out[c] and chr(c).isupper() and chr(c).isalpha()
    ]
    heights: dict[int, tuple[float, float]] = {}
    for c in out:
        if not isinstance(c, int) or not out[c]:
            continue
        if extents is not None:
            ymin, ymax = extents.get(c, (None, None))
        else:
            ymin, ymax = glyph_y_extent(ttf_path, c)
        if ymin is None or ymax is None:
            continue
        h = ymax - ymin
        if h < 1e-9:
            continue
        heights[c] = (ymin, ymax)
    if not heights:
        return out

    cap_font = median([heights[c][1] - heights[c][0] for c in upper if c in heights]) if upper else 0.0
    if cap_font < 1e-9:
        fs = [heights[c][1] - heights[c][0] for c in heights]
        cap_font = max(fs) if fs else 0.0
    if cap_font < 1e-9:
        return out

    # Descender test against the FONT baseline (median of source bottoms), not
    # each glyph's own height: a tail deeper than 10% of cap is a real descender
    # (р/у/д/ф/ц/щ/з, p/q/g/y/j, Q) and must keep hanging below the line.
    alpha_mins = [heights[c][0] for c in heights if chr(c).isalpha()]
    base_src = median(alpha_mins) if alpha_mins else 0.0
    desc_thr = base_src - 0.10 * cap_font

    for c, strokes in list(out.items()):
        if not strokes or c not in heights:
            continue
        if c in _HORIZONTAL_MARKS or all(len(stroke) == 1 for stroke in strokes):
            continue
        ymin_f, ymax_f = heights[c]
        glyph_height = ymax_f - ymin_f
        if glyph_height <= 1e-9:
            continue
        # The raster stage fits each glyph to the same height. Undo that
        # per-glyph fit in both axes; otherwise lowercase letters become as
        # tall as capitals and proportional glyph widths are distorted.
        ys_all = [p[1] for s in strokes for p in s]
        bottom_y = min(ys_all)
        top_y = max(ys_all)
        span = top_y - bottom_y
        if span <= 1e-9:
            continue
        src_h = ymax_f - ymin_f
        if src_h <= 1e-9:
            continue
        # A mark such as ° may sit wholly above the source baseline; in that
        # case the baseline lies below the glyph's bounding box.
        frac_below = -ymin_f / src_h
        baseline_y = bottom_y + frac_below * span
        glyph_scale = glyph_height / cap_font
        new_strokes: list[Stroke] = []
        for s in strokes:
            ns = [(p[0] * glyph_scale, (p[1] - baseline_y) * glyph_scale) for p in s]
            new_strokes.append(ns)
        # Letters whose source bottom sits on (or above) the font baseline must
        # have their ink bottom exactly on the output baseline; calligraphic
        # round bottoms (о/е/с/з-без-хвоста) may end slightly above the anchor,
        # so push them down to the line. Real descenders keep their tail below.
        # Singleton dot strokes (ё/й accents, punctuation) stay put — they are
        # floating marks and must not tilt the body.
        if chr(c).isalnum() and ymin_f >= desc_thr:
            body_ys = [p[1] for s in new_strokes if len(s) > 1 for p in s]
            if body_ys:
                min_q = min(body_ys)
                if abs(min_q) > 1e-4:
                    new_strokes = [
                        [(x, y - min_q) for x, y in s]
                        for s in new_strokes
                    ]
        out[c] = new_strokes

    cap_heights = [
        max(p[1] for s in out[c] for p in s) - min(p[1] for s in out[c] for p in s)
        for c in out
        if isinstance(c, int) and out[c] and chr(c).isupper() and chr(c).isalpha() and c in heights
    ]
    if not cap_heights:
        cap_heights = [
            max(p[1] for s in out[c] for p in s) - min(p[1] for s in out[c] for p in s)
            for c in out
            if isinstance(c, int) and out[c] and chr(c).isalpha() and c in heights
        ]
    if not cap_heights:
        cap_heights = [
            max(p[1] for s in out[c] for p in s) - min(p[1] for s in out[c] for p in s)
            for c in out
            if isinstance(c, int) and out[c]
        ]
    cap_heights = [h for h in cap_heights if h > 1e-9]
    if cap_heights:
        cap_heights.sort()
        n = len(cap_heights)
        med_cap = cap_heights[n // 2] if n % 2 else 0.5 * (cap_heights[n // 2 - 1] + cap_heights[n // 2])
        if med_cap > 1e-9:
            norm = em / med_cap
            for c in list(out.keys()):
                if not isinstance(c, int) or not out[c]:
                    continue
                out[c] = [[(p[0] * norm, p[1] * norm) for p in s] for s in out[c]]

    # Horizontal punctuation is almost flat in a TTF (Hitch Hike's hyphen is
    # 407 units wide but only 73 units tall). Converting it in isolation first
    # scales it by its own tiny height, producing a multi-letter-long dash far
    # above/below the baseline. Re-map these marks against the source and
    # output cap-height frames, just like ordinary glyph proportions.
    alpha_codes = [
        c for c, strokes in out.items()
        if isinstance(c, int) and strokes and chr(c).isupper() and chr(c).isalpha()
    ]
    if not alpha_codes:
        alpha_codes = [
            c for c, strokes in out.items()
            if isinstance(c, int) and strokes and chr(c).isalpha()
        ]
    if alpha_codes:
        out_ymins = []
        out_ymaxs = []
        src_ymins = []
        src_ymaxs = []
        for code in alpha_codes:
            pts = [p for stroke in out[code] for p in stroke]
            if not pts:
                continue
            src_extent = extents.get(code) if extents is not None else glyph_y_extent(ttf_path, code)
            if not src_extent or src_extent[0] is None or src_extent[1] is None:
                continue
            out_ymins.append(min(y for _, y in pts))
            out_ymaxs.append(max(y for _, y in pts))
            src_ymins.append(src_extent[0])
            src_ymaxs.append(src_extent[1])
        src_cap_h = median(src_ymaxs) - median(src_ymins)
        out_cap_h = median(out_ymaxs) - median(out_ymins)
        if src_cap_h > 1e-9 and out_cap_h > 1e-9:
            src_cap_min = median(src_ymins)
            out_cap_min = median(out_ymins)
            scale = out_cap_h / src_cap_h
            for code in _HORIZONTAL_MARKS:
                strokes = out.get(code)
                if not strokes:
                    continue
                try:
                    contours = extract_contours(ttf_path, code)
                    src_pts = [p for contour in contours for p in contour]
                except Exception:
                    src_pts = []
                pts = [p for stroke in strokes for p in stroke]
                if not src_pts or not pts:
                    continue
                sx0, sx1 = min(x for x, _ in src_pts), max(x for x, _ in src_pts)
                sy0, sy1 = min(y for _, y in src_pts), max(y for _, y in src_pts)
                cx0, cx1 = min(x for x, _ in pts), max(x for x, _ in pts)
                cy0, cy1 = min(y for _, y in pts), max(y for _, y in pts)
                target_w = (sx1 - sx0) * scale
                target_h = (sy1 - sy0) * scale
                # A skeletonized bar is perfectly flat (zero output height), so
                # only X extent is a hard requirement here; Y keeps ky = 1 and is
                # translated onto the source-derived baseline position.
                if target_w <= 1e-9 or cx1 - cx0 <= 1e-9:
                    continue
                target_y0 = out_cap_min + (sy0 - src_cap_min) * scale
                kx = target_w / (cx1 - cx0)
                ky = target_h / (cy1 - cy0) if cy1 - cy0 > 1e-9 else 1.0
                out[code] = [
                    [
                        (cx0 + (x - cx0) * kx, target_y0 + (y - cy0) * ky)
                        for x, y in stroke
                    ]
                    for stroke in strokes
                ]

            # Dot components are represented as one-point strokes. Their
            # center was initially computed in the glyph's own raster frame;
            # for punctuation this exaggerates both the height and spacing of
            # '.', ':' and similar marks. Re-position singleton strokes from
            # compact source contours in the common cap-height frame.
            for code in DOT_COMPONENT_CODES:
                strokes = out.get(code)
                if not strokes:
                    continue
                # A mixed glyph such as ё, й or i already has its dot in the
                # same raster coordinate frame as its body. Picking the largest
                # source contours here mistakes the body for a dot and moves
                # the real marks into the middle of the letter.
                if any(len(stroke) != 1 for stroke in strokes):
                    continue
                singleton_indexes = [i for i, stroke in enumerate(strokes) if len(stroke) == 1]
                if not singleton_indexes:
                    continue
                try:
                    contours = extract_contours(ttf_path, code)
                except Exception:
                    contours = []
                candidates: list[tuple[float, float, float]] = []
                for contour in contours:
                    if len(contour) < 3:
                        continue
                    xs = [x for x, _ in contour]
                    ys = [y for _, y in contour]
                    width = max(xs) - min(xs)
                    height = max(ys) - min(ys)
                    if width <= 1e-6 or height <= 1e-6:
                        continue
                    aspect = width / height
                    if not 0.2 <= aspect <= 5.0:
                        continue
                    candidates.append((
                        (min(xs) + max(xs)) * 0.5,
                        (min(ys) + max(ys)) * 0.5,
                        width * height,
                    ))
                if len(candidates) < len(singleton_indexes):
                    continue
                # Ignore contour-fragment noise (e.g. LeoHand ':' contains a
                # tiny 2×3-unit fragment besides its two actual dots).
                candidates.sort(key=lambda item: item[2], reverse=True)
                centers = sorted(candidates[:len(singleton_indexes)], key=lambda item: item[1])
                current = sorted(singleton_indexes, key=lambda index: strokes[index][0][1])
                for index, (src_x, src_y, _area) in zip(current, centers):
                    strokes[index] = [(
                        src_x * scale,
                        out_cap_min + (src_y - src_cap_min) * scale,
                    )]
    return out


def glyph_type(code: int) -> str | None:
    ch = chr(code)
    if "0" <= ch <= "9":
        return "digit"
    if ch.isalpha():
        if ch.isupper():
            return "upper"
        if ch.islower():
            return "lower"
    return None


def glyph_width_mm(strokes: Sequence[Stroke]) -> float:
    xs = [p[0] for s in strokes for p in s]
    return (max(xs) - min(xs)) if xs else 0.0


def uniformize_glyph_widths(glyphs: dict, *, min_width: float = 0.3) -> dict:
    """Median width per digit/upper/lower; scale about glyph center X."""
    out = dict(glyphs)
    if not out:
        return out
    by_type: dict[str, list[float]] = {t: [] for t in ("digit", "upper", "lower")}
    for c in out:
        if not isinstance(c, int):
            continue
        t = glyph_type(c)
        if not t or not out[c]:
            continue
        w = glyph_width_mm(out[c])
        if w > min_width:
            by_type[t].append(w)

    targets: dict[str, float] = {}
    for t, ws in by_type.items():
        if not ws:
            continue
        ws.sort()
        n = len(ws)
        targets[t] = ws[n // 2] if n % 2 else 0.5 * (ws[n // 2 - 1] + ws[n // 2])

    for c in out:
        if not isinstance(c, int) or not out[c]:
            continue
        t = glyph_type(c)
        if not t or t not in targets:
            continue
        w = glyph_width_mm(out[c])
        target = targets[t]
        if w <= min_width or target <= min_width:
            continue
        k = target / w
        if abs(k - 1.0) < 1e-6:
            continue
        xs = [p[0] for s in out[c] for p in s]
        x_center = 0.5 * (min(xs) + max(xs))
        out[c] = [
            [(x_center + (p[0] - x_center) * k, p[1]) for p in s]
            for s in out[c]
        ]
    return out


def normalize_batch(
    glyphs: dict,
    *,
    ttf_path: str | Path,
    em: float = 9.0,
    extents: dict[int, tuple[float, float]] | None = None,
    restore_proportions: bool = True,
    cap_digit_heights: bool = True,
    uniform_widths: bool = False,
) -> dict:
    """Single post-pass for LFF and GFont — identical logical geometry."""
    out = dict(glyphs)
    if not out:
        return out
    if restore_proportions:
        out = restore_glyph_proportions(
            out, ttf_path=ttf_path, em=em, extents=extents
        )
    if cap_digit_heights:
        out = normalize_cap_digit_heights(out)
    if uniform_widths:
        out = uniformize_glyph_widths(out)
    return out
