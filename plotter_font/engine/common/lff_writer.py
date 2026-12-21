"""Write LibreCAD Font 1 (.lff) text."""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Sequence

Point = tuple[float, float]
Stroke = list[Point]


def _median(vals: list[float]) -> float:
    vals = sorted(v for v in vals if math.isfinite(v))
    if not vals:
        return 0.0
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def strokes_to_lff_block(
    code: int,
    strokes: Sequence[Stroke],
    *,
    char_hint: str | None = None,
    advance: float | None = None,
) -> list[str]:
    """One glyph → LFF lines (header + stroke rows). Coords already LFF units Y-up."""
    hint = char_hint if char_hint is not None else (chr(code) if 32 <= code < 0x10000 else "")
    if hint and (ord(hint[0]) < 32 or hint[0] in "[]#"):
        hint = ""
    hdr = f"[{code:04X}]"
    if hint:
        hdr += f" {hint}"
    if advance is not None and math.isfinite(advance):
        hdr += f" adv={advance:.4f}"
    lines = [hdr]
    for stroke in strokes:
        if len(stroke) < 1:
            continue
        if any(not math.isfinite(x) or not math.isfinite(y) for x, y in stroke):
            raise ValueError(f"glyph U+{code:04X} contains non-finite coordinates")
        lines.append(";".join(f"{x:.4f},{y:.4f}" for x, y in stroke))
    lines.append("")
    return lines


def _normalize_shared(glyphs: dict[int, list[Stroke]], *, preserve_x_origin: bool = False):
    """Convert dict[code,strokes Y-up] to baseline_shared: X per-glyph →0, Y global.

    Returns (normed_dict, y0, y1, median_min_baseline, median_max_top, baseline_y_top, cap_h)
    - y0 = min all (bottom descender)
    - y1 = max all (top ascender)
    - median_min = median min of body letters (baseline)
    - median_max = median max of body letters (cap top)
    - baseline_y_top = y1 - median_min (distance top to baseline, like gfont _baseline_y)
    - cap_h = median_max - median_min
    File stored as Y-up with bottom 0: y' = y - y0.
    After loader flip (y1_file - y'), top 0 page-down.
    """
    if not glyphs:
        return {}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    all_y: list[float] = []
    for strokes in glyphs.values():
        for s in strokes:
            for _x, y in s:
                all_y.append(y)
    if not all_y:
        return glyphs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    y0 = min(all_y)
    y1 = max(all_y)

    mins: list[float] = []
    maxs: list[float] = []
    for code, strokes in glyphs.items():
        if code not in range(65, 91) and code not in range(97, 123) and not (0x0410 <= code <= 0x044F):
            continue
        if not strokes:
            continue
        ys = [p[1] for s in strokes for p in s]
        if not ys:
            continue
        mins.append(min(ys))
        maxs.append(max(ys))
    median_min = _median(mins) if mins else y0
    median_max = _median(maxs) if maxs else y1
    baseline_from_top = y1 - median_min
    cap_h = median_max - median_min if maxs and mins else (y1 - y0) * 0.75

    normed: dict[int, list[Stroke]] = {}
    for code, strokes in glyphs.items():
        if not strokes:
            continue
        xs = [p[0] for s in strokes for p in s]
        min_x = 0.0 if preserve_x_origin else (min(xs) if xs else 0.0)
        new_strokes: list[Stroke] = []
        for s in strokes:
            ns = [(x - min_x, y - y0) for x, y in s]
            prev = None
            out_pts: list[tuple[float, float]] = []
            for x, y in ns:
                if prev is not None and abs(prev[0] - x) < 0.01 and abs(prev[1] - y) < 0.01:
                    continue
                out_pts.append((x, y))
                prev = (x, y)
            if len(out_pts) >= 1:
                new_strokes.append(out_pts)
        if new_strokes:
            normed[code] = new_strokes

    return normed, y0, y1, median_min, median_max, baseline_from_top, cap_h


def write_lff(
    path: str | Path,
    glyphs: dict[int, list[Stroke]],
    *,
    name: str,
    source: str,
    letter_spacing: float = 3.0,
    word_spacing: float = 6.75,
    line_spacing: float = 1.0,
    creator: str = "TTF-to-LFF skeletonize",
    layout: str = "baseline_shared",
    geometry_mode: str | None = None,
    advances: dict[int, float] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if layout == "baseline_shared":
        preserve_x = bool(advances)
        normed, y0, y1, median_min, median_max, baseline_from_top, cap_h = _normalize_shared(
            glyphs, preserve_x_origin=preserve_x
        )
        out_glyphs = normed
    else:
        out_glyphs = glyphs
        baseline_from_top = 0.0
        y0 = 0.0
        y1 = 0.0
        median_min = 0.0
        median_max = 0.0
        cap_h = 0.0

    out: list[str] = [
        "# Format:            LibreCAD Font 1",
        f"# Creator:           {creator}",
        f"# GeometryMode:      {geometry_mode}" if geometry_mode else "",
        f"# Name:              {name}",
        "# Encoding:          UTF-8",
        f"# LetterSpacing:     {letter_spacing:g}",
        f"# WordSpacing:       {word_spacing:g}",
        f"# LineSpacingFactor: {line_spacing:g}",
        f"# Source:            {source}",
        f"# Layout:            {layout}",
        f"# BaselineY:         {baseline_from_top:.4f}",
        f"# Y0:                {0.0:.4f}",
        f"# Y1:                {(y1 - y0):.4f}",
        f"# BaseLineRaw:       {median_min:.4f}",
        f"# CapTopRaw:         {median_max:.4f}",
        f"# CapHeight:         {cap_h:.4f}",
    ]
    if advances:
        adv_items = [
            f"{code:04X}:{advances[code]:.4f}"
            for code in sorted(advances)
            if code in out_glyphs and math.isfinite(advances[code])
        ]
        if adv_items:
            out.append(f"# Advances:          {','.join(adv_items)}")
    out.append("")

    for code in sorted(out_glyphs):
        try:
            hint = chr(code)
        except ValueError:
            hint = ""
        adv = advances.get(code) if advances else None
        out.extend(strokes_to_lff_block(code, out_glyphs[code], char_hint=hint, advance=adv))
    text = "\n".join(out)
    path.write_text(text + "\n", encoding="utf-8")
