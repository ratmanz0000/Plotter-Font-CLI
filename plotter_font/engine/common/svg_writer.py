"""SVG single-stroke font writer (SVG 1.1 <font>/<glyph>).

Input: glyphs {code: [[(x,y), ...], ...]} — strokes in Y-up CAD coordinates.
Output: SVG font file compatible with `src.fonts.loaders.svg.load`.
"""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Sequence

Point = tuple[float, float]
Stroke = list[Point]

_ESCAPE = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"}


def _esc(s: str) -> str:
    return "".join(_ESCAPE.get(ch, ch) for ch in s)


def _is_upper(code: int) -> bool:
    try:
        ch = chr(code)
    except ValueError:
        return False
    return ch.isupper() and ch.isalpha()


def _glyph_height(slots: Sequence[Stroke]) -> float:
    ys = [pt[1] for st in slots for pt in st]
    return max(ys) - min(ys) if ys else 0.0


def _emit_d(slots: Sequence[Stroke], digits: int = 2) -> str:
    """Strokes -> 'M x y L x y L x y M x y ...' commands."""
    parts: list[str] = []
    for st in slots:
        if not st:
            continue
        parts.append(f"M {st[0][0]:.{digits}f} {st[0][1]:.{digits}f}")
        for x, y in st[1:]:
            parts.append(f"L {x:.{digits}f} {y:.{digits}f}")
    return " ".join(parts)


def write_svg(
    path: str | Path,
    glyphs: dict[int, list[Stroke]],
    *,
    name: str,
    source: str = "",
    em: int = 1000,
    cap_target_frac: float = 0.7,
    license_text: str = "See the source font for licensing terms",
    creator: str = "P-Plotter svg writer",
    advances: dict[int, float] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 1) target cap height
    cap_target = em * cap_target_frac

    # 2) resample scale: median uppercase height -> cap_target
    caps = [_glyph_height(glyphs[c]) for c in glyphs if _is_upper(c) and glyphs[c]]
    scale = 1.0
    if caps:
        caps.sort()
        median = caps[len(caps) // 2]
        if median > 0:
            scale = cap_target / median

    preserve_x = bool(advances)

    # 3) collect glyph lines
    lines: list[str] = []
    for code in sorted(glyphs):
        if not glyphs[code]:
            continue
        slots: list[Stroke] = []
        for st in glyphs[code]:
            if not st:
                continue
            scaled = [(p[0] * scale, p[1] * scale) for p in st]
            # A path containing only M is not a visible stroke in SVG. Keep
            # the LFF/GFont singleton-dot contract as an explicit zero-length
            # segment, which the SVG loader restores as move + pen-down.
            if len(scaled) == 1:
                scaled.append(scaled[0])
            slots.append(scaled)
        if not slots:
            continue
        xs = [pt[0] for st in slots for pt in st]
        min_x = 0.0 if preserve_x else min(xs)
        shifted = [[(pt[0] - min_x, pt[1]) for pt in st] for st in slots]
        if advances and code in advances and math.isfinite(advances[code]):
            advance = max(0.1, advances[code] * scale)
        elif code == 32:
            advance = em * 0.4
        else:
            advance = max(0.1, max(pt[0] for st in shifted for pt in st))

        uni = _glyph_unicode(code)
        gname = _glyph_name(code)
        lines.append(
            f'<glyph unicode="{uni}" glyph-name="{_esc(gname)}" '
            f'horiz-adv-x="{advance:.1f}" d="{_emit_d(shifted)}" />'
        )

    meta_lines = [
        "<metadata>",
    ] + [f"  <!-- {_esc(m).replace('--', '&#45;&#45;')} -->" for m in [
        f"Font name:               {name}",
        f"License:                 {license_text}",
        f"Creator:                 {creator}",
        f"Source:                  {source}",
        f"Glyphs:                  {len([c for c in glyphs if glyphs[c]])}",
    ]] + ["</metadata>"]

    out = [
        '<?xml version="1.0" encoding="UTF-8" ?>',
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1">',
        "",
        *meta_lines,
        "",
        "<defs>",
        f'<font id="{_esc(name)}" horiz-adv-x="{em * 0.5:.1f}">',
        "<font-face",
        f'font-family="{_esc(name)}"',
        f'units-per-em="{em}"',
        f'ascent="{int(em * 0.8)}"',
        f'descent="{-int(em * 0.2)}"',
        f'cap-height="{int(cap_target)}"',
        "/>",
        f'<missing-glyph horiz-adv-x="{em * 0.5:.1f}" />',
        *lines,
        "</font>",
        "</defs>",
        "</svg>",
    ]
    path.write_text("\n".join(out), encoding="utf-8")


def _glyph_unicode(code: int) -> str:
    if code == 32:
        return " "
    return f"&#x{code:X};"


def _glyph_name(code: int) -> str:
    try:
        ch = chr(code)
    except ValueError:
        return f"uni{code:04X}"
    if ch.isalnum():
        return ch
    return f"uni{code:04X}"
