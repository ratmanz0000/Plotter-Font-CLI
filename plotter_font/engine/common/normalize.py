"""Height / proportion normalization shared by TTF->LFF engines.

Single source of truth for the cap/digit height rules that were previously
duplicated. Applied to ``dict[code, list[Stroke]]`` (LFF units, Y-up).

Rules:
  1. Capitals not taller than ``max_cap_to_x_ratio * x-height`` — otherwise
     downscaled to that limit (uniform scale anchored at the baseline).
  2. Digits not taller than capitals; digits above x-height are brought down
     to x-height.
"""

from __future__ import annotations


def _height(strokes: list) -> float:
    ys = [p[1] for s in strokes for p in s]
    return (max(ys) - min(ys)) if ys else 0.0


def _median(vals: list[float]) -> float:
    vals = sorted(v for v in vals if v > 0.05)
    if not vals:
        return 0.0
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def _scale(strokes: list, k: float) -> list:
    # Height-only scaling: keeping X untouched preserves letter widths and
    # inter-letter spacing from the source font proportions.
    baseline = 0.0
    return [
        [(x, baseline + (y - baseline) * k) for x, y in s]
        for s in strokes
    ]


def normalize_cap_digit_heights(
    glyphs: dict,
    *,
    max_cap_to_x_ratio: float = 2.0,
    digit_tolerance: float = 1.05,
) -> dict:
    """Normalize capital/digit heights within ``glyphs`` (code -> strokes)."""
    upper = [
        c for c in glyphs
        if isinstance(c, int) and glyphs[c] and chr(c).isupper() and chr(c).isalpha()
    ]
    lower = [
        c for c in glyphs
        if isinstance(c, int) and glyphs[c] and chr(c).islower() and chr(c).isalpha()
    ]
    digits = [c for c in glyphs if isinstance(c, int) and glyphs[c] and chr(c).isdigit()]

    # x-height: median over letters WITHOUT ascenders/descenders (they would
    # overestimate); fall back to the lower decile of all lowercase.
    x_height_chars = set("acemnorsuvwxz") | set("авегиклмнопстхш")
    xh_sample = [c for c in lower if chr(c) in x_height_chars]
    if len(xh_sample) >= 4:
        x_h = _median([_height(glyphs[c]) for c in xh_sample])
    else:
        hs = sorted(_height(glyphs[c]) for c in lower)
        x_h = hs[max(0, len(hs) * 3 // 10)] if hs else 0.0
    if x_h < 0.1:
        return glyphs

    out = dict(glyphs)
    cap_limit = max_cap_to_x_ratio * x_h
    for c in upper:
        h = _height(out[c])
        if h > cap_limit * 1.02:
            out[c] = _scale(out[c], cap_limit / h)
    cap_max = max((_height(out[c]) for c in upper), default=0.0)
    for c in digits:
        h = _height(out[c])
        # Digits are never larger than capitals.
        if cap_max > 0.0 and h > cap_max:
            out[c] = _scale(out[c], cap_max / h)
        elif h > x_h * digit_tolerance:
            out[c] = _scale(out[c], x_h / h)
    return out
