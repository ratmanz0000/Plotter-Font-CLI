"""Default Unicode codepoint selection for TTF -> LFF conversion.

Single source of truth shared by all engines: printable ASCII (32-126) plus
Cyrillic (U+0400-U+04FF). Plus extended punctuation if present: « » – — ‘ ’ “ ” … €.
Determinism: the result is always sorted.
"""

from __future__ import annotations

from collections.abc import Mapping


def default_codepoints(cmap: Mapping[int, str]) -> list[int]:
    codes = [cp for cp in range(32, 127) if cp in cmap]
    codes.extend(cp for cp in range(0x0400, 0x0500) if cp in cmap)
    extra = [0x00AB, 0x00BB, 0x00B0, 0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x20AC, 0x00A0, 0x2016, 0x2116, 0x2212]
    for cp in extra:
        if cp in cmap and cp not in codes:
            codes.append(cp)
    return sorted(set(codes))

