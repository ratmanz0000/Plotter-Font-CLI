"""Structured conversion results shared by the TTF->LFF facade.

Replaces the implicit "(converted, failed) aggregate + logs" model with a
per-glyph outcome, so callers/UI/tests can distinguish a real error from a
glyph that is absent in the font or renders no ink.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GlyphStatus(str, Enum):
    OK = "ok"                # converted to >=1 stroke
    BLANK = "blank"          # declared in cmap but produced no ink
    MISSING = "missing"      # requested but absent from the font cmap
    ERROR = "error"          # raised during conversion


@dataclass(frozen=True)
class GlyphResult:
    code: int
    status: GlyphStatus
    error: str | None = None


@dataclass
class ConversionResult:
    ttf_path: str
    output_path: str | None = None
    converted: int = 0
    failed: int = 0
    glyphs: dict = field(default_factory=dict)      # code -> list[Stroke]
    per_glyph: list = field(default_factory=list)   # list[GlyphResult]

    @property
    def missing_count(self) -> int:
        return sum(1 for r in self.per_glyph if r.status is GlyphStatus.MISSING)

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.per_glyph if r.status is GlyphStatus.ERROR)

    @property
    def blank_count(self) -> int:
        return sum(1 for r in self.per_glyph if r.status is GlyphStatus.BLANK)

    @property
    def non_ok_count(self) -> int:
        return sum(1 for r in self.per_glyph if r.status is not GlyphStatus.OK)

    def as_legacy_tuple(self) -> tuple[int, int]:
        """Backward-compatible ``(converted, failed)`` aggregate."""
        return self.converted, self.failed
