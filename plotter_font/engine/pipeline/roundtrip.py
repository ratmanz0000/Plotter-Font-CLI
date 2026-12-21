"""Optional GFRS lossless centerlines embedded by gfont_to_ttf.py."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fontTools.ttLib import TTFont

logger = logging.getLogger(__name__)
Point = tuple[float, float]
Stroke = list[Point]


def load_roundtrip_strokes(
    ttf_path: str | Path,
) -> dict[int, list[Stroke]] | None:
    try:
        font = TTFont(str(ttf_path), lazy=True)
        table = font.get("GFRS")
        data = getattr(table, "data", None)
        font.close()
        if not data:
            return None
        payload = json.loads(bytes(data).decode("utf-8"))
        baseline = float(payload["baseline_y"])
        result: dict[int, list[Stroke]] = {}
        for raw_code, raw_points in payload.get("glyphs", {}).items():
            code = int(raw_code)
            pts = [
                (int(p[0]), float(p[1]), baseline - float(p[2]))
                for p in raw_points
                if len(p) == 3
            ]
            if pts:
                strokes: list[Stroke] = []
                current: Stroke = []
                for pen, x, y in pts:
                    if pen == 0 and current:
                        if len(current) >= 2:
                            strokes.append(current)
                        current = []
                    current.append((x, y))
                if len(current) >= 2:
                    strokes.append(current)
                if strokes:
                    result[code] = strokes
        return result or None
    except Exception as exc:
        logger.debug("Ignoring invalid GFRS metadata in %s: %s", ttf_path, exc)
        return None
