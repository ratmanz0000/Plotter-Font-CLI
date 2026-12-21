"""Gfont binary writer: ZIP container [header][ZIP] where entry name=decimal codepoint.

Entry format: [header 4x0][floats BE N*8][count BE U32][pen flags N]
Compatible with src/fonts/loaders/gfont.py which auto-detects BE.
Produces baseline_shared layout identical to LFF writer.
"""

from __future__ import annotations

import io
import math
import struct
import zipfile
from pathlib import Path

Point = tuple[float, float]
Stroke = list[Point]


def _median(vals: list[float]) -> float:
    vals = sorted(v for v in vals if math.isfinite(v))
    if not vals:
        return 0.0
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


GlyphDataFlat = list[tuple[int, float, float]]  # (pen,x,y)


def _encode_glyph_entry(pts: GlyphDataFlat) -> bytes:
    """Encode one glyph to gfont entry bytes."""
    if not pts:
        return b""
    if any(not math.isfinite(x) or not math.isfinite(y) or abs(x) > 10000 or abs(y) > 10000
           for _p, x, y in pts):
        raise ValueError("gfont glyph contains non-finite or out-of-range coordinates")
    n = len(pts)
    floats_data = b""
    flags = b""
    for pen, x, y in pts:
        floats_data += struct.pack(">f", float(x))
        floats_data += struct.pack(">f", float(y))
        flags += bytes([int(pen) & 1])
    count_data = struct.pack(">I", n)
    header = b"\x00" * 4
    return header + floats_data + count_data + flags


def _normalize_shared_gfont(
    glyphs: dict[int, list[Stroke]],
    *,
    preserve_x_origin: bool = False,
) -> tuple[dict[int, GlyphDataFlat], float, float, float, float, float, float]:
    """Convert dict[code, strokes Y-up raw] to page-down baseline_shared like gfont loader expects.

    Raw Y-up: bottom y0, top y1.
    Storage for gfont raw: we want loader's _normalize_gfont_shared to produce:
      y_page = y - y0 where y0 = min(all_y) raw, 0=top? Wait gfont loader uses y - y0 directly as page-down.
      Actually gfont loader: all_y raw includes Y in original K-Venjoy coords (baseline ~0, body y≤0 negative? but after fix y0=min -> top?).

    For consistency with LFF shared: we store page-down coordinates directly:
      File stores strokes in final page-down coordinates (top 0) — same as gfont loader's output after normalize.
      Loader will then again do min_y_global + per-glyph min_x.
      But if we store already page-down, double transform needed? Simpler: store as LFF does: Y-up bottom 0, then loader does y - y0.
      However gfont loader does NOT flip Y — it uses y - y0 directly (assumes raw already page-down orientation? Actually it says 0≈верх EM).

    Strategy: Produce glyphs in Y-up bottom 0, then convert to page-down for storage: y_page_storage = (y1 - median_min) + (y_up - median_min)? No.

    Simpler approach: Use same logic as LFF writer _normalize_shared:
      - Store Y-up with bottom 0: y_up = y_raw - y0
      - For gfont file, we want final loader output (page-down) to have top 0.
      - Gfont loader does: y_page_out = y_file - y0_file where y0_file = min(all_y_file).
      - If we store Y-up bottom 0 as file coords, then y0_file = 0, so y_page_out = y_up = y_raw - y0_raw.
      - That would be bottom 0, not top 0. So we need to flip before storage: store y_file = y1_raw - y_raw (top 0 Y-down) mapped to BE floats.
      - Then loader's y0_file = min = 0 (since top smallest), y_page_out = y_file - 0 = y1_raw - y_raw = page-down top 0.

    That's what LFF shared loader does: page-down = y1 - y_raw.

    So for gfont file we store: x' = x - min_x_glyph, y' = y1 - y_raw (page-down top 0).

    baseline_y for loader: median_max? Actually gfont loader's baseline_y = baseline_raw - y0_file where baseline_raw = median max_y body in file coords.
    File coords already page-down, so max_y body is near baseline (since top 0, baseline ~ 70% down). We want baseline_y to be distance from top to baseline in file? Let's compute:
      File y = y1 - y_raw.
      Body's max_y in page-down corresponds to descender bottom? Hmm.
      In gfont existing: baseline_raw = median max_y body letters. Since gfont raw has top 0, baseline is somewhere mid. y - y0 (y0=min top). So baseline_y = median max_y - min_all = ~ typical cap height ~ 600.
      For our case, using file page-down coords: min file =0 (top), max file = y1 - y0 (full EM height). Body letters have max near baseline? Actually descenders go below baseline, so max_y = baseline + descender. But median max of body letters will be around baseline + small. Could use median min instead?

    Let's reuse LFF logic: median_min_raw = median min of body letters in raw Y-up. Baseline in raw = median_min_raw (bottom of body). In page-down, baseline distance from top = y1 - median_min_raw.

    So we compute median_min (raw Y-up) as baseline, median_max as cap top.
    File Y = y1 - y_raw (page-down).
    Then loader's y0 = min(file) = 0 (since y1 raw gives 0), baseline_y = baseline_raw_file - y0_file.
    baseline_raw_file = median file max? File max for body letters = y1 - median_min_raw? Actually min raw (bottom) maps to max file? Wait: raw min = descender bottom small. File y = y1 - raw. So raw min -> file max, raw max -> file min.
    Body letters: raw min = baseline (or lower?), raw max = cap top.
    So file min for body = y1 - raw max (cap top distance from top), file max = y1 - raw min (baseline distance from top + descender? Actually raw min = baseline lower? Let's not overcomplicate.

    We'll just compute baseline_y = y1 - median_min_raw as desired baseline distance from top (like LFF).
    After storage, loader will compute its own baseline_y = median max_y_file - min_file. Let's see what max_y_file for body letters: file max for body = y1 - min_raw_body = y1 - median_min = baseline_top already. So loader's baseline_raw (median max_y body file) = y1 - median_min = baseline_top. Since min_all file =0, baseline_y loader = baseline_top -0 = baseline_top. So it matches desired.

    Therefore store files as page-down top 0, and loader's auto baseline will equal our baseline_top.

    Implementation:
      - Compute y0_raw, y1_raw, median_min_raw, median_max_raw.
      - File normed: per glyph min_x, y_file = y1_raw - y_raw.
      - Baseline_top = y1_raw - median_min_raw.
      - Cap = median_max_raw - median_min_raw.
    """
    if not glyphs:
        return {}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    all_y: list[float] = []
    for strokes in glyphs.values():
        for s in strokes:
            for _x, y in s:
                all_y.append(y)
    if not all_y:
        return {}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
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
    baseline_top = y1 - median_min
    cap_h = median_max - median_min if mins and maxs else (y1 - y0) * 0.75

    normed: dict[int, GlyphDataFlat] = {}
    for code, strokes in glyphs.items():
        if not strokes:
            continue
        xs = [p[0] for s in strokes for p in s]
        min_x = 0.0 if preserve_x_origin else (min(xs) if xs else 0.0)
        flat: GlyphDataFlat = []
        for s in strokes:
            if not s:
                continue
            if len(s) == 1:
                # A one-point component is a real pen dot. Encode an explicit
                # pen-down sample so the runtime loader/generator cannot treat
                # it as a move-only point.
                x, y = s[0]
                flat.extend(((0, x - min_x, y1 - y), (1, x - min_x, y1 - y)))
                continue
            for idx, (x, y) in enumerate(s):
                px = x - min_x
                py = y1 - y  # page-down top 0
                pen = 0 if idx == 0 else 1
                # dedupe <0.01
                if flat:
                    lp, lx, ly = flat[-1]
                    if lp == pen and abs(lx - px) < 0.01 and abs(ly - py) < 0.01:
                        continue
                flat.append((pen, px, py))
        # drop tiny 1-point move-only? keep at least move+draw
        # Ensure first point is pen 0
        if flat:
            # force first pen 0
            p0, x0, y0f = flat[0]
            flat[0] = (0, x0, y0f)
            normed[code] = flat

    return normed, y0, y1, median_min, median_max, baseline_top, cap_h


def write_gfont(
    path: str | Path,
    glyphs: dict[int, list[Stroke]],
    *,
    name: str = "",
    source: str = "",
    creator: str = "TTF-to-GFont contour",
    geometry_mode: str = "centerline",
    advances: dict[int, float] | None = None,
) -> None:
    """Write .gfont file from dict[code, strokes Y-up].

    Strokes are in Y-up mm (same as LFF writer input).
    Internally converts to baseline_shared page-down gfont format.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    preserve_x = bool(advances)
    normed_flat, y0, y1, median_min, median_max, baseline_top, cap_h = _normalize_shared_gfont(
        glyphs, preserve_x_origin=preserve_x
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for code in sorted(normed_flat.keys()):
            pts = normed_flat[code]
            data = _encode_glyph_entry(pts)
            if data:
                info = zipfile.ZipInfo(str(code), date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                zf.writestr(info, data)

    # file = [header][ZIP] — header minimal, original gfont may have some header but loader searches PK
    # Write ZIP directly (loader finds PK 0x50 0x4B at start)
    raw_zip = buf.getvalue()
    # Prepend small header with meta as comment? Loader skips until PK, so we can add header before PK for info
    adv_part = ""
    if advances:
        adv_items = [
            f"{code:04X}:{advances[code]:.4f}"
            for code in sorted(advances)
            if code in normed_flat and math.isfinite(advances[code])
        ]
        if adv_items:
            adv_part = f" ADVANCES:{','.join(adv_items)}"
    header = f"GFONT {name} MODE:{geometry_mode} CREATOR:{creator} BASELINE:{baseline_top:.2f} Y0:{y0:.2f} Y1:{y1:.2f} CAP:{cap_h:.2f}{adv_part} SOURCE:{source}\n".encode("utf-8", "ignore")
    path.write_bytes(header + raw_zip)
