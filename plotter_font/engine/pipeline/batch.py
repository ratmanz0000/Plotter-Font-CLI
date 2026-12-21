"""Font-level batch conversion: TTF → LFF or GFont via product pipeline."""

from __future__ import annotations

import logging
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Literal
from collections.abc import Callable, Sequence

from fontTools.ttLib import TTFont

from ..common.codepoints import default_codepoints
from ..common.lff_writer import write_lff
from ..common.result import ConversionResult, GlyphResult, GlyphStatus
from ..common.svg_writer import write_svg
from ..fontconv_contour.outline import extract_contours_from_glyphset
from ..fontconv_gfont.gfont_writer import write_gfont
from .config import DEFAULT_CONFIG, ContourConfig, SkeletonMode, resolve_quality
from .glyph import convert_glyph
from .normalize_batch import normalize_batch
from .roundtrip import load_roundtrip_strokes

logger = logging.getLogger(__name__)
Point = tuple[float, float]
Stroke = list[Point]
OutFormat = Literal["lff", "gfont", "svg"]

# Cyrillic ё/Ё synthesis: when the source cmap lacks them, build the glyph
# from the base letter (е/Е) plus two dots spread across the letter width and
# slightly above the cap (≈12% of glyph height).
_SYNTH_UMLAUT = {0x0401: 0x0415, 0x0451: 0x0435}


def _synthesize_umlaut_glyphs(
    glyphs: dict[int, list[Stroke]],
    allowed: set[int] | None = None,
) -> set[int]:
    """Синтез ё/Ё из е/Е + двух точек над буквой.

    Returns the set of codes that were synthesized in this call (absent
    before, or degraded dot-only glyphs rebuilt from the base letter).
    """
    synthesized: set[int] = set()
    for yo_code, base_code in _SYNTH_UMLAUT.items():
        if allowed is not None and yo_code not in allowed:
            continue
        base_strokes = glyphs.get(base_code)
        if not base_strokes:
            continue
        # Build from the base letter when the source cmap lacks ё/Ё or when
        # conversion degraded the glyph to dot-only singletons (no body stroke).
        existing = glyphs.get(yo_code)
        rebuilt = False
        if existing and any(len(s) > 1 for s in existing):
            # Native accents can be short curves rather than singleton dots.
            # Do not manufacture extra marks on a usable source glyph.
            continue
        body = [list(s) for s in base_strokes]
        rebuilt = True
        xs = [p[0] for s in body for p in s]
        ys = [p[1] for s in body for p in s]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        if width <= 1e-4 or height <= 1e-4:
            continue
        center_x = min(xs) + width * 0.5
        # Writers consume Y-up coordinates (letters above baseline, y grows
        # upward): the dots must go ABOVE the letter top.
        dot_y = max(ys) + height * 0.12
        sep = width * 0.25
        strokes = body
        dot_count = sum(1 for s in strokes if len(s) == 1)
        if dot_count < 2:
            strokes = [s for s in strokes if len(s) > 1]
            strokes.append([(center_x - sep, dot_y)])
            strokes.append([(center_x + sep, dot_y)])
            rebuilt = True
        if rebuilt:
            glyphs[yo_code] = strokes
            synthesized.add(yo_code)
    return synthesized


def _pool_allowed() -> bool:
    """ProcessPool is opt-in: fragile under Windows GUI + PyInstaller spawn."""
    if os.environ.get("P_PLOTTER_NO_POOL") == "1":
        return False
    # Explicit enable only — default sequential avoids BrokenProcessPool in UI.
    if os.environ.get("P_PLOTTER_POOL") != "1":
        return False
    if getattr(sys, "frozen", False):
        # Frozen EXE needs freeze_support + careful packaging; keep off by default.
        return False
    return True


def _worker_convert_glyph(payload: tuple) -> tuple[int, list[Stroke] | None, str | None]:
    """Top-level picklable worker for ProcessPool (Windows spawn-safe)."""
    (
        code,
        contours,
        size,
        supersample,
        lff_em,
        optimize,
        flatten_tol,
        skeleton,
        mode,
        outline_y_origin,
        outline_height,
        ttf_path_str,
        config,
    ) = payload
    try:
        strokes = convert_glyph(
            ttf_path_str,
            code,
            size=size,
            supersample=supersample,
            lff_em=lff_em,
            optimize=optimize,
            flatten_tol=flatten_tol,
            skeleton=skeleton,
            mode=mode,
            outline_y_origin=outline_y_origin,
            outline_height=outline_height,
            contours=contours,
            config=config,
        )
        return code, strokes, None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def _convert_codes_sequential(
    *,
    codes: list[int],
    report: ConversionResult,
    ttf_path: Path,
    size: int,
    ss: int,
    lff_em: float,
    optimize: bool,
    flat: float,
    config: ContourConfig,
    source_contours: dict[int, list[Stroke]],
    skel: SkeletonMode,
    mode: str,
    outline_y_origin: float | None,
    outline_height: float | None,
    roundtrip_strokes: dict[int, list[Stroke]] | None,
    progress: Callable[[int, int, int], None] | None,
) -> None:
    for idx, code in enumerate(codes, start=1):
        if progress:
            progress(code, idx, len(codes))
        try:
            if roundtrip_strokes is not None and code in roundtrip_strokes:
                strokes = roundtrip_strokes[code]
            else:
                strokes = convert_glyph(
                    ttf_path,
                    code,
                    size=size,
                    supersample=ss,
                    lff_em=lff_em,
                    optimize=optimize,
                    flatten_tol=flat,
                    # None survives process serialization and lets the glyph
                    # choose the built-in strict preset for complex letters.
                    config=None if config is DEFAULT_CONFIG else config,
                    contours=source_contours.get(code),
                    skeleton=skel,
                    mode=mode,
                    outline_y_origin=outline_y_origin,
                    outline_height=outline_height,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("pipeline U+%04X %r: %s", code, chr(code), exc)
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.ERROR, error=str(exc)))
            report.failed += 1
            continue
        if strokes:
            report.glyphs[code] = strokes
            report.converted += 1
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.OK))
        elif code != 32:
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.BLANK))


def _apply_pool_results(
    *,
    codes: list[int],
    report: ConversionResult,
    results: dict[int, tuple[list[Stroke] | None, str | None]],
) -> None:
    for code in codes:
        strokes, err = results.get(code, (None, "missing result"))
        if err is not None and strokes is None:
            logger.warning(
                "pipeline U+%04X %r: %s",
                code,
                chr(code) if code < 0x110000 else "?",
                err,
            )
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.ERROR, error=err))
            report.failed += 1
            continue
        if strokes:
            report.glyphs[code] = strokes
            report.converted += 1
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.OK))
        elif code != 32:
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.BLANK))



def convert_font_report(
    ttf_path: str | Path,
    output_path: str | Path,
    *,
    fmt: OutFormat = "lff",
    extra_formats: Sequence[str] | None = None,
    font_size: int | None = None,
    lff_em: float = 9.0,
    codepoints: Sequence[int] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
    optimize: bool = True,
    supersample: int | None = None,
    normalize_proportions: bool = True,
    uniform_widths: bool = False,
    flatten_tol: float | None = None,
    quality: str = "balanced",
    skeleton: SkeletonMode | None = None,
    mode: str = "centerline",
    parallel: bool = False,
    config: ContourConfig = DEFAULT_CONFIG,
) -> ConversionResult:
    ttf_path = Path(ttf_path)
    output_path = Path(output_path)
    if mode not in {"centerline", "outline"}:
        raise ValueError(f"unsupported conversion mode: {mode}")
    size, ss, flat, skel = resolve_quality(
        quality,
        font_size=font_size,
        supersample=supersample,
        flatten_tol=flatten_tol,
        skeleton=skeleton,
    )
    if not math.isfinite(float(flat)) or not 0.01 <= float(flat) <= 10.0:
        raise ValueError("flatten_tol must be finite and in range 0.01..10")

    try:
        font = TTFont(str(ttf_path), lazy=True)
        cmap = font.getBestCmap() or {}
        glyph_set = font.getGlyphSet()

        if codepoints is None:
            codes = default_codepoints(cmap)
            missing_codes: list[int] = []
        else:
            requested = list(dict.fromkeys(int(c) for c in codepoints))
            codes = [c for c in requested if c in cmap]
            missing_codes = [c for c in requested if c not in cmap]

        source_contours: dict[int, list[Stroke]] = {}
        source_extents: dict[int, tuple[float, float]] = {}
        source_x_extents: dict[int, tuple[float, float]] = {}
        source_advances: dict[int, float] = {}
        hmtx = font.get("hmtx")
        metrics = getattr(hmtx, "metrics", {}) if hmtx else {}
        for code in codes:
            contours = extract_contours_from_glyphset(
                glyph_set, cmap, code, flatten_tol=flat
            )
            if contours:
                source_contours[code] = contours
                source_extents[code] = (
                    min(p[1] for c in contours for p in c),
                    max(p[1] for c in contours for p in c),
                )
                source_x_extents[code] = (
                    min(p[0] for c in contours for p in c),
                    max(p[0] for c in contours for p in c),
                )
            if metrics and code in cmap:
                gname = cmap[code]
                if gname in metrics:
                    adv, _lsb = metrics[gname]
                    source_advances[code] = float(adv)
        font.close()
    except Exception as exc:
        raise RuntimeError(f"Не удалось открыть шрифт {ttf_path}: {exc}") from exc

    outline_y_origin = None
    outline_height = None
    if mode == "outline" and source_extents:
        outline_y_origin = min(y0 for y0, _ in source_extents.values())
        outline_y_max = max(y1 for _, y1 in source_extents.values())
        outline_height = outline_y_max - outline_y_origin

    roundtrip_strokes = load_roundtrip_strokes(ttf_path)
    report = ConversionResult(ttf_path=str(ttf_path), output_path=str(output_path))

    use_pool = (
        parallel
        and roundtrip_strokes is None
        and len(codes) >= 8
        and _pool_allowed()
    )
    workers = min(4, max(1, (os.cpu_count() or 2) - 1)) if use_pool else 1
    pool_ok = False

    if use_pool and workers > 1:
        payloads = [
            (
                code,
                source_contours.get(code),
                size,
                ss,
                lff_em,
                optimize,
                flat,
                skel,
                mode,
                outline_y_origin,
                outline_height,
                str(ttf_path),
                None if config is DEFAULT_CONFIG else config,
            )
            for code in codes
        ]
        try:
            done = 0
            results: dict[int, tuple[list[Stroke] | None, str | None]] = {}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_worker_convert_glyph, p): p[0] for p in payloads}
                for fut in as_completed(futures):
                    try:
                        code, strokes, err = fut.result()
                    except (BrokenProcessPool, EOFError, OSError) as exc:
                        raise BrokenProcessPool(str(exc)) from exc
                    results[code] = (strokes, err)
                    done += 1
                    if progress:
                        progress(code, done, len(codes))
            _apply_pool_results(codes=codes, report=report, results=results)
            pool_ok = True
        except (BrokenProcessPool, EOFError, OSError, RuntimeError) as exc:
            logger.warning(
                "ProcessPool failed (%s); falling back to sequential conversion",
                exc,
            )
            report.glyphs.clear()
            report.per_glyph.clear()
            report.converted = 0
            report.failed = 0

    if not pool_ok:
        _convert_codes_sequential(
            codes=codes,
            report=report,
            ttf_path=ttf_path,
            size=size,
            ss=ss,
            lff_em=lff_em,
            optimize=optimize,
            flat=flat,
            config=config,
            source_contours=source_contours,
            skel=skel,
            mode=mode,
            outline_y_origin=outline_y_origin,
            outline_height=outline_height,
            roundtrip_strokes=roundtrip_strokes,
            progress=progress,
        )
    # MISSING: track in per_glyph only — not counted as failed (hybrid/e2e contract)
    for code in missing_codes:
        report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.MISSING))
    if missing_codes:
        logger.info("pipeline: %d requested codepoint(s) absent from cmap", len(missing_codes))

    if normalize_proportions and mode != "outline" and report.glyphs and roundtrip_strokes is None:
        report.glyphs = normalize_batch(
            report.glyphs,
            ttf_path=ttf_path,
            em=lff_em,
            extents=source_extents,
            restore_proportions=True,
            cap_digit_heights=False,
            uniform_widths=uniform_widths,
        )

    if report.glyphs:
        requested_codes: set[int] | None
        if codepoints is None:
            requested_codes = None
        else:
            requested_codes = set(codes) | set(missing_codes)
        synthesized = _synthesize_umlaut_glyphs(report.glyphs, allowed=requested_codes)
        for yo_code in synthesized:
            previous = [r for r in report.per_glyph if r.code == yo_code]
            if any(r.status == GlyphStatus.ERROR for r in previous):
                report.failed -= 1
            report.per_glyph = [r for r in report.per_glyph if r.code != yo_code]
            report.per_glyph.append(GlyphResult(code=yo_code, status=GlyphStatus.OK))
        report.converted = len(report.glyphs)

    if report.glyphs:
        if fmt == "gfont":
            invalid = [
                code for code, strokes in report.glyphs.items()
                if any(
                    not math.isfinite(x) or not math.isfinite(y) or abs(x) > 10000 or abs(y) > 10000
                    for stroke in strokes for x, y in stroke
                )
            ]
        else:
            invalid = [
                code for code, strokes in report.glyphs.items()
                if any(not math.isfinite(x) or not math.isfinite(y)
                       for stroke in strokes for x, y in stroke)
            ]
        for code in invalid:
            report.glyphs.pop(code, None)
            report.converted -= 1
            report.failed += 1
            report.per_glyph = [r for r in report.per_glyph if r.code != code]
            report.per_glyph.append(
                GlyphResult(code=code, status=GlyphStatus.ERROR, error="invalid output coordinates")
            )
        if not report.glyphs:
            return report

        glyph_advances: dict[int, float] = {}
        # Per-glyph X-shift from the source bbox: keeps the pen's first point
        # near the letter's true ink start (origin alignment). Width scaling is
        # NOT applied here — see the global scale below.
        for code, strokes in list(report.glyphs.items()):
            if not strokes:
                continue
            xs = [p[0] for s in strokes for p in s]
            if not xs:
                continue
            glyph_w = max(xs) - min(xs)
            if code in source_x_extents:
                xmin_ttf, xmax_ttf = source_x_extents[code]
                ink_w_ttf = xmax_ttf - xmin_ttf
                if ink_w_ttf > 1e-4 and glyph_w > 1e-4:
                    scale_x = glyph_w / ink_w_ttf
                    cur_min_x = min(xs)
                    target_min_x = xmin_ttf * scale_x
                    shift_x = target_min_x - cur_min_x
                    report.glyphs[code] = [
                        [(x + shift_x, y) for x, y in s]
                        for s in strokes
                    ]

        # Global advance scale: median of converted-ink/source-ink ratios over
        # the whole glyph set. Used as the clamp center for the per-glyph
        # factor below and as a fallback when a glyph has no source extent.
        per_glyph_scale: dict[int, float] = {}
        scale_candidates = []
        for code, strokes in report.glyphs.items():
            if code not in source_advances or code not in source_x_extents:
                continue
            xs = [p[0] for s in strokes for p in s]
            glyph_w = max(xs) - min(xs)
            xmin_ttf, xmax_ttf = source_x_extents[code]
            ink_w_ttf = xmax_ttf - xmin_ttf
            if ink_w_ttf > 1e-4 and glyph_w > 1e-4:
                per_glyph_scale[code] = glyph_w / ink_w_ttf
                scale_candidates.append(glyph_w / ink_w_ttf)
        if scale_candidates:
            scale_candidates.sort()
            mid = len(scale_candidates) // 2
            adv_scale = (
                scale_candidates[mid]
                if len(scale_candidates) % 2
                else (scale_candidates[mid - 1] + scale_candidates[mid]) * 0.5
            )
        else:
            adv_scale = 1.0

        for code, strokes in report.glyphs.items():
            if not strokes:
                continue
            xs = [p[0] for s in strokes for p in s]
            glyph_w = max(xs) - min(xs)
            if code in source_advances and source_advances[code] > 1e-4:
                # Per-glyph factor reproduces the SOURCE ink/advance ratio for
                # every letter exactly (dense cursive skeletonizes with
                # per-glyph width variance, so a flat median leaves overlap).
                # Clamped to ±60% of the global median so one anomalously wide
                # or narrow skeleton cannot open a gap or crush a neighbour.
                factor = per_glyph_scale.get(code, adv_scale)
                factor = max(adv_scale * 0.4, min(factor, adv_scale * 2.5))
                adv_lff = source_advances[code] * factor
                if glyph_w > 1e-4 and code in source_x_extents:
                    # Tighten overhanging capitals/swashes so next letter sits
                    # closer under the hat; bounded to ≤15% relative to the
                    # glyph's own ink width.
                    xmin_ttf, xmax_ttf = source_x_extents[code]
                    ink_w_ttf = xmax_ttf - xmin_ttf
                    overhang = xmax_ttf - source_advances[code]
                    if overhang > 0 and ink_w_ttf > 1e-4:
                        tighten = max(0.85, min(1.0, 1.0 - 0.25 * (overhang / ink_w_ttf)))
                        adv_lff *= tighten
                # Lower bound only: guard against zero-width glyphs. The upper
                # bound was dropped — it squeezed genuine wide letters (Ш/Щ/Ж/
                # W/M) into an artificially narrow advance.
                adv_lff = max(0.2 * glyph_w, adv_lff)
                glyph_advances[code] = round(adv_lff, 4)
            elif glyph_w > 1e-4:
                glyph_advances[code] = round(glyph_w, 4)

        # Singleton punctuation dots have zero geometry width by design. Keep
        # their true TTF advance instead of falling back to zero-width spacing.
        # Infer output units from the non-degenerate glyphs converted in this
        # same batch; this stays valid after normalize_batch transforms them.
        advance_scales = sorted(
            advance / source_advances[code]
            for code, advance in glyph_advances.items()
            if source_advances.get(code, 0.0) > 1e-4 and advance > 1e-4
        )
        if advance_scales:
            mid = len(advance_scales) // 2
            output_scale = (
                advance_scales[mid]
                if len(advance_scales) % 2
                else (advance_scales[mid - 1] + advance_scales[mid]) * 0.5
            )
            for code, strokes in report.glyphs.items():
                if code in glyph_advances or not strokes:
                    continue
                source_advance = source_advances.get(code, 0.0)
                if source_advance > 1e-4:
                    glyph_advances[code] = round(max(0.01, source_advance * output_scale), 4)

        # Мягкая защита от выбросов шага заглавных: только заведомо аномальные
        # значения (>3× медиана) подтягиваются, естественная разница ширины
        # широких букв (Ш/Щ/Ж/W) сохраняется.
        upper_codes = [
            k for k in glyph_advances
            if (65 <= k <= 90) or (0x0410 <= k <= 0x042F) or (chr(k).isupper() if chr(k).isalpha() else False)
        ]
        upper_vals = [glyph_advances[k] for k in upper_codes if glyph_advances[k] > 0.0]
        if len(upper_vals) >= 4:
            upper_vals.sort()
            n_up = len(upper_vals)
            med_upper = float(
                upper_vals[n_up // 2]
                if n_up % 2
                else (upper_vals[n_up // 2 - 1] + upper_vals[n_up // 2]) * 0.5
            )
            if med_upper > 0.0:
                max_allowed = med_upper * 3.0
                target_clamped = round(med_upper * 2.0, 4)
                for k in upper_codes:
                    if glyph_advances[k] > max_allowed:
                        glyph_advances[k] = target_clamped

        all_fmts = [fmt] + list(extra_formats or [])
        for f in dict.fromkeys(all_fmts):
            if f != fmt:
                s_path = str(output_path.with_suffix("." + f))
                s_path = s_path.replace(f"/{fmt}", f"/{f}").replace(f"\\{fmt}", f"\\{f}")
                f_out = Path(s_path)
            else:
                f_out = output_path
            f_out.parent.mkdir(parents=True, exist_ok=True)
            if f == "gfont":
                write_gfont(
                    f_out,
                    report.glyphs,
                    name=ttf_path.stem + "_contour",
                    source=ttf_path.name,
                    creator=f"TTF pipeline {mode} inkjoin",
                    geometry_mode=mode,
                    advances=glyph_advances,
                )
            elif f == "svg":
                write_svg(
                    f_out,
                    report.glyphs,
                    name=ttf_path.stem + "_contour",
                    source=ttf_path.name,
                    creator=f"TTF pipeline {mode} inkjoin",
                    advances=glyph_advances,
                )
            else:
                write_lff(
                    f_out,
                    report.glyphs,
                    name=ttf_path.stem + "_contour",
                    source=ttf_path.name,
                    letter_spacing=1.0,
                    word_spacing=2.25,
                    creator=f"TTF pipeline {mode} inkjoin",
                    layout="baseline_shared",
                    geometry_mode=mode,
                    advances=glyph_advances,
                )
    return report


def convert_font(
    ttf_path: str | Path,
    output_path: str | Path,
    *,
    fmt: OutFormat = "lff",
    **kwargs,
) -> tuple[int, int]:
    return convert_font_report(ttf_path, output_path, fmt=fmt, **kwargs).as_legacy_tuple()
