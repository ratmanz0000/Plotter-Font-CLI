"""Hybrid TTF -> LFF: скелет-карта + облако точек сканлайн + векторизация дугами.

Конвейер на глиф:
  render -> предобработка (дырки/точки/толщина) -> ОБЛАКО середин прогонов
  -> скелет (топология) -> трассировка -> снап к облаку (геометрия)
  -> стабилизация точек -> безопасные degree-2 цепочки
  -> дуги (smooth_by_arcs) -> финальный filter/order -> LFF.

Не меняет fontconv / fontconv_minimal — всё общее берётся импортом.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fontTools.ttLib import TTFont

from ..common.codepoints import default_codepoints as _default_codepoints
from ..common.lff_writer import write_lff
from ..common.render import render_char
from ..common.result import ConversionResult, GlyphResult, GlyphStatus
from ..common.skeleton import (
    _as_binary,
    _bridge_endpoint_gaps,
    _extract_dots,
    _fill_holes,
    _prune_spurs,
    _skeleton_radii,
    normalize_line_thickness,
    skeleton_to_strokes,
    skeletonize_binary,
)
from ..common.normalize import normalize_cap_digit_heights
from ..common.optimize import (
    filter_strokes,
    order_strokes,
)
from ..common.simplify import (
    cap_points,
    merge_min_seg,
)
from ._geom import PixelTransformer
from .arcs import vectorize_strokes
from .centerline import (
    build_point_cloud,
    close_breaks_by_cloud,
    close_breaks_by_mask,
    compress_route,
    merge_at_junctions,
    refine_by_cloud,
    stabilize_strokes,
)
from .routing import GraphEdge, label_graph_edges, route_graph_edges

logger = logging.getLogger(__name__)
Point = tuple[float, float]
Stroke = list[Point]

# --- Калибровочные px-пороги (масштабируются supersample'ом; калибровано при
# font_size=200, supersample=2). Коэффициенты «· ss» — безразмерные. ----------
_SPUR_MIN_LEN = 3.0          # мин. длина срезаемой шпоры (· ss)
_SPUR_MAX_RADIUS = 2.5       # радиус «тонкой» шпоры (· ss)
_SKEL_RADIUS = 2.5           # радиус оценки толщины скелета (· ss)
_BRIDGE_MAX_GAP = 2.0        # мост коротких разрывов концов скелета (· ss)
_TRACE_MIN_LEN = 1.5         # мин. длина ребра трассировки (· ss)
_REFINE_RADIUS = 1.5         # радиус снапа к облаку медиальной оси (· ss)
_STABILIZE_TOL_PX = 0.75     # базовый допуск стабилизации точек, px
_END_POINT_TOL = 1.5         # tolerance меток узлов графа (· ss)
_BREAK_MAX_GAP = 2.5         # закрытие разрыва точкой облака (· ss)
_BREAK_DIRECT_GAP = 1.0      # прямое закрытие малого разрыва (· ss)
_DOT_MIN_SEG_FRAC = 0.008    # мин. сегмент кружков точек (· lff_em)
_DROP_SHORT_FRAC = 0.05      # фильтр коротких штрихов (· lff_em)
_SLIVER_MIN_FRAC = 0.034     # минимальный «полезный» штрих у узлов (· lff_em)
_ARC_TOL_FRAC = 0.009        # допуск фита дуг (· lff_em)
_ARC_SAGITTA_FRAC = 0.004    # шаг пересэмплинга дуг (· lff_em)

# Глифы, где допустимо ограниченное закрытие разрывов по облаку/маске:
# короткие обрывы «хвостов/петель» физически должны быть связными, а для
# обычных букв такой merge может «перекинуть мост» между раздельными штрихами.
BREAK_CLOSE_CODES: frozenset = frozenset({0x044C, 0x044A, 0x0446, 0x0449})  # ь ъ ц щ


@dataclass(frozen=True)
class HybridConfig:
    """Тюнинг-параметры конвейера и policy-хуки (пеr-глиф).

    Все px-пороги задаются безразмерными коэффициентами (множители `supersample`)
    и вычисляются от `supersample` в ``px(ss)`` ниже. Значения по умолчанию —
    калибровка font_size=200 / supersample=2 (см. TTF_LFF_HYBRID.md).
    """

    spur_min_len: float = _SPUR_MIN_LEN
    spur_max_radius: float = _SPUR_MAX_RADIUS
    skel_radius: float = _SKEL_RADIUS
    bridge_max_gap: float = _BRIDGE_MAX_GAP
    trace_min_len: float = _TRACE_MIN_LEN
    refine_radius: float = _REFINE_RADIUS
    stabilize_tol_px: float = _STABILIZE_TOL_PX
    end_point_tol: float = _END_POINT_TOL
    break_max_gap: float = _BREAK_MAX_GAP
    break_direct_gap: float = _BREAK_DIRECT_GAP
    dot_min_seg_frac: float = _DOT_MIN_SEG_FRAC
    drop_short_frac: float = _DROP_SHORT_FRAC
    sliver_min_frac: float = _SLIVER_MIN_FRAC
    arc_tol_frac: float = _ARC_TOL_FRAC
    arc_sagitta_frac: float = _ARC_SAGITTA_FRAC
    break_close_codes: frozenset = field(default_factory=lambda: BREAK_CLOSE_CODES)

    def should_close_breaks(self, code: int) -> bool:
        """Policy: разрешить ограниченное закрытие разрывов для глифа ``code``.

        Вынесено в хук, чтобы правило менялось без правки оркестратора.
        """
        return code in self.break_close_codes


DEFAULT_CONFIG = HybridConfig()


def convert_glyph_hybrid(
    ttf_path: str | Path,
    char: str,
    *,
    font_size: int = 200,
    supersample: int = 2,
    lff_em: float = 9.0,
    optimize: bool = True,
    refine_radius: float | None = None,
    break_gap: float | None = None,
    arc_tol: float | None = None,
    arc_sagitta: float | None = None,
    stabilize_tol_px: float = _STABILIZE_TOL_PX,
    smooth_window: int = 3,
    smooth_passes: int = 1,
    max_route_turn_deg: float = 90.0,
    config: HybridConfig = DEFAULT_CONFIG,
) -> list[Stroke]:
    """Один глиф TTF -> штрихи LFF (гибридный конвейер). Координаты в мм (Y-up)."""
    supersample = max(1, int(supersample))
    rendered = render_char(ttf_path, char, size=int(font_size), supersample=supersample)
    if rendered is None:
        return []
    bitmap, _ = rendered
    height = len(bitmap)

    # --- Предобработка (те же шаги, что bitmap_to_strokes, но без трассировки) ---
    binary = _as_binary(bitmap)
    if not binary:
        return []
    binary = _fill_holes(binary)
    dot_size = max(48, int(font_size * 0.24))
    binary, dot_strokes = _extract_dots(
        binary,
        max_dim=dot_size,
        max_area=int(dot_size * dot_size * 1.2),
        scale=supersample,
    )
    binary = normalize_line_thickness(binary, mode="auto", scale=supersample)

    # --- Облако точек медиальной оси (с того же binary, что и скелет) ---
    cloud = build_point_cloud(binary)

    # --- Скелет = карта/топология ---
    # Grassfire is useful for small/thin masks, but its distance-ridge pass is
    # disproportionately expensive on the large raster used by the converter.
    skeleton = skeletonize_binary(binary)
    radius = _skeleton_radii(binary, skeleton, config.skel_radius * supersample)
    skeleton = _prune_spurs(
        skeleton,
        min_len=config.spur_min_len * supersample,
        radius=radius,
        max_spur_radius=config.spur_max_radius * supersample,
    )
    skeleton = _bridge_endpoint_gaps(skeleton, max_gap=config.bridge_max_gap * supersample)

    # --- Трассировка скелета = упорядоченные полилинии (топология) ---
    # Низкий порог: короткие соединительные рёбра нужны для связности графа
    # (иначе «н»/«ф» распадаются). Шпоры уже срезаны _prune_spurs, точки —
    # _extract_dots; несшитый мелкий мусор позже уберёт filter_strokes.
    threshold = config.trace_min_len * supersample
    raw = skeleton_to_strokes(skeleton, min_length_px=threshold, scale=supersample)
    if not raw and not dot_strokes:
        return []

    # --- Стабилизация работает в пикселях исходной centerline. Не переводить
    # физический допуск 0.1 мм обратно в px: на ss=2 это слишком агрессивно. ---
    scale = lff_em / float(int(font_size) * supersample)
    pixel_mm = PixelTransformer(scale, height)

    # --- Наложение: снап точек скелета к облаку (геометрия, субпиксель) ---
    rr = refine_radius if refine_radius is not None else config.refine_radius * supersample
    refined = refine_by_cloud(raw, cloud, radius=rr)
    refined = stabilize_strokes(
        refined,
        smooth_window=smooth_window,
        passes=smooth_passes,
        deviation_tol=max(0.35, stabilize_tol_px),
    )
    # Recover short centerline gaps only for the known tail/loop glyphs. On
    # ordinary letters a mask bridge can connect unrelated nearby branches.
    if config.should_close_breaks(ord(char)):
        refined = close_breaks_by_cloud(
            refined,
            cloud,
            max_gap=config.break_max_gap * supersample,
            direct_gap=config.break_direct_gap * supersample,
        )
        refined = close_breaks_by_mask(
            refined,
            binary,
            max_gap=min(0.4 * height, 36.0),
            min_coverage=0.95,
            min_alignment=0.65,
        )

    # --- Сохраняем узлы графа до arc fit. Геометрия рёбер будет обработана
    # независимо, а pen-down маршруты соберутся после fit без retrace. ---
    graph_edges = label_graph_edges(
        refined,
        endpoint_tol=config.end_point_tol * supersample,
    )

    # --- px -> мм, дуги, минимальная безопасная пост-обработка ---
    tol = arc_tol if arc_tol is not None else config.arc_tol_frac * lff_em
    sagitta = arc_sagitta if arc_sagitta is not None else config.arc_sagitta_frac * lff_em

    fitted_edges: list[GraphEdge] = []
    for edge in graph_edges:
        mm = pixel_mm.to_mm_many(edge.points)
        if len(mm) < 2:
            continue
        mm = vectorize_strokes([mm], tol=tol, sagitta=sagitta)[0]
        if len(mm) < 2:
            continue
        # Arc resampling is already the geometric simplification. Only remove
        # duplicate/near-zero segments; do not merge points after the fit.
        mm = merge_min_seg(mm, min_len=0.05)
        mm = cap_points(mm, max_n=64)
        # Restore exact graph-node endpoints after arc fitting. This prevents
        # routing from drawing a hidden connector between two fitted edges.
        if edge.start_point is not None:
            mm[0] = pixel_mm.to_mm(edge.start_point)
        if edge.end_point is not None:
            mm[-1] = pixel_mm.to_mm(edge.end_point)
        if len(mm) >= 2:
            fitted_edges.append(
                GraphEdge(
                    edge_id=edge.edge_id,
                    points=mm,
                    start_node=edge.start_node,
                    end_node=edge.end_node,
                    start_point=mm[0],
                    end_point=mm[-1],
                )
            )

    # Route every fitted edge exactly once. Joining happens only at a real
    # skeleton node, so no artificial connector or branch-spanning arc appears.
    strokes: list[Stroke] = [
        compress_route(route.points, max_deviation=0.05, min_segment=0.05)
        for route in route_graph_edges(
            fitted_edges,
            max_turn_deg=max_route_turn_deg,
        )
    ]

    # Точки (i/ё/!/.), извлечённые до скелетизации. Keep their centers as
    # one-point strokes; the LFF writer and generator treat these as pen dots.
    dot_points: list[Stroke] = []
    for dot in dot_strokes:
        mm = pixel_mm.to_mm_many(dot)
        if mm:
            cx = sum(x for x, _y in mm) / len(mm)
            cy = sum(y for _x, y in mm) / len(mm)
            dot_points.append([(cx, cy)])

    # --- Фильтр мусора + порядок. Routes already contain only real graph
    # edges; order_strokes may reorder complete pen-down routes globally. ---
    if optimize and strokes:
        strokes = filter_strokes(strokes, drop_short=config.drop_short_frac * lff_em, em=lff_em)
        strokes = order_strokes(strokes, prefer_dir=True)
        # Routes already share canonical graph-node endpoints. Do not snap
        # arbitrary nearby endpoints: that can create bridges in ц/щ.
        strokes = merge_at_junctions(
            strokes,
            tol=0.05,
            through_branch=False,
            max_join_angle_deg=120.0,
        )
        # крошечные обрывки-шпоры у узлов (< ~0.3 мм) — избыточны: они касаются
        # других штрихов; настоящие точки (ё/i/.) крупнее, их не трогаем
        min_sliver = config.sliver_min_frac * lff_em
        strokes = [
            s for s in strokes
            if sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                   for a, b in zip(s, s[1:])) >= min_sliver
        ]
        # Финальный хард-фильтр: микро-двухточечные сегменты (< 0.15 мм)
        # независимо от _is_dot_candidate (микро-мусор на сшивках/«верхние
        # точки»). Настоящие точки — многоточечные кружки (len>2) — не трогаем.
        strokes = [
            s for s in strokes
            if len(s) > 2
            or sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                   for a, b in zip(s, s[1:])) >= 0.15
        ]
    strokes.extend(dot_points)
    return strokes


def convert_ttf_to_lff_hybrid(
    ttf_path: str | Path,
    output_path: str | Path,
    *,
    font_size: int | None = None,
    lff_em: float = 9.0,
    codepoints: Sequence[int] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
    optimize: bool = True,
    supersample: int = 2,
    normalize_proportions: bool = True,
    config: HybridConfig = DEFAULT_CONFIG,
) -> tuple[int, int]:
    """Весь шрифт TTF -> LFF гибридным конвейером (последовательно).

    Возвращает ``(converted, failed)`` — legacy-агрегат (см. report-версию
    ``convert_ttf_to_lff_hybrid_report`` для структурированного результата).
    """
    report = convert_ttf_to_lff_hybrid_report(
        ttf_path,
        output_path,
        font_size=font_size,
        lff_em=lff_em,
        codepoints=codepoints,
        progress=progress,
        optimize=optimize,
        supersample=supersample,
        normalize_proportions=normalize_proportions,
        config=config,
    )
    return report.as_legacy_tuple()


def convert_ttf_to_lff_hybrid_report(
    ttf_path: str | Path,
    output_path: str | Path,
    *,
    font_size: int | None = None,
    lff_em: float = 9.0,
    codepoints: Sequence[int] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
    optimize: bool = True,
    supersample: int = 2,
    normalize_proportions: bool = True,
    config: HybridConfig = DEFAULT_CONFIG,
) -> ConversionResult:
    """Весь шрифт TTF -> LFF гибридным конвейером; структурированный результат.

    Каждый глиф классифицируется (ok / blank / missing / error) и возвращается
    в ``ConversionResult.per_glyph`` — UI и тесты видят причину, а не только
    агрегатный счётчик.
    """
    ttf_path = Path(ttf_path)
    fs = int(font_size) if font_size else 200
    font = TTFont(str(ttf_path))
    cmap = font.getBestCmap() or {}
    if codepoints is None:
        codes = _default_codepoints(cmap)
        missing_codes: list[int] = []
    else:
        requested = set(int(c) for c in codepoints)
        codes = [c for c in requested if c in cmap]
        missing_codes = [c for c in requested if c not in cmap]

    report = ConversionResult(ttf_path=str(ttf_path), output_path=str(output_path))
    for index, code in enumerate(codes, start=1):
        if progress:
            progress(code, index, len(codes))
        # Per-glyph isolation: a failure in one glyph must never abort the whole
        # font conversion, so deliberately catch the broad Exception here.
        try:
            strokes = convert_glyph_hybrid(
                ttf_path,
                chr(code),
                font_size=fs,
                supersample=supersample,
                lff_em=lff_em,
                optimize=optimize,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 - per-glyph fault isolation
            logger.warning("hybrid U+%04X %r: %s", code, chr(code), exc)
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.ERROR, error=str(exc)))
            report.failed += 1
            continue
        if strokes:
            report.glyphs[code] = strokes
            report.converted += 1
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.OK))
        elif code != 32:
            # Char is declared in the font but produced no ink after processing.
            report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.BLANK))
            report.failed += 1

    for code in missing_codes:
        report.per_glyph.append(GlyphResult(code=code, status=GlyphStatus.MISSING))
    if missing_codes:
        logger.info("hybrid: %d requested codepoint(s) absent from cmap", len(missing_codes))

    if normalize_proportions and report.glyphs:
        report.glyphs = normalize_cap_digit_heights(report.glyphs)

    write_lff(
        output_path,
        report.glyphs,
        name=ttf_path.stem,
        source=str(ttf_path),
        letter_spacing=1.0,
        word_spacing=2.25,
        creator="TTF-to-LFF hybrid skeleton+scanline-cloud+arcs",
    )
    return report
