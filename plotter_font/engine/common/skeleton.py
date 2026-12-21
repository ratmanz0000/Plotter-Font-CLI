"""Pure-Python binary skeletonization (Zhang-Suen) and stroke tracing with line normalization.

Dependency-free replacement for skimage.morphology.skeletonize.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import acos, cos, degrees, hypot, pi, sin, sqrt

import numpy as np

Point = tuple[float, float]
Stroke = list[Point]
Pixel = tuple[int, int]

__all__ = [
    "bitmap_to_strokes",
    "gd_skeletonize",
    "grassfire_skeletonize",
    "normalize_line_thickness",
    "ridge_snap_skeleton",
    "skeleton_diagnostics",
    "skeleton_to_strokes",
    "skeletonize_binary",
]


def _as_binary(bitmap: Sequence[Sequence[object]]) -> list[list[bool]]:
    rows = [list(row) for row in bitmap]
    if not rows or not rows[0]:
        return []
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("bitmap rows must have equal lengths")
    return [[bool(value) for value in row] for row in rows]


def _dilate_disk(bitmap: list[list[bool]], radius: int) -> list[list[bool]]:
    """Circular dilation (disk r) via pure NumPy."""
    if radius <= 0 or not bitmap or not bitmap[0]:
        return bitmap
    arr = np.array(bitmap, dtype=bool)
    if not arr.any():
        return bitmap
    h, w = arr.shape
    dilated = np.zeros_like(arr)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                sy0, sy1 = max(0, -dy), min(h, h - dy)
                sx0, sx1 = max(0, -dx), min(w, w - dx)
                dy0, dy1 = max(0, dy), min(h, h + dy)
                dx0, dx1 = max(0, dx), min(w, w + dx)
                dilated[dy0:dy1, dx0:dx1] |= arr[sy0:sy1, sx0:sx1]
    return dilated.tolist()


def normalize_line_thickness(
    bitmap: list[list[bool]],
    *,
    min_thickness_px: int = 3,
    mode: str = "auto",
    scale: int = 1,
) -> list[list[bool]]:
    """Normalize stroke thickness before skeletonization.

    - mode 'off': as-is
    - mode 'auto': dilate only when thin-border ratio is high (or forced min)
    - mode 'thicken': always dilate so typical stem ≥ ``min_thickness_px``
    """
    if mode == "off" or not bitmap or not bitmap[0]:
        return bitmap

    scale = max(1, int(scale))
    min_th = max(1, int(min_thickness_px))
    # Disk radius so dilated stroke width ≈ min_th (1px ink + 2r ≈ min_th)
    radius = max(1, (min_th - 1 + 1) // 2)  # min_th=3 → r=1; min_th=5 → r=2
    height, width = len(bitmap), len(bitmap[0])
    total_ink = sum(sum(row) for row in bitmap)
    if total_ink == 0:
        return bitmap

    if mode == "auto":
        thin_count = 0
        ink_pixels = 0
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if bitmap[y][x]:
                    ink_pixels += 1
                    bg_neighbors = (
                        (not bitmap[y - 1][x])
                        + (not bitmap[y + 1][x])
                        + (not bitmap[y][x - 1])
                        + (not bitmap[y][x + 1])
                    )
                    if bg_neighbors >= 2:
                        thin_count += 1
        if ink_pixels > 0 and ink_pixels < 200 * scale * scale:
            return bitmap
        if ink_pixels > 0 and (thin_count / ink_pixels) < 0.10:
            return bitmap

    return _dilate_disk(bitmap, radius)



def _neighbors(image: list[list[bool]], y: int, x: int) -> tuple[bool, ...]:
    return (
        image[y - 1][x],
        image[y - 1][x + 1],
        image[y][x + 1],
        image[y + 1][x + 1],
        image[y + 1][x],
        image[y + 1][x - 1],
        image[y][x - 1],
        image[y - 1][x - 1],
    )


def _transitions(n: tuple[bool, ...]) -> int:
    return sum(not a and b for a, b in zip(n, n[1:] + n[:1]))


def skeletonize_binary(
    bitmap: Sequence[Sequence[object]],
    *,
    protected: set[Pixel] | None = None,
) -> list[list[int]]:
    """Zhang-Suen thinning algorithm for a 1-pixel skeleton.

    ``protected`` contains source-image pixels that must survive thinning.
    It is used by ``grassfire_skeletonize`` to keep the distance-ridge that
    represents the middle of a thick contour.

    Active-set implementation: instead of re-scanning the whole image on every
    pass until convergence, only border pixels (those with at least one
    background neighbour) are tested, and the next candidate set is the 8- and
    4-neighbourhood of the pixels actually removed.  This is equivalent to the
    classic row-major scan because deletion decisions inside a pass are taken
    against the image state at the start of the pass, and any pixel that
    becomes (newly) removable must have had a neighbour removed.

    When the native fontconv backend is configured (``P_PLOTTER_RUST_FONTCONV``)
    the thinning runs in Rust; the Python path stays as the fallback.
    """
    source = _as_binary(bitmap)
    if not source:
        return []
    from ..pipeline import rust_native

    if rust_native.enabled():
        if protected is None:
            return rust_native.zs_thin(source)
        return rust_native.zs_thin_protected(source, protected)
    height, width = len(source), len(source[0])

    img = [[False] * (width + 2) for _ in range(height + 2)]
    for y in range(height):
        row = img[y + 1]
        for x in range(width):
            row[x + 1] = source[y][x]

    protected = protected or ()
    prot = set(protected)

    # Initial candidate set: all ink border pixels.
    candidates: list[tuple[int, int]] = []
    for y in range(1, height + 1):
        n_up = img[y - 1]
        row = img[y]
        n_dn = img[y + 1]
        for x in range(1, width + 1):
            if not row[x] or (y - 1, x - 1) in prot:
                continue
            if (
                not n_up[x - 1] or not n_up[x] or not n_up[x + 1]
                or not row[x - 1] or not row[x + 1]
                or not n_dn[x - 1] or not n_dn[x] or not n_dn[x + 1]
            ):
                candidates.append((y, x))

    while candidates:
        to_remove_1: list[tuple[int, int]] = []
        for y, x in candidates:
            if not img[y][x]:
                continue
            n = _neighbors(img, y, x)
            b = sum(n)
            if 2 <= b <= 6 and _transitions(n) == 1:
                if not (n[0] and n[2] and n[4]) and not (n[2] and n[4] and n[6]):
                    to_remove_1.append((y, x))

        for y, x in to_remove_1:
            img[y][x] = False

        to_remove_2: list[tuple[int, int]] = []
        # Pass 2 must also test pixels that only became border due to pass-1
        # removals in this same iteration (the original full-scan did too).
        seen_extra: list[tuple[int, int]] = []
        p2set = set(candidates)
        for y, x in to_remove_1:
            for ny in (y - 1, y, y + 1):
                row = img[ny]
                for nx in (x - 1, x, x + 1):
                    p = (ny, nx)
                    if p != (y, x) and row[nx] and p not in p2set and (ny - 1, nx - 1) not in prot:
                        p2set.add(p)
                        seen_extra.append(p)
        for y, x in candidates:
            if not img[y][x]:
                continue
            n = _neighbors(img, y, x)
            b = sum(n)
            if 2 <= b <= 6 and _transitions(n) == 1:
                if not (n[0] and n[2] and n[6]) and not (n[0] and n[4] and n[6]):
                    to_remove_2.append((y, x))
        for y, x in seen_extra:
            if not img[y][x]:
                continue
            n = _neighbors(img, y, x)
            b = sum(n)
            if 2 <= b <= 6 and _transitions(n) == 1:
                if not (n[0] and n[2] and n[6]) and not (n[0] and n[4] and n[6]):
                    to_remove_2.append((y, x))

        for y, x in to_remove_2:
            img[y][x] = False

        if not to_remove_1 and not to_remove_2:
            break

        # Next candidates = on-neighbours of just-removed pixels (only they can
        # have become border / newly removable).
        next_candidates: set[tuple[int, int]] = set()
        for y, x in to_remove_1:
            for ny in (y - 1, y, y + 1):
                row = img[ny]
                for nx in (x - 1, x, x + 1):
                    if ny != y or nx != x:
                        if row[nx] and (ny - 1, nx - 1) not in prot:
                            next_candidates.add((ny, nx))
        for y, x in to_remove_2:
            for ny in (y - 1, y, y + 1):
                row = img[ny]
                for nx in (x - 1, x, x + 1):
                    if ny != y or nx != x:
                        if row[nx] and (ny - 1, nx - 1) not in prot:
                            next_candidates.add((ny, nx))
        candidates = list(next_candidates)

    return [[int(img[y + 1][x + 1]) for x in range(width)] for y in range(height)]


def _distance_to_background(bitmap: list[list[bool]]) -> list[list[float]]:
    """Approximate Euclidean distance to background using a chamfer mask.

    Two linear passes with orthogonal weight 1 and diagonal weight sqrt(2)
    provide a stable Euclidean-like ridge in O(N) without a queue or a
    Chebyshev plateau.

    Dispatches to the native fontconv backend when configured.
    """
    from ..pipeline import rust_native

    if bitmap and bitmap[0] and rust_native.enabled():
        return rust_native.distance_to_background(bitmap)
    height, width = len(bitmap), len(bitmap[0])
    diagonal = sqrt(2.0)
    big = float(height + width + 2)
    dist = [[0 if not value else big for value in row] for row in bitmap]

    # Forward pass: top-left quadrant neighbours (already final values).
    for y in range(height):
        row = dist[y]
        for x in range(width):
            best = row[x]
            if not best:
                continue
            if y:
                above = dist[y - 1]
                if x:
                    v = above[x - 1] + diagonal
                    if v < best:
                        best = v
                v = above[x] + 1.0
                if v < best:
                    best = v
                if x + 1 < width:
                    v = above[x + 1] + diagonal
                    if v < best:
                        best = v
            if x:
                v = row[x - 1] + 1.0
                if v < best:
                    best = v
            row[x] = best

    # Backward pass: bottom-right quadrant neighbours.
    for y in range(height - 1, -1, -1):
        row = dist[y]
        for x in range(width - 1, -1, -1):
            best = row[x]
            if not best:
                continue
            if x + 1 < width:
                v = row[x + 1] + 1.0
                if v < best:
                    best = v
            if y + 1 < height:
                below = dist[y + 1]
                if x:
                    v = below[x - 1] + diagonal
                    if v < best:
                        best = v
                v = below[x] + 1.0
                if v < best:
                    best = v
                if x + 1 < width:
                    v = below[x + 1] + diagonal
                    if v < best:
                        best = v
            row[x] = best
    return dist


def grassfire_skeletonize(bitmap: Sequence[Sequence[object]]) -> list[list[int]]:
    """Thin a filled contour while protecting its distance-ridge.

    A normal thinning pass can collapse a narrow counter or shift the center
    of a thick outline. The grassfire ridge is the set of local maxima of the
    distance to background; thinning that ridge first gives a compact set of
    protected center pixels. Large holes remain background wavefront sources,
    so their medial loops are preserved.
    """
    source = _as_binary(bitmap)
    if not source or not any(any(row) for row in source):
        return []
    distance = _distance_to_background(source)
    height, width = len(source), len(source[0])
    from ..pipeline import rust_native

    if rust_native.enabled():
        ridge = rust_native.grassfire_ridge(source, distance)
    else:
        ridge = [[False] * width for _ in range(height)]
        for y in range(height):
            for x in range(width):
                d = distance[y][x]
                if not source[y][x] or d <= 0:
                    continue
                # Keep plateaus; the second thinning pass reduces them to one
                # pixel without discarding a whole central band.
                higher_neighbour = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if not (dy or dx):
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < height and 0 <= nx < width and distance[ny][nx] > d:
                            higher_neighbour = True
                            break
                    if higher_neighbour:
                        break
                if not higher_neighbour:
                    ridge[y][x] = True
    ridge_thin = skeletonize_binary(ridge)
    protected = {
        (y, x)
        for y, row in enumerate(ridge_thin)
        for x, value in enumerate(row)
        if value
    }
    return skeletonize_binary(source, protected=protected)


def ridge_snap_skeleton(
    bitmap: Sequence[Sequence[object]],
    skeleton: Sequence[Sequence[object]],
    *,
    max_iter: int = 2,
    max_displace: int = 2,
    min_radius: float = 1.5,
    snap_junctions: bool = False,
) -> list[list[int]]:
    """Perpendicular ridge snap along skeleton chains (no many-to-one collapse).

    Independent pixel hill-climb collapses long stems into thick blobs. Here we
    freeze endpoints/junctions, then move only interior chain samples along the
    local normal when DT increases (at most ``max_displace`` px).
    """
    binary = _as_binary(bitmap)
    seed = _as_binary(skeleton)
    if not binary or not seed:
        return []
    height, width = len(binary), len(binary[0])
    if len(seed) != height or (seed and len(seed[0]) != width):
        return [[int(v) for v in row] for row in seed]

    dist = _distance_to_background(binary)
    skel_int = [[1 if v else 0 for v in row] for row in seed]
    min_r = max(0.0, float(min_radius))
    max_d = max(0, int(max_displace))
    max_steps = max(1, int(max_iter))

    out = [[0] * width for _ in range(height)]
    frozen: set[Pixel] = set()
    for y in range(height):
        for x in range(width):
            if not skel_int[y][x]:
                continue
            deg = _deg(skel_int, y, x)
            # Always freeze endpoints; freeze junctions unless explicitly allowed
            if deg <= 1 or (deg >= 3 and not snap_junctions) or dist[y][x] < min_r:
                out[y][x] = 1
                frozen.add((y, x))

    # Trace chains — returns list of (x, y) image coords
    chains = skeleton_to_strokes(skel_int, min_length_px=0.0, scale=1)
    if not chains:
        return [[int(v) for v in row] for row in skel_int]

    def _snap_normal(py: float, px: float, ty: float, tx: float) -> tuple[int, int]:
        nlen = hypot(ty, tx)
        if nlen < 1e-9:
            return int(round(py)), int(round(px))
        ty, tx = ty / nlen, tx / nlen
        ny, nx = -tx, ty
        best_iy, best_ix = int(round(py)), int(round(px))
        best_d = dist[best_iy][best_ix] if 0 <= best_iy < height and 0 <= best_ix < width else 0.0
        y0, x0 = best_iy, best_ix
        for sign in (1.0, -1.0):
            iy, ix = y0, x0
            for _ in range(max_steps):
                cy = int(round(iy + sign * ny))
                cx = int(round(ix + sign * nx))
                if not (0 <= cy < height and 0 <= cx < width):
                    break
                if not binary[cy][cx]:
                    break
                if abs(cy - y0) > max_d or abs(cx - x0) > max_d:
                    break
                d = dist[cy][cx]
                if d > best_d + 1e-9:
                    best_d = d
                    best_iy, best_ix = cy, cx
                    iy, ix = cy, cx
                else:
                    break
        return best_iy, best_ix

    for stroke in chains:
        if len(stroke) < 2:
            for x, y in stroke:
                iy, ix = int(round(y)), int(round(x))
                if 0 <= iy < height and 0 <= ix < width:
                    out[iy][ix] = 1
            continue
        pts = [(float(x), float(y)) for x, y in stroke]  # (x,y)
        n = len(pts)
        for i, (px, py) in enumerate(pts):
            iy0, ix0 = int(round(py)), int(round(px))
            if not (0 <= iy0 < height and 0 <= ix0 < width):
                continue
            if (iy0, ix0) in frozen or i == 0 or i == n - 1:
                out[iy0][ix0] = 1
                continue
            if dist[iy0][ix0] < min_r:
                out[iy0][ix0] = 1
                continue
            if i == 0:
                t0x, t0y = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
            elif i == n - 1:
                t0x, t0y = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
            else:
                t0x = pts[i + 1][0] - pts[i - 1][0]
                t0y = pts[i + 1][1] - pts[i - 1][1]
            # tangent in (x,y); snap uses (row=y, col=x) = (py, px)
            sy, sx = _snap_normal(py, px, t0y, t0x)
            if 0 <= sy < height and 0 <= sx < width and binary[sy][sx]:
                out[sy][sx] = 1
            else:
                out[iy0][ix0] = 1

    if not any(any(row) for row in out):
        return [[int(v) for v in row] for row in skel_int]
    return out


def gd_skeletonize(
    bitmap: Sequence[Sequence[object]],
    *,
    seed: str = "grassfire",
    max_iter: int = 2,
    max_displace: int = 2,
    min_radius: float = 1.5,
    min_thickness_px: int = 3,
    ensure_thickness: bool = False,
    scale: int = 1,
    snap_junctions: bool = False,
) -> list[list[int]]:
    """Grassfire/ZS seed + perpendicular ridge snap (A/B mode ``gd``).

    Does not force thicken by default (merges handwriting strokes). Falls back
    to seed if snap destroys >45% of skeleton pixels.
    """
    source = _as_binary(bitmap)
    if not source or not any(any(row) for row in source):
        return []
    work = source
    if ensure_thickness:
        work = normalize_line_thickness(
            work,
            min_thickness_px=min_thickness_px,
            mode="thicken",
            scale=max(1, int(scale)),
        )
    if seed == "zs":
        seed_sk = skeletonize_binary(work)
    else:
        seed_sk = grassfire_skeletonize(work)
    if not seed_sk or not any(any(row) for row in seed_sk):
        return seed_sk
    sc = max(1, int(scale))
    snapped = ridge_snap_skeleton(
        work,
        seed_sk,
        max_iter=max_iter,
        max_displace=max(1, int(max_displace) * sc),
        min_radius=float(min_radius) * sc,
        snap_junctions=snap_junctions,
    )
    if not snapped or not any(any(row) for row in snapped):
        return seed_sk
    snapped = _bridge_endpoint_gaps(snapped, max_gap=max(2, 2 * sc))
    if not any(any(row) for row in snapped):
        return seed_sk
    seed_n = sum(sum(row) for row in seed_sk)
    snap_n = sum(sum(row) for row in snapped)
    if seed_n > 0 and snap_n < seed_n * 0.55:
        return seed_sk
    return snapped



def _close_binary(bitmap: list[list[bool]], radius: int, *, scale: int = 1) -> list[list[bool]]:
    if radius <= 0:
        return bitmap
    scale = max(1, int(scale))

    # Do not apply morphological close on small component masks to prevent bridging
    # separate dots (like the two dots over 'ё' / 'Ё') together
    total_ink = sum(sum(row) for row in bitmap)
    if total_ink < 125 * scale * scale:
        return bitmap

    arr = np.array(bitmap, dtype=bool)
    if not arr.any():
        return bitmap

    h, w = arr.shape
    disk = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    dilated = np.zeros_like(arr)
    for dy, dx in disk:
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        dy0, dy1 = max(0, dy), min(h, h + dy)
        dx0, dx1 = max(0, dx), min(w, w + dx)
        dilated[dy0:dy1, dx0:dx1] |= arr[sy0:sy1, sx0:sx1]

    eroded = np.ones_like(arr)
    for dy, dx in disk:
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        dy0, dy1 = max(0, dy), min(h, h + dy)
        dx0, dx1 = max(0, dx), min(w, w + dx)
        eroded[dy0:dy1, dx0:dx1] &= dilated[sy0:sy1, sx0:sx1]

    return eroded.tolist()


def _fill_holes(bitmap: list[list[bool]]) -> list[list[bool]]:
    """Закрыть 1-px дырки (все 8 соседей — чернила): они дают кольца/ветви в ZS.

    Строгий порог 8/8 не склеивает соседние штрихи (между ними фон имеет ≤6 соседей).

    Dispatches to the native fontconv backend when configured.
    """
    from ..pipeline import rust_native

    if bitmap and bitmap[0] and rust_native.enabled():
        return rust_native.fill_holes(bitmap)
    height, width = len(bitmap), len(bitmap[0])
    out = [row[:] for row in bitmap]
    # Fill compact 1-2 px pinholes, but do not close arbitrary gaps between
    # strokes. A 3x3 neighborhood is still required to be overwhelmingly ink.
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if out[y][x]:
                continue
            ink = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dy or dx) and bitmap[y + dy][x + dx]:
                        ink += 1
            if ink >= 7:
                out[y][x] = True
    return out


def _components(binary: list[list[bool]]) -> list[list[Pixel]]:
    """8-связные компоненты чернил (native fontconv backend, если включён)."""
    from ..pipeline import rust_native

    if binary and binary[0] and rust_native.enabled():
        return rust_native.components(binary)
    height, width = len(binary), len(binary[0])
    seen = [[False] * width for _ in range(height)]
    comps: list[list[Pixel]] = []
    for y in range(height):
        for x in range(width):
            if not binary[y][x] or seen[y][x]:
                continue
            stack = [(y, x)]
            seen[y][x] = True
            pix: list[Pixel] = []
            while stack:
                cy, cx = stack.pop()
                pix.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < height and 0 <= nx < width and binary[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            stack.append((ny, nx))
            comps.append(pix)
    return comps


def _component_has_hole(pixels: list[Pixel]) -> bool:
    """Detect enclosed background so intentional rings are not turned into dots."""
    from ..pipeline import rust_native

    if pixels and rust_native.enabled():
        return rust_native.component_has_hole(pixels)
    ymin = min(y for y, _ in pixels)
    ymax = max(y for y, _ in pixels)
    xmin = min(x for _, x in pixels)
    xmax = max(x for _, x in pixels)
    ink = set(pixels)
    outside: set[Pixel] = set()
    stack = [
        (y, x)
        for y in range(ymin, ymax + 1)
        for x in range(xmin, xmax + 1)
        if (y in (ymin, ymax) or x in (xmin, xmax)) and (y, x) not in ink
    ]
    while stack:
        y, x = stack.pop()
        if (y, x) in outside:
            continue
        outside.add((y, x))
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if ymin <= ny <= ymax and xmin <= nx <= xmax and (ny, nx) not in ink and (ny, nx) not in outside:
                stack.append((ny, nx))
    return any(
        (y, x) not in ink and (y, x) not in outside
        for y in range(ymin, ymax + 1)
        for x in range(xmin, xmax + 1)
    )


def _extract_dots(
    binary: list[list[bool]],
    *,
    max_dim: int = 48,
    max_area: int = 1000,
    min_fill: float = 0.5,
    scale: int = 1,
    max_aspect: float = 3.0,
) -> tuple[list[list[bool]], list[Stroke]]:
    """Мелкие компактные компоненты (точки . , : ; ё/й/i/j) → кружки ДО скелетонизации.

    ZS схлопывает такой blob в пустоту/1px — точка исчезает. Возвращает
    (бинарь без точек, кружки-штрихи в пиксельных координатах (x, y)).
    """
    scale = max(1, int(scale))
    # Thresholds are expressed in base-raster pixels; apply supersample once.
    max_dim = int(max_dim) * scale
    max_area = int(max_area) * scale * scale
    remaining = [row[:] for row in binary]
    dots: list[Stroke] = []
    for pix in _components(binary):
        ys = [p[0] for p in pix]
        xs = [p[1] for p in pix]
        w = max(xs) - min(xs) + 1
        h = max(ys) - min(ys) + 1
        area = len(pix)
        aspect = max(w, h) / max(1, min(w, h))
        if max(w, h) > max_dim or area > max_area or aspect > max_aspect:
            continue
        if area / (w * h) < min_fill:
            continue
        if _component_has_hole(pix):
            continue
        for y, x in pix:
            remaining[y][x] = False
        cx = sum(xs) / area
        cy = sum(ys) / area
        r = max(1.0, sum(hypot(x - cx, y - cy) for x, y in zip(xs, ys)) / area)
        steps = max(8, min(16, int(2 * pi * r)))
        circ = [(cx + r * cos(2 * pi * k / steps), cy + r * sin(2 * pi * k / steps)) for k in range(steps)]
        circ.append(circ[0])
        dots.append(circ)
    return remaining, dots


def _skeleton_radii(
    binary: list[list[bool]],
    skeleton: list[list[int]],
    max_radius: float,
) -> list[list[float]]:
    """Estimate radii only at skeleton pixels, avoiding a full image transform."""
    if not binary or not binary[0]:
        return []
    h, w = len(binary), len(binary[0])
    radius_map = [[0.0] * w for _ in range(h)]
    limit = max(1, int(max_radius) + 1)
    offsets = sorted(
        ((dx * dx + dy * dy, dy, dx)
         for dy in range(-limit, limit + 1)
         for dx in range(-limit, limit + 1)),
        key=lambda item: item[0],
    )
    for y in range(h):
        for x in range(w):
            if not skeleton[y][x]:
                continue
            radius = max_radius
            for distance_sq, dy, dx in offsets:
                if distance_sq > max_radius * max_radius:
                    break
                ny, nx = y + dy, x + dx
                if not (0 <= ny < h and 0 <= nx < w) or not binary[ny][nx]:
                    radius = distance_sq ** 0.5
                    break
            radius_map[y][x] = radius
    return radius_map


def _prune_spurs(
    image: list[list[int]],
    min_len: int = 4,
    radius: list[list[float]] | None = None,
    max_spur_radius: float | None = None,
) -> list[list[int]]:
    """Срезать шпоры: короткие (< min_len) ветки от конца до первого узла.

    Целые штрихи (без узлов) и замкнутые контуры не трогаем. 2 прохода:
    после среза узел может стать проходом и открыть следующую шпору.
    Мелкие компоненты (точки/запятые, <35 px) не десурим — иначе исчезнут.
    """
    h, w = len(image), len(image[0])
    if sum(sum(row) for row in image) < 35:
        return image
    for _ in range(2):
        endpoints = [
            (y, x) for y in range(h) for x in range(w)
            if image[y][x] and _deg(image, y, x) == 1
        ]
        removed = False
        for ep in endpoints:
            if not image[ep[0]][ep[1]] or _deg(image, ep[0], ep[1]) != 1:
                continue
            arm = [ep]
            cur = ep
            while True:
                nbrs = [
                    (cur[0] + dy, cur[1] + dx)
                    for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1)
                    if (dy or dx)
                    and 0 <= cur[0] + dy < h and 0 <= cur[1] + dx < w
                    and image[cur[0] + dy][cur[1] + dx]
                    and (cur[0] + dy, cur[1] + dx) not in arm
                ]
                if len(nbrs) != 1:
                    break
                nxt = nbrs[0]
                arm.append(nxt)
                if _deg(image, nxt[0], nxt[1]) >= 3:
                    break
                cur = nxt
            arm_radius = max((radius[y][x] for y, x in arm), default=0.0) if radius else 0.0
            short = len(arm) < min_len
            thin_short = (
                radius is not None
                and max_spur_radius is not None
                and len(arm) < min_len * 2
                and arm_radius <= max_spur_radius
            )
            serif_spur = (
                radius is not None
                and arm_radius >= 2.0
                and len(arm) <= arm_radius * 1.2
            )
            if (short or thin_short or serif_spur) and _deg(image, arm[-1][0], arm[-1][1]) >= 3:
                for y, x in arm[:-1]:
                    image[y][x] = 0
                removed = True
        if not removed:
            break
    return image


def _bridge_endpoint_gaps(
    image: list[list[int]], max_gap: int = 2, *, ink_bitmap: list[list[bool]] | None = None
) -> list[list[int]]:
    """Bridge tiny gaps only when endpoint tangents face each other."""
    if max_gap <= 0 or not image or not image[0]:
        return image
    h, w = len(image), len(image[0])
    endpoints = [
        (y, x) for y in range(h) for x in range(w)
        if image[y][x] and _deg(image, y, x) == 1
    ]
    if len(endpoints) < 2:
        return image

    comp: dict[Pixel, int] = {}
    comp_id = 0
    for start_y in range(h):
        for start_x in range(w):
            if not image[start_y][start_x] or (start_y, start_x) in comp:
                continue
            stack = [(start_y, start_x)]
            comp[(start_y, start_x)] = comp_id
            while stack:
                y, x = stack.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if not (dy or dx):
                            continue
                        nxt = (y + dy, x + dx)
                        if (
                            0 <= nxt[0] < h and 0 <= nxt[1] < w
                            and image[nxt[0]][nxt[1]] and nxt not in comp
                        ):
                            comp[nxt] = comp_id
                            stack.append(nxt)
            comp_id += 1

    def inward(endpoint: Pixel) -> tuple[float, float] | None:
        y, x = endpoint
        neighbors = [
            (y + dy, x + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy or dx)
            and 0 <= y + dy < h and 0 <= x + dx < w
            and image[y + dy][x + dx]
        ]
        if len(neighbors) != 1:
            return None
        ny, nx = neighbors[0]
        length = hypot(nx - x, ny - y)
        return ((nx - x) / length, (ny - y) / length)

    candidates: list[tuple[float, Pixel, Pixel]] = []
    for i, a in enumerate(endpoints):
        da = inward(a)
        if da is None:
            continue
        for b in endpoints[i + 1:]:
            if comp.get(a) == comp.get(b):
                continue
            dy, dx = b[0] - a[0], b[1] - a[1]
            gap = hypot(dx, dy)
            if gap <= 1e-6 or gap > max_gap:
                continue
            ux, uy = dx / gap, dy / gap
            db = inward(b)
            if db is None or da[0] * ux + da[1] * uy < 0.65:
                continue
            if db[0] * -ux + db[1] * -uy < 0.65:
                continue
            if ink_bitmap is not None:
                steps = max(abs(dy), abs(dx))
                if not all(
                    ink_bitmap[round(a[0] + dy * step / steps)][round(a[1] + dx * step / steps)]
                    for step in range(1, steps)
                ):
                    continue
            candidates.append((gap, a, b))

    used: set[Pixel] = set()
    for _, a, b in sorted(candidates, key=lambda item: item[0]):
        if a in used or b in used:
            continue
        steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for step in range(1, steps):
            y = round(a[0] + (b[0] - a[0]) * step / steps)
            x = round(a[1] + (b[1] - a[1]) * step / steps)
            image[y][x] = 1
        used.update((a, b))
    return image


def _bridge_endpoints_to_stems(
    image: list[list[int]],
    binary: list[list[bool]],
    max_gap: int = 3,
) -> list[list[int]]:
    """Bridge endpoints to nearby in-ink skeleton stems/junctions.

    Unlike _bridge_endpoint_gaps (which only pairs facing endpoints), this
    bridges loop returns and T-junction approaches to the host skeleton stroke,
    provided the entire straight bridge segment lies strictly within ink.
    """
    if max_gap <= 0 or not image or not image[0]:
        return image
    h, w = len(image), len(image[0])
    endpoints = [
        (y, x) for y in range(h) for x in range(w)
        if image[y][x] and _deg(image, y, x) == 1
    ]
    if not endpoints:
        return image

    for ey, ex in endpoints:
        if not image[ey][ex] or _deg(image, ey, ex) != 1:
            continue
        nbrs = [
            (ey + dy, ex + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy or dx)
            and 0 <= ey + dy < h
            and 0 <= ex + dx < w
            and image[ey + dy][ex + dx]
        ]
        if len(nbrs) != 1:
            continue
        ny, nx = nbrs[0]
        out_dy, out_dx = ey - ny, ex - nx
        norm = hypot(out_dx, out_dy) or 1.0

        best_target: Pixel | None = None
        best_dist = float("inf")
        for dy in range(-max_gap, max_gap + 1):
            for dx in range(-max_gap, max_gap + 1):
                if dy == 0 and dx == 0:
                    continue
                ty, tx = ey + dy, ex + dx
                if not (0 <= ty < h and 0 <= tx < w):
                    continue
                if not image[ty][tx]:
                    continue
                if max(abs(dy), abs(dx)) <= 1:
                    continue
                dist = hypot(dx, dy)
                if dist > max_gap or dist >= best_dist:
                    continue
                dot = (dx * out_dx + dy * out_dy) / (dist * norm)
                if dot < 0.25:
                    continue
                steps = max(abs(ty - ey), abs(tx - ex))
                if all(
                    0 <= round(ey + (ty - ey) * s / steps) < h
                    and 0 <= round(ex + (tx - ex) * s / steps) < w
                    and binary[round(ey + (ty - ey) * s / steps)][round(ex + (tx - ex) * s / steps)]
                    for s in range(1, steps)
                ):
                    best_dist = dist
                    best_target = (ty, tx)

        if best_target is not None:
            ty, tx = best_target
            steps = max(abs(ty - ey), abs(tx - ex))
            for s in range(1, steps):
                sy = round(ey + (ty - ey) * s / steps)
                sx = round(ex + (tx - ex) * s / steps)
                image[sy][sx] = 1

    return image


def _deg(skel: list[list[int]], y: int, x: int) -> int:
    """Degree of pixel in a 1-px skeleton.

    Returns a *semantic* degree that ``skeleton_to_strokes`` / ``_trace`` rely on
    to classify pixels as endpoints vs. branch-junctions vs pass-through:

      * **>=3** — a real junction: 4-connected (>=3 orthogonal) crossing, i.e. a
        true T or 4-way split.
      * **1** — a real endpoint: 8-connected degree 1 (truly isolated tip).
      * **2** — pass-through: straight segment, 90-degree contour bend, or a
        Zhang-Suen 1-px "zig-zag" stair-step.  These must NOT be treated as
        endpoints or junctions, otherwise a single letter like ``ж`` is split
        into dozens of micro-strokes.

    The eight neighbours are treated as a ring and counted as contiguous
    occupied runs. This keeps diagonal stair-steps as degree-2 pass-through
    instead of turning every pixel with three nearby neighbours into a phantom
    junction.
    """
    h, w = len(skel), len(skel[0])
    neighbors = []
    for dy, dx in (
        (-1, 0), (-1, 1), (0, 1), (1, 1),
        (1, 0), (1, -1), (0, -1), (-1, -1),
    ):
        ny, nx = y + dy, x + dx
        neighbors.append(0 <= ny < h and 0 <= nx < w and bool(skel[ny][nx]))

    n8 = sum(neighbors)
    if n8 <= 1:
        return 1
    # Count contiguous occupied runs around the pixel. A diagonal stair-step
    # can have three occupied neighbours, but they are one continuous path;
    # only three or more separate runs represent a real branch.
    groups = sum(
        value and not neighbors[index - 1]
        for index, value in enumerate(neighbors)
    )
    if groups >= 3:
        return groups
    return 2


def skeleton_diagnostics(skeleton: Sequence[Sequence[object]]) -> dict[str, int]:
    """Return stable topology counters for comparing skeleton implementations."""
    image = [[int(bool(value)) for value in row] for row in skeleton]
    if not image or not image[0]:
        return {"pixels": 0, "components": 0, "endpoints": 0, "junctions": 0}

    pixels = {
        (y, x)
        for y, row in enumerate(image)
        for x, value in enumerate(row)
        if value
    }
    endpoints = sum(_deg(image, y, x) == 1 for y, x in pixels)
    junctions = sum(_deg(image, y, x) >= 3 for y, x in pixels)
    components = 0
    remaining = set(pixels)
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not (dy or dx):
                        continue
                    point = (y + dy, x + dx)
                    if point in remaining:
                        remaining.remove(point)
                        stack.append(point)
    return {
        "pixels": len(pixels),
        "components": components,
        "endpoints": endpoints,
        "junctions": junctions,
    }


def _choose_trace_neighbor(
    current: Pixel,
    previous: Pixel,
    candidates: Sequence[Pixel],
) -> Pixel:
    """Choose the smoothest unvisited continuation at an ambiguous pixel.

    Pixel tracing normally has at most one continuation. At a diagonal
    stair-step or a locally thick junction there can be several candidates;
    prefer the one with the smallest turn and reject a reverse move whenever a
    forward candidate exists. The junction itself is still handled by
    ``_trace`` as a shared graph endpoint.
    """
    if len(candidates) == 1:
        return candidates[0]

    cy, cx = current
    pdy, pdx = cy - previous[0], cx - previous[1]
    previous_len = hypot(pdx, pdy) or 1.0
    prev_unit = (pdx / previous_len, pdy / previous_len)

    scored: list[tuple[float, float, int, int, Pixel]] = []
    for candidate in candidates:
        dy, dx = candidate[0] - cy, candidate[1] - cx
        length = hypot(dx, dy) or 1.0
        dot = (dx * prev_unit[0] + dy * prev_unit[1]) / length
        # Primary score is angular continuity. The distance tie-breakers make
        # the result deterministic and prefer orthogonal pixels over diagonals.
        reverse_penalty = 4.0 if dot < -0.25 else 0.0
        scored.append((reverse_penalty - dot, length, abs(dy), abs(dx), candidate))

    forward = [item for item in scored if item[0] < 0.25]
    pool = forward or scored
    return min(pool, key=lambda item: item[:4])[-1]


def _step_turn_deg(previous: Pixel, current: Pixel, nxt: Pixel) -> float:
    pdx, pdy = current[1] - previous[1], current[0] - previous[0]
    ndx, ndy = nxt[1] - current[1], nxt[0] - current[0]
    previous_len = hypot(pdx, pdy) or 1.0
    next_len = hypot(ndx, ndy) or 1.0
    dot = max(-1.0, min(1.0, (pdx * ndx + pdy * ndy) / (previous_len * next_len)))
    return degrees(acos(dot))


def _trace(
    skel: list[list[int]],
    start: Pixel,
    visited: set[Pixel],
    stop: set[Pixel],
    *,
    soft_stop: set[Pixel] | None = None,
    max_pass_turn_deg: float = 40.0,
) -> list[Pixel]:
    h, w = len(skel), len(skel[0])
    soft_stop = soft_stop or set()
    path = [start]
    visited.add(start)
    cy, cx = start
    while True:
        nbrs: list[Pixel] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny][nx] and (ny, nx) not in visited:
                    nbrs.append((ny, nx))
        if not nbrs:
            break
        if len(nbrs) == 1:
            nxt = nbrs[0]
        elif len(path) >= 2:
            nxt = _choose_trace_neighbor((cy, cx), path[-2], nbrs)
        else:
            nxt = nbrs[0]
        path.append(nxt)
        cy, cx = nxt
        if (cy, cx) in stop and len(path) > 1:
            if (cy, cx) in soft_stop and len(path) >= 2:
                further: list[Pixel] = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        candidate = (ny, nx)
                        if (
                            0 <= ny < h
                            and 0 <= nx < w
                            and skel[ny][nx]
                            and candidate not in visited
                            and candidate != path[-2]
                        ):
                            further.append(candidate)
                if further:
                    cont = (
                        further[0]
                        if len(further) == 1
                        else _choose_trace_neighbor((cy, cx), path[-2], further)
                    )
                    if _step_turn_deg(path[-2], (cy, cx), cont) <= max_pass_turn_deg:
                        continue
            break
        visited.add(nxt)
        if _deg(skel, cy, cx) == 1 and len(path) > 2:
            break
    return path


def _length(path: Sequence[Pixel]) -> float:
    return sum(hypot(path[i][1] - path[i - 1][1], path[i][0] - path[i - 1][0]) for i in range(1, len(path)))


def _canonicalize_cycle(path: list[Pixel]) -> list[Pixel]:
    """Rotate and orient a closed pixel cycle independently of scan order."""
    if len(path) < 4 or path[0] != path[-1]:
        return path
    cycle = path[:-1]
    candidates: list[tuple[Pixel, ...]] = []
    for sequence in (cycle, list(reversed(cycle))):
        for index in range(len(sequence)):
            rotated = sequence[index:] + sequence[:index]
            candidates.append(tuple(rotated))
    best = list(min(candidates))
    best.append(best[0])
    return best


def junction_regions(
    image: Sequence[Sequence[object]],
    *,
    max_corridor_px: int = 6,
) -> list[set[Pixel]]:
    """Find branch regions joined by short degree-2 corridors.

    A region is formed only when a walk from one semantic branch pixel reaches
    another branch pixel through degree-2 pixels within ``max_corridor_px``.
    Endpoints, loops, and longer ordinary strokes are not folded into it.
    """
    binary = [[int(bool(value)) for value in row] for row in image]
    if not binary or not binary[0] or max_corridor_px <= 0:
        return []
    height, width = len(binary), len(binary[0])
    branches = [
        (y, x)
        for y in range(height)
        for x in range(width)
        if binary[y][x] and _deg(binary, y, x) >= 3
    ]
    if len(branches) < 2:
        return []
    parent = {point: point for point in branches}

    def find(point: Pixel) -> Pixel:
        while parent[point] != point:
            parent[point] = parent[parent[point]]
            point = parent[point]
        return point

    def union(left: Pixel, right: Pixel) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    branch_set = set(branches)
    for source in branches:
        queue = [(source, 0)]
        seen = {source}
        while queue:
            (y, x), distance = queue.pop(0)
            if distance >= max_corridor_px:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not (dy or dx):
                        continue
                    neighbor = (y + dy, x + dx)
                    ny, nx = neighbor
                    if not (0 <= ny < height and 0 <= nx < width):
                        continue
                    if not binary[ny][nx] or neighbor in seen:
                        continue
                    if neighbor in branch_set:
                        union(source, neighbor)
                        continue
                    if _deg(binary, ny, nx) != 2:
                        continue
                    seen.add(neighbor)
                    queue.append((neighbor, distance + 1))

    grouped: dict[Pixel, set[Pixel]] = {}
    for branch in branches:
        grouped.setdefault(find(branch), set()).add(branch)
    return [group for group in grouped.values() if len(group) >= 2]


def skeleton_to_strokes(
    skeleton: Sequence[Sequence[object]],
    *,
    min_length_px: float = 8.0,
    scale: int = 1,
    junction_corridor_max_px: float = 0.0,
) -> list[Stroke]:
    image = [[int(bool(value)) for value in row] for row in skeleton]
    if not image or not image[0] or not any(any(row) for row in image):
        return []
    h, w = len(image), len(image[0])

    endpoints: list[Pixel] = []
    branches: list[Pixel] = []
    pixels: list[Pixel] = []

    for y in range(h):
        for x in range(w):
            if image[y][x]:
                pixels.append((y, x))
                d = _deg(image, y, x)
                if d == 1:
                    endpoints.append((y, x))
                elif d >= 3:
                    branches.append((y, x))

    soft_stop: set[Pixel] = set()
    if junction_corridor_max_px > 0:
        for region in junction_regions(
            image,
            max_corridor_px=max(1, int(round(junction_corridor_max_px))),
        ):
            soft_stop.update(region)
    keypoints = set(endpoints) | set(branches)
    visited: set[Pixel] = set()
    raw: list[list[Pixel]] = []

    # Adaptive minimum length: if total skeleton pixels is very small (< 35px, e.g. dots, commas),
    # drop threshold to 2px so punctuation is never discarded
    total_skel_px = len(pixels)
    scale = max(1, int(scale))
    effective_min_len = min(min_length_px, 2.0 * scale) if total_skel_px < 35 * scale * scale else min_length_px

    for ep in endpoints:
        if ep in visited:
            continue
        path = _trace(image, ep, visited, keypoints, soft_stop=soft_stop)
        if _length(path) >= effective_min_len:
            raw.append(path)

    for br in branches:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                ny, nx = br[0] + dy, br[1] + dx
                if 0 <= ny < h and 0 <= nx < w and image[ny][nx] and (ny, nx) not in visited:
                    visited.add(br)
                    path = [br] + _trace(image, (ny, nx), visited, keypoints, soft_stop=soft_stop)
                    if _length(path) >= effective_min_len:
                        raw.append(path)

    for pixel in pixels:
        if not image[pixel[0]][pixel[1]] or pixel in visited:
            continue
        path = _trace(
            image,
            pixel,
            visited,
            keypoints or set(),
            soft_stop=soft_stop,
        )
        if _length(path) >= effective_min_len:
            close_tol = max(1.5 * scale, 2.0)
            if len(path) >= 4 and hypot(path[0][1] - path[-1][1], path[0][0] - path[-1][0]) <= close_tol:
                if path[0] != path[-1]:
                    path.append(path[0])
                path = _canonicalize_cycle(path)
            raw.append(path)

    return [[(float(x), float(y)) for y, x in path] for path in raw]


def join_nearby_strokes(
    strokes: Sequence[Stroke],
    *,
    max_gap: float = 3.0,
    min_facing: float = 0.35,
    segment_guard: Callable[[Point, Point], bool] | None = None,
) -> list[Stroke]:
    """Join broken vector fragments when their endpoint tangents face each other.

    This operates after skeleton tracing, so a gap is bridged only when both
    fragments continue toward one another. It does not join branches merely
    because their endpoints are close.
    """
    work = [list(s) for s in strokes if len(s) >= 2]
    max_gap = max(0.0, float(max_gap))
    if len(work) < 2 or max_gap <= 0:
        return work

    def unit(a: Point, b: Point) -> tuple[float, float] | None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dy)
        return (dx / length, dy / length) if length > 1e-9 else None

    def candidates(i: int, j: int):
        a, b = work[i], work[j]
        options = (
            (a[-1], a[-2], b[0], b[1], False, False, unit(a[-2], a[-1]), unit(b[0], b[1]), 1.0),
            (a[-1], a[-2], b[-1], b[-2], False, True, unit(a[-2], a[-1]), unit(b[-1], b[-2]), 1.0),
            (a[0], a[1], b[0], b[1], True, False, unit(a[0], a[1]), unit(b[0], b[1]), -1.0),
            (a[0], a[1], b[-1], b[-2], True, True, unit(a[0], a[1]), unit(b[-1], b[-2]), -1.0),
        )
        best = None
        for left, _left_prev, right, _right_next, rev_a, rev_b, ta, tb, left_sign in options:
            dx, dy = right[0] - left[0], right[1] - left[1]
            gap = hypot(dx, dy)
            if gap > max_gap or gap <= 1e-9:
                continue
            direction = (dx / gap, dy / gap)
            if ta is None or tb is None:
                continue
            # The left tangent must point into the gap and the right tangent
            # must point back into the right-hand fragment.
            left_dot = ta[0] * direction[0] + ta[1] * direction[1]
            if left_dot * left_sign < min_facing:
                continue
            if tb[0] * direction[0] + tb[1] * direction[1] < min_facing:
                continue
            if segment_guard is not None and not segment_guard(left, right):
                continue
            if best is None or gap < best[0]:
                best = (gap, rev_a, rev_b)
        return best

    while True:
        best_pair = None
        # Only endpoint pairs in neighboring cells can be within max_gap. The
        # previous all-pairs scan became quadratic for dense skeleton fragments.
        cell = max(max_gap, 1.0)
        endpoint_grid: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for index, stroke in enumerate(work):
            endpoint_grid.setdefault((int(stroke[0][0] // cell), int(stroke[0][1] // cell)), []).append((index, 0))
            endpoint_grid.setdefault((int(stroke[-1][0] // cell), int(stroke[-1][1] // cell)), []).append((index, -1))
        pair_candidates: set[tuple[int, int]] = set()
        for index, stroke in enumerate(work):
            for endpoint in (stroke[0], stroke[-1]):
                gx, gy = int(endpoint[0] // cell), int(endpoint[1] // cell)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for other, _ in endpoint_grid.get((gx + dx, gy + dy), ()):
                            if other != index:
                                pair_candidates.add((min(index, other), max(index, other)))
        for i, j in sorted(pair_candidates):
            candidate = candidates(i, j)
            if candidate and (best_pair is None or candidate[0] < best_pair[0]):
                best_pair = (candidate[0], i, j, candidate[1], candidate[2])
        if best_pair is None:
            break
        _, i, j, rev_a, rev_b = best_pair
        a = list(reversed(work[i])) if rev_a else work[i]
        b = list(reversed(work[j])) if rev_b else work[j]
        merged = a + [b[0]] + b[1:]
        work[i] = merged
        work.pop(j)
    return work


def _project_point_to_seg(p: Point, a: Point, b: Point) -> tuple[float, Point]:
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-12:
        return hypot(p[0] - a[0], p[1] - a[1]), a
    t = max(0.0, min(1.0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab_len_sq))
    proj = (a[0] + t * abx, a[1] + t * aby)
    dist = hypot(p[0] - proj[0], p[1] - proj[1])
    return dist, proj


def join_gaps_by_outline(
    strokes: Sequence[Stroke],
    ink_test: Callable[[Point, Point], bool],
    *,
    min_gap: float = 1e-4,
    max_gap: float = 0.5,
) -> list[Stroke]:
    """Join a stroke end to the nearest in-ink point on another stroke."""
    work = [list(stroke) for stroke in strokes if len(stroke) >= 2]
    if len(work) < 2 or max_gap <= min_gap:
        return work

    # Pass 1: snap near-T-junction endpoints directly to the host stroke segment within ink
    for i in range(len(work)):
        for is_start in (True, False):
            pt = work[i][0] if is_start else work[i][-1]
            best_snap = None
            best_d = max_gap
            for j in range(len(work)):
                if i == j:
                    continue
                other = work[j]
                for k in range(len(other) - 1):
                    a, b = other[k], other[k + 1]
                    d, proj = _project_point_to_seg(pt, a, b)
                    if 1e-6 < d < best_d and ink_test(pt, proj):
                        best_d = d
                        best_snap = (j, k, proj)
            if best_snap:
                j, k, proj = best_snap
                if is_start:
                    work[i][0] = proj
                else:
                    work[i][-1] = proj
                a, b = work[j][k], work[j][k + 1]
                if hypot(proj[0] - a[0], proj[1] - a[1]) > 0.02 and hypot(proj[0] - b[0], proj[1] - b[1]) > 0.02:
                    work[j].insert(k + 1, proj)

    def stroke_len(stroke: Stroke) -> float:
        return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(stroke, stroke[1:]))

    for _ in range(len(work) * 4):
        best: tuple[float, int, int, bool, int, int] | None = None
        for i, first in enumerate(work):
            for end_is_start, point in ((True, first[0]), (False, first[-1])):
                for j, second in enumerate(work):
                    if i == j:
                        continue
                    for index, vertex in enumerate(second):
                        gap = hypot(vertex[0] - point[0], vertex[1] - point[1])
                        if (gap > 1e-6 and gap < min_gap) or gap > max_gap:
                            continue
                        interior = 0 < index < len(second) - 1
                        if interior and any(
                            hypot(point[0] - other[0], point[1] - other[1]) < min_gap
                            for other in second
                        ):
                            continue
                        if gap > 0.2 and not ink_test(point, vertex):
                            continue
                        candidate = (gap, 1 if interior else 0, i, end_is_start, j, index)
                        if best is None or candidate < best:
                            best = candidate
        if best is None:
            break
        _gap, _interior, i, end_is_start, j, index = best
        first = list(reversed(work[i])) if end_is_start else list(work[i])
        second = list(work[j])
        left = list(reversed(second[: index + 1]))
        right = list(second[index:])
        chosen, leftover = (right, left) if stroke_len(right) >= stroke_len(left) else (left, right)
        merged = first + chosen
        for idx in sorted((i, j), reverse=True):
            work.pop(idx)
        work.append(merged)
        if len(leftover) >= 2 and stroke_len(leftover) >= min_gap:
            work.append(leftover)
    return work


def bitmap_to_strokes(
    bitmap: Sequence[Sequence[object]],
    *,
    min_length_frac: float = 0.05,
    min_length_px: float | None = None,
    close_px: int = 0,
    normalize_mode: str = "auto",
    preprocess_scale: int = 1,
) -> list[Stroke]:
    binary = _as_binary(bitmap)
    if not binary:
        return []
    preprocess_scale = max(1, int(preprocess_scale))

    # 0. De-noise: закрыть 1-px дырки (кольца/лишние ветви в ZS)
    binary = _fill_holes(binary)

    # 0.5. Точки: мелкие компактные компоненты → кружки (ZS их иначе съедает)
    binary, dot_strokes = _extract_dots(binary, scale=preprocess_scale)

    # 1. Primary Pre-processing: Line Thickness Normalization
    binary = normalize_line_thickness(binary, mode=normalize_mode, scale=preprocess_scale)

    # 2. Pre-processing: Gap Closing
    binary = _close_binary(binary, int(close_px) * preprocess_scale, scale=preprocess_scale)

    # A component made entirely of extracted dots has no skeleton left.
    if not any(any(row) for row in binary):
        return dot_strokes

    # 3. Skeletonization: grassfire ridge + protected Zhang-Suen thinning.
    skeleton = grassfire_skeletonize(binary)

    # 3.5. Despur: срезать короткие шпоры до трассировки
    if skeleton and skeleton[0]:
        radius = _skeleton_radii(binary, skeleton, 2.5 * preprocess_scale)
        skeleton = _prune_spurs(
            skeleton,
            min_len=3 * preprocess_scale,
            radius=radius,
            max_spur_radius=2.5 * preprocess_scale,
        )
        skeleton = _bridge_endpoint_gaps(skeleton, max_gap=2 * preprocess_scale)

    # 4. Adaptive thresholding for stroke length
    threshold = min_length_px if min_length_px is not None else max(6.0, len(binary) * min_length_frac)
    return dot_strokes + skeleton_to_strokes(skeleton, min_length_px=threshold)
