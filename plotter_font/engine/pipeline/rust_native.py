"""Single native bridge for the font-conversion pipeline (Rust backend).

Loads ``p_plotter_fontconv`` (native/fontconv) once and exposes the hot
pixel stages of ``common/skeleton.py`` as Python functions. Enabled only when
``P_PLOTTER_RUST_FONTCONV`` (or the legacy ``P_PLOTTER_RUST_CENTERLINE``) is
set to ``auto`` or an explicit library path; without the variable every
function falls back to the pure-Python implementation.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

_LIBRARY_ENV = "P_PLOTTER_RUST_FONTCONV"
_LEGACY_ENV = "P_PLOTTER_RUST_CENTERLINE"
_ABI_VERSION = 1
_ERROR_STATUSES = {1: "invalid arguments", 2: "native panic"}


def _resolve_library_path(value: str) -> Path:
    """Resolve an explicit library path or the locally built native backend."""
    if value.lower() != "auto":
        return Path(value).expanduser().resolve()
    if sys.platform == "win32":
        name = "p_plotter_fontconv.dll"
    elif sys.platform == "darwin":
        name = "libp_plotter_fontconv.dylib"
    else:
        name = "libp_plotter_fontconv.so"
    if getattr(sys, "frozen", False):
        path = Path(sys._MEIPASS) / "native" / name  # type: ignore[attr-defined]
    else:
        root = Path(__file__).resolve().parents[3]
        path = root / "native" / "fontconv" / "target" / "release" / name
    if not path.is_file():
        raise FileNotFoundError(f"Rust fontconv library was not found: {path}")
    return path


def _configured_path() -> str:
    value = os.environ.get(_LIBRARY_ENV, "").strip()
    if not value:
        value = os.environ.get(_LEGACY_ENV, "").strip()
    return value


def enabled() -> bool:
    """True when a native library is explicitly configured for this process."""
    return bool(_configured_path())


@lru_cache(maxsize=4)
def _load_library(path: str) -> ctypes.CDLL:
    """Load the explicitly selected native library and validate its ABI."""
    library = ctypes.CDLL(str(Path(path).resolve()))
    library.pfontconv_abi_version.restype = ctypes.c_uint
    version = library.pfontconv_abi_version()
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Rust fontconv ABI mismatch: library reports {version}, expected {_ABI_VERSION}"
        )
    pointer_u8 = ctypes.POINTER(ctypes.c_uint8)
    pointer_f64 = ctypes.POINTER(ctypes.c_double)
    pointer_u64 = ctypes.POINTER(ctypes.c_uint64)
    signatures = {
        "pfontconv_zs_thin": (
            [pointer_u8, pointer_u8, ctypes.c_size_t, ctypes.c_size_t],
            ctypes.c_int,
        ),
        "pfontconv_zs_thin_protected": (
            [pointer_u8, pointer_u8, pointer_u8, ctypes.c_size_t, ctypes.c_size_t],
            ctypes.c_int,
        ),
        "pfontconv_chamfer_dt": (
            [pointer_u8, pointer_f64, ctypes.c_size_t, ctypes.c_size_t],
            ctypes.c_int,
        ),
        "pfontconv_grassfire_ridge": (
            [pointer_f64, pointer_u8, pointer_u8, ctypes.c_size_t, ctypes.c_size_t],
            ctypes.c_int,
        ),
        "pfontconv_fill_holes": (
            [pointer_u8, pointer_u8, ctypes.c_size_t, ctypes.c_size_t],
            ctypes.c_int,
        ),
        "pfontconv_build_safe_mask": (
            [pointer_u8, pointer_u8, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int64],
            ctypes.c_int,
        ),
        "pfontconv_segment_inside": (
            [
                pointer_u8,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.c_int,
        ),
        "pfontconv_stroke_inside_all": (
            [
                pointer_u8,
                ctypes.c_size_t,
                ctypes.c_size_t,
                pointer_f64,
                pointer_u64,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
            ],
            ctypes.c_int,
        ),
        "pfontconv_components": (
            [
                pointer_u8,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ],
            ctypes.c_int,
        ),
        "pfontconv_component_has_hole": (
            [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int32)],
            ctypes.c_int,
        ),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = restype
    return library


def _library() -> ctypes.CDLL:
    value = _configured_path()
    handle = _library_handles.get(value)
    if handle is None:
        handle = _load_library(str(_resolve_library_path(value)))
        _library_handles.clear()
        _library_handles[value] = handle
    return handle


_library_handles: dict[str, ctypes.CDLL] = {}


def _mask(bitmap) -> np.ndarray:
    pixels = np.ascontiguousarray(bitmap, dtype=np.uint8)
    if pixels.ndim != 2:
        raise ValueError("bitmap rows must have equal lengths")
    return pixels


def _check_status(status: int, function: str) -> None:
    if status != 0:
        reason = _ERROR_STATUSES.get(status, f"status {status}")
        raise RuntimeError(f"Rust fontconv {function} failed ({reason})")


def zs_thin(bitmap: list[list[bool]]) -> list[list[int]]:
    """Thin a binary mask with the native Zhang–Suen backend."""
    pixels = _mask(bitmap)
    output = np.zeros_like(pixels)
    pointer = ctypes.POINTER(ctypes.c_uint8)
    status = _library().pfontconv_zs_thin(
        pixels.ctypes.data_as(pointer),
        output.ctypes.data_as(pointer),
        pixels.shape[1],
        pixels.shape[0],
    )
    _check_status(status, "zs_thin")
    return output.tolist()


def zs_thin_protected(
    bitmap: list[list[bool]], protected: set[tuple[int, int]]
) -> list[list[int]]:
    """Thin a binary mask while keeping ``protected`` source pixels."""
    pixels = _mask(bitmap)
    prot = np.zeros_like(pixels)
    height, width = pixels.shape
    for y, x in protected:
        if 0 <= y < height and 0 <= x < width:
            prot[y, x] = 1
    output = np.zeros_like(pixels)
    pointer = ctypes.POINTER(ctypes.c_uint8)
    status = _library().pfontconv_zs_thin_protected(
        pixels.ctypes.data_as(pointer),
        prot.ctypes.data_as(pointer),
        output.ctypes.data_as(pointer),
        width,
        height,
    )
    _check_status(status, "zs_thin_protected")
    return output.tolist()


def distance_to_background(bitmap: list[list[bool]]) -> list[list[float]]:
    """Chamfer distance to background (orthogonal 1.0, diagonal sqrt(2))."""
    pixels = _mask(bitmap)
    output = np.zeros_like(pixels, dtype=np.float64)
    status = _library().pfontconv_chamfer_dt(
        pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pixels.shape[1],
        pixels.shape[0],
    )
    _check_status(status, "chamfer_dt")
    return output.tolist()


def grassfire_ridge(
    source: list[list[bool]], distance: list[list[float]]
) -> list[list[bool]]:
    """Local maxima of the distance field (grassfire ridge detector)."""
    pixels = _mask(source)
    dist = np.ascontiguousarray(distance, dtype=np.float64)
    if dist.shape != pixels.shape:
        raise ValueError("distance mask must match the source shape")
    output = np.zeros_like(pixels)
    status = _library().pfontconv_grassfire_ridge(
        dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pixels.shape[1],
        pixels.shape[0],
    )
    _check_status(status, "grassfire_ridge")
    return output.astype(bool).tolist()


def fill_holes(bitmap: list[list[bool]]) -> list[list[bool]]:
    """Fill background pixels whose 8-neighbourhood holds >= 7 ink pixels."""
    pixels = _mask(bitmap)
    output = np.zeros_like(pixels)
    pointer = ctypes.POINTER(ctypes.c_uint8)
    status = _library().pfontconv_fill_holes(
        pixels.ctypes.data_as(pointer),
        output.ctypes.data_as(pointer),
        pixels.shape[1],
        pixels.shape[0],
    )
    _check_status(status, "fill_holes")
    return output.astype(bool).tolist()


_SAFE_CACHE_MAX = 4
_safe_cache: dict[int, tuple] = {}


def safe_mask(bitmap, radius: int = 1) -> np.ndarray:
    """Return the dilated view from one stable cache entry."""
    return _corridor_masks(bitmap, radius)[0]


def _corridor_masks(bitmap, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Dilated ink mask (square window of the given radius), cached per bitmap.

    Matches ``corridor_point``/``_segment_inside_ink`` window semantics:
    ``safe[y, x] == 1`` iff any source pixel within the clamped square window
    is ink. The cache holds strong references to the bitmaps, so ``id()`` keys
    stay valid.
    """
    bitmap_id = id(bitmap)
    cached = _safe_cache.get(bitmap_id)
    if cached is not None and cached[0][1] == radius:
        return cached[1], cached[2]
    pixels = _mask(bitmap)
    key = (bitmap_id, radius, pixels.shape)
    mask = np.zeros_like(pixels)
    status = _library().pfontconv_build_safe_mask(
        pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pixels.shape[1],
        pixels.shape[0],
        int(radius),
    )
    _check_status(status, "build_safe_mask")
    if len(_safe_cache) >= _SAFE_CACHE_MAX:
        _safe_cache.clear()
    _safe_cache[key[0]] = (key, mask, pixels, bitmap)
    return mask, pixels


def segment_inside_ink(
    bitmap, a: tuple[float, float], b: tuple[float, float], tolerance_px: int = 1
) -> bool:
    """Native port of ``glyph._segment_inside_ink``."""
    if not bitmap or not bitmap[0]:
        return False
    mask = safe_mask(bitmap, tolerance_px)
    height, width = mask.shape
    distance = math.hypot(b[0] - a[0], b[1] - a[1])
    steps = max(1, math.ceil(distance * 1.5))
    result = ctypes.c_int32(0)
    status = _library().pfontconv_segment_inside(
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        width,
        height,
        float(a[0]),
        float(a[1]),
        float(b[0]),
        float(b[1]),
        steps,
        ctypes.byref(result),
    )
    _check_status(status, "segment_inside")
    return bool(result.value)


def stroke_inside_all(bitmap, stroke: list[tuple[float, float]]) -> bool:
    """All consecutive segments of ``stroke`` stay inside the ink corridor."""
    if len(stroke) < 2:
        return True
    mask = safe_mask(bitmap, 1)
    height, width = mask.shape
    coords = np.ascontiguousarray(
        [value for point in stroke for value in point], dtype=np.float64
    )
    segments = len(stroke) - 1
    steps = np.empty(segments, dtype=np.uint64)
    for index in range(segments):
        a = stroke[index]
        b = stroke[index + 1]
        steps[index] = max(1, math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) * 1.5))
    result = ctypes.c_int32(0)
    status = _library().pfontconv_stroke_inside_all(
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        width,
        height,
        coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        steps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        segments,
        ctypes.byref(result),
    )
    _check_status(status, "stroke_inside_all")
    return bool(result.value)


def point_in_corridor(bitmap, x: float, y: float) -> bool:
    """Native port of ``corridor_point``: any ink within the 3x3 window.

    The point itself may lie outside the bitmap while its window still
    intersects the ink, so the window is clamped instead of the center.
    The raw (non-dilated) bitmap is checked — the safe mask would widen
    the window by another radius.
    """
    if len(bitmap) == 0 or len(bitmap[0]) == 0:
        return False
    # Другой воркер может очистить общий кэш после возврата из DLL.
    _, raw = _corridor_masks(bitmap, 1)
    height, width = raw.shape
    px, py = round(x), round(y)
    ny0, ny1 = max(0, py - 1), min(height - 1, py + 1)
    nx0, nx1 = max(0, px - 1), min(width - 1, px + 1)
    if ny0 > ny1 or nx0 > nx1:
        return False
    return bool(raw[ny0:ny1 + 1, nx0:nx1 + 1].any())


def components(bitmap: list[list[bool]]) -> list[list[tuple[int, int]]]:
    """Native port of ``skeleton._components`` (8-connected DFS components)."""
    pixels = _mask(bitmap)
    height, width = pixels.shape
    count = width * height
    labels = np.zeros(count, dtype=np.int32)
    offsets = np.zeros(count + 1, dtype=np.int64)
    flat = np.zeros(2 * count, dtype=np.uint32)
    n_components = ctypes.c_int32(0)
    n_pixels = ctypes.c_int64(0)
    status = _library().pfontconv_components(
        pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        width,
        height,
        ctypes.byref(n_components),
        ctypes.byref(n_pixels),
    )
    _check_status(status, "components")
    pairs = flat[: int(n_pixels.value)].reshape(-1, 2)
    result: list[list[tuple[int, int]]] = []
    bounds = offsets[: int(n_components.value) + 1]
    for index in range(int(n_components.value)):
        chunk = pairs[bounds[index]:bounds[index + 1]]
        result.append([(int(y), int(x)) for y, x in chunk])
    return result


def component_has_hole(pixels: list[tuple[int, int]]) -> bool:
    """Native port of ``skeleton._component_has_hole``."""
    if not pixels:
        return False
    buffer = np.asarray(pixels, dtype=np.uint32).reshape(-1)
    result = ctypes.c_int32(0)
    status = _library().pfontconv_component_has_hole(
        buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(pixels),
        ctypes.byref(result),
    )
    _check_status(status, "component_has_hole")
    return bool(result.value)
