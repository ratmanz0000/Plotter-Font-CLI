"""Compare the unified Rust fontconv backend with the product pipeline."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from plotter_font.engine.common.skeleton import (
    _distance_to_background,
    _fill_holes,
    grassfire_skeletonize,
    skeletonize_binary,
)
from plotter_font.engine.pipeline import rust_native
from plotter_font.engine.pipeline.rust_centerline import skeletonize_centerline

_ROOT = Path(__file__).resolve().parents[1]
_NATIVE_NAME = (
    "p_plotter_fontconv.dll" if os.name == "nt"
    else "libp_plotter_fontconv.dylib" if sys.platform == "darwin"
    else "libp_plotter_fontconv.so"
)
_NATIVE_LIBRARY = _ROOT / "native" / "fontconv" / "target" / "release" / _NATIVE_NAME
_REFERENCE_FONTS = [
    Path(r"tests/local-fonts/") / name
    for name in ("LeoHand.ttf", "Zeequada.ttf", "Sacramento.ttf", "Compact.ttf")
]


@pytest.fixture
def rust_library(monkeypatch: pytest.MonkeyPatch) -> None:
    value = os.environ.get("P_PLOTTER_RUST_FONTCONV", "auto")
    path = _NATIVE_LIBRARY if value.lower() == "auto" else Path(value)
    if not path.is_file():
        pytest.skip("Build native/fontconv with cargo build --release first")
    monkeypatch.setenv("P_PLOTTER_RUST_FONTCONV", str(path))


def _random_masks(count: int = 100):
    rng = np.random.default_rng(312)
    masks = [
        np.zeros((3, 5), dtype=np.uint8),
        np.ones((12, 12), dtype=np.uint8),
        np.eye(9, dtype=np.uint8),
        np.pad(np.ones((5, 11), dtype=np.uint8), 2),
    ]
    masks.extend((rng.random((23, 19)) < 0.65).astype(np.uint8) for _ in range(count))
    return masks


def test_python_backend_is_available_without_native_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("P_PLOTTER_RUST_FONTCONV", raising=False)
    monkeypatch.delenv("P_PLOTTER_RUST_CENTERLINE", raising=False)
    bitmap = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    assert skeletonize_centerline(bitmap) == skeletonize_binary(bitmap)
    assert rust_native.enabled() is False


def test_legacy_environment_variable_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("P_PLOTTER_RUST_FONTCONV", raising=False)
    monkeypatch.setenv("P_PLOTTER_RUST_CENTERLINE", "auto")
    assert rust_native.enabled() is True


def test_explicit_bad_library_path_is_not_silently_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("P_PLOTTER_RUST_FONTCONV", str(tmp_path / "missing-library"))
    with pytest.raises(OSError):
        skeletonize_centerline([[True]])
    with pytest.raises(OSError):
        grassfire_skeletonize([[1, 1, 1, 1]])


def test_native_zs_matches_python_on_binary_masks(rust_library: None) -> None:
    for mask in _random_masks():
        bitmap = mask.tolist()
        assert skeletonize_centerline(bitmap) == skeletonize_binary(bitmap)


def test_native_zs_protected_matches_python(rust_library: None) -> None:
    rng = np.random.default_rng(77)
    for mask in _random_masks(30):
        bitmap = mask.astype(bool).tolist()
        protected = {
            (int(y), int(x))
            for y, x in zip(*np.nonzero(rng.random(mask.shape) < 0.15))
        }
        assert skeletonize_binary(bitmap, protected=protected) == rust_native.zs_thin_protected(bitmap, protected)


def test_native_chamfer_dt_matches_python(rust_library: None) -> None:
    for mask in _random_masks(40):
        bitmap = mask.astype(bool).tolist()
        native = rust_native.distance_to_background(bitmap)
        assert native == _distance_to_background(bitmap)


def test_native_grassfire_ridge_matches_python(rust_library: None) -> None:
    for mask in _random_masks(40):
        bitmap = mask.astype(bool).tolist()
        distance = _distance_to_background(bitmap)
        native = rust_native.grassfire_ridge(bitmap, distance)
        assert native == _python_ridge(bitmap, distance)


def test_native_fill_holes_matches_python(rust_library: None) -> None:
    for mask in _random_masks(40):
        bitmap = mask.astype(bool).tolist()
        assert rust_native.fill_holes(bitmap) == _fill_holes(bitmap)


def test_native_corridor_matches_python(rust_library: None) -> None:
    from plotter_font.engine.pipeline.glyph import _segment_inside_ink

    rng = random.Random(4242)
    for _ in range(40):
        width, height = rng.randint(3, 40), rng.randint(3, 40)
        bitmap = [[rng.random() < 0.6 for _ in range(width)] for _ in range(height)]
        for _ in range(20):
            a = (rng.uniform(-2, width + 2), rng.uniform(-2, height + 2))
            b = (rng.uniform(-2, width + 2), rng.uniform(-2, height + 2))
            tolerance = rng.choice([1, 1, 2])
            assert (
                rust_native.segment_inside_ink(bitmap, a, b, tolerance)
                == _segment_inside_ink(bitmap, a, b, tolerance_px=tolerance)
            )
        point = (rng.uniform(-2, width + 1), rng.uniform(-2, height + 1))
        px, py = round(point[0]), round(point[1])
        expected = any(
            0 <= ny < height and 0 <= nx < width and bitmap[ny][nx]
            for ny in range(py - 1, py + 2)
            for nx in range(px - 1, px + 2)
        )
        assert rust_native.point_in_corridor(bitmap, point[0], point[1]) == expected
        stroke = [
            (rng.uniform(-2, width + 2), rng.uniform(-2, height + 2))
            for _ in range(rng.randint(2, 8))
        ]
        expected_all = all(
            _segment_inside_ink(bitmap, a, b) for a, b in zip(stroke, stroke[1:])
        )
        assert rust_native.stroke_inside_all(bitmap, stroke) == expected_all


def test_native_components_match_python(rust_library: None) -> None:
    from plotter_font.engine.common.skeleton import _component_has_hole, _components

    for mask in _random_masks(40):
        bitmap = mask.astype(bool).tolist()
        native = rust_native.components(bitmap)
        python = _components(bitmap)
        assert native == python
    ring = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]
    assert rust_native.component_has_hole(ring) == _component_has_hole(ring)
    blob = [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert rust_native.component_has_hole(blob) == _component_has_hole(blob)


def _python_ridge(bitmap: list[list[bool]], distance: list[list[float]]) -> list[list[bool]]:
    height, width = len(bitmap), len(bitmap[0])
    ridge = [[False] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            d = distance[y][x]
            if not bitmap[y][x] or d <= 0:
                continue
            higher = any(
                0 <= y + dy < height and 0 <= x + dx < width and distance[y + dy][x + dx] > d
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if dy or dx
            )
            if not higher:
                ridge[y][x] = True
    return ridge


def test_native_grassfire_skeleton_matches_python(rust_library: None) -> None:
    for mask in _random_masks(25):
        bitmap = mask.astype(bool).tolist()
        assert grassfire_skeletonize(bitmap) == _python_grassfire(bitmap)


def _python_grassfire(bitmap: list[list[bool]]) -> list[list[int]]:
    """Reference result: run the Python implementations with native disabled."""
    source = bitmap
    if not source or not any(any(row) for row in source):
        return []
    distance = _distance_to_background(source)
    ridge = _python_ridge(source, distance)
    ridge_thin = _python_zs(ridge)
    protected = {
        (y, x)
        for y, row in enumerate(ridge_thin)
        for x, value in enumerate(row)
        if value
    }
    return _python_zs(source, protected)


def _python_zs(bitmap, protected=None):
    import importlib

    module = importlib.import_module("plotter_font.engine.common.skeleton")
    original = module.__dict__["skeletonize_binary"]
    # Call the pure-Python implementation by temporarily clearing the env flag.
    env_names = ("P_PLOTTER_RUST_FONTCONV", "P_PLOTTER_RUST_CENTERLINE")
    import os

    saved = {name: os.environ.pop(name, None) for name in env_names}
    try:
        return original(bitmap, protected=protected)
    finally:
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value


def test_native_auto_resolves_built_library(rust_library: None, monkeypatch: pytest.MonkeyPatch) -> None:
    if not _NATIVE_LIBRARY.is_file():
        pytest.skip("Default release library not built")
    monkeypatch.setenv("P_PLOTTER_RUST_FONTCONV", "auto")
    bitmap = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    assert skeletonize_centerline(bitmap) == skeletonize_binary(bitmap)


@pytest.mark.parametrize("reference_font", _REFERENCE_FONTS, ids=lambda path: path.stem)
@pytest.mark.parametrize("skeleton", ["zs", "grassfire"])
def test_native_preserves_converted_font_geometry(
    rust_library: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reference_font: Path, skeleton: str
) -> None:
    from plotter_font.engine.pipeline.batch import convert_font_report

    if not reference_font.is_file():
        pytest.skip("Reference TTF not present")
    native_path = os.environ["P_PLOTTER_RUST_FONTCONV"]
    kwargs = dict(
        codepoints=[ord(char) for char in "АЖШрозуё.-"],
        quality="draft",
        skeleton=skeleton,
        extra_formats=["gfont", "svg"],
    )
    monkeypatch.delenv("P_PLOTTER_RUST_FONTCONV")
    python_result = convert_font_report(reference_font, tmp_path / "python.lff", **kwargs)
    monkeypatch.setenv("P_PLOTTER_RUST_FONTCONV", native_path)
    rust_result = convert_font_report(reference_font, tmp_path / "rust.lff", **kwargs)
    assert rust_result.failed == python_result.failed == 0
    assert python_result.converted >= 8
    assert rust_result.glyphs == python_result.glyphs
    for extension in ("lff", "gfont", "svg"):
        assert (tmp_path / f"rust.{extension}").read_bytes() == (tmp_path / f"python.{extension}").read_bytes()
