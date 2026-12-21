"""Independent, synthetic source with known coordinates. No system fonts required."""
import math
import zipfile
from xml.etree import ElementTree

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from plotter_font.__main__ import main
from plotter_font.engine.pipeline.batch import convert_font_report
from plotter_font.engine.pipeline.glyph import _round_centerline


@pytest.fixture
def font(tmp_path):
    source = tmp_path / "blocks.ttf"
    fb = FontBuilder(1000, isTTF=True)
    boxes = {"A": (0, 0, 400, 800), "x": (0, 0, 200, 400),
             "p": (0, -200, 200, 400), "degree": (0, 600, 150, 750)}
    fb.setupGlyphOrder([".notdef", *boxes])
    fb.setupCharacterMap(dict(zip(map(ord, "Axр°"), boxes)))
    glyphs = {".notdef": TTGlyphPen(None).glyph()}
    for name, (x, y, r, t) in boxes.items():
        pen = TTGlyphPen(None)
        pen.moveTo((x, y))
        for pt in ((x, t), (r, t), (r, y)):
            pen.lineTo(pt)
        pen.closePath()
        glyphs[name] = pen.glyph()
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({name: (600, 0) for name in glyphs})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "Blocks", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    fb.setupPost()
    fb.save(source)
    return source


def test_outline_geometry(font, tmp_path):
    result = convert_font_report(font, tmp_path / "test.lff", mode="outline", lff_em=10)
    assert result.converted == 4
    for char, (width, low, high) in zip("Axр°", [(4, 2, 10), (2, 2, 6), (2, 0, 6), (1.5, 8, 9.5)]):
        contour = result.glyphs[ord(char)][0]
        assert contour[0] == contour[-1]
        xs, ys = zip(*contour)
        assert (max(xs) - min(xs), min(ys), max(ys)) == pytest.approx((width, low, high))


@pytest.mark.parametrize("fmt", ["lff", "gfont", "svg"])
def test_cli(font, tmp_path, fmt):
    out = tmp_path / ("out." + fmt)
    args = [str(font), str(out), "--mode", "outline", "--text", "Aр"]
    assert main(args) == 0
    original = out.read_bytes()
    assert str(tmp_path).encode() not in original
    if fmt == "svg":
        assert len(ElementTree.parse(out).findall(".//{*}glyph")) == 2
    elif fmt == "gfont":
        with zipfile.ZipFile(out) as z:
            assert {"65", "1088"} <= set(z.namelist())
    else:
        assert b"[0041]" in original and b"[0440]" in original
    with pytest.raises(SystemExit):
        main(args)
    assert main([*args[:2], "--text", "Ж", "--force"]) == 1
    assert out.read_bytes() == original


def test_centerlines_finite(font, tmp_path):
    result = convert_font_report(font, tmp_path / "out.svg", fmt="svg", quality="draft")
    assert result.converted and not result.failed
    for strokes in result.glyphs.values():
        assert all(math.isfinite(v) for s in strokes for pt in s for v in pt)


def test_rounding_respects_ink():
    points = [(0, 0), (2, 0), (3, 2)]
    assert _round_centerline(points, set(), lambda a,b: False, .12, .014) == points
    path = _round_centerline(points, set(), lambda a,b: True, .12, .014)
    assert (path[0], path[-1]) == (points[0], points[-1])
    assert min(math.dist(p, points[1]) for p in path) <= .12 + 1e-8
