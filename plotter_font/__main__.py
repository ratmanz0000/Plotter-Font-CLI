"""Convert TTF/OTF to pen plotter strokes without a GUI."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .engine.pipeline.batch import convert_font_report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="plotter-font", description=__doc__)
    parser.add_argument("font", type=Path)
    parser.add_argument("output", type=Path, help="Output .lff, .gfont or .svg font")
    parser.add_argument("--text", help="Only convert characters used in this string")
    parser.add_argument("--quality", choices=["draft", "balanced", "print", "gd"], default="balanced")
    parser.add_argument("--mode", choices=["centerline", "outline"], default="centerline")
    parser.add_argument("--force", action="store_true", help="Replace existing output")
    args = parser.parse_args(argv)
    src, out = args.font, args.output
    fmt = out.suffix.lower()[1:]
    if not src.is_file() or src.suffix.lower() not in (".ttf", ".otf"):
        parser.error("Expected an existing .ttf or .otf file")
    if fmt not in ("lff", "gfont", "svg") or out.resolve() == src.resolve():
        parser.error("Expected a distinct .lff, .gfont or .svg output")
    if out.exists() and not args.force:
        parser.error("File already exists. Pass --force to replace it")
    codes = None if args.text is None else sorted({ord(c) for c in args.text if not c.isspace()})
    if codes == []:
        parser.error("No visible characters requested")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            target = Path(tmp) / ("font." + fmt)
            result = convert_font_report(src, target, fmt=fmt, quality=args.quality,
                                         mode=args.mode, codepoints=codes)
            print(json.dumps({"converted": result.converted, "failed": result.failed,
                              "missing": result.missing_count, "blank": result.blank_count}))
            if not result.converted or result.failed or not target.is_file():
                return 1
            if args.force:
                target.replace(out)
            else:
                data = target.read_bytes()
                with out.open("xb") as stream:
                    stream.write(data)
        return 2 if codes and result.missing_count else 0
    except Exception as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
