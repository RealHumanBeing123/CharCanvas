"""Command line: python -m charcanvas picture.jpg -w 100 -o art.txt"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .convert import CHARSETS, DITHERS, STYLES, Options, blank_color, convert, load_image
from .render import FORMATS, format_for, save_art, to_ansi, to_text

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".bmp", ".gif", ".webp", ".tif", ".tiff", ".ico",
              ".ppm", ".pgm", ".pbm", ".tga", ".jfif"}


def expand_inputs(paths) -> list:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            out.append(p)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="charcanvas", description="Turn pictures into text art.")
    p.add_argument("inputs", nargs="+", help="pictures, or folders of pictures")
    p.add_argument("-w", "--width", type=int, default=100, help="characters per line (default 100)")
    p.add_argument("--style", choices=list(STYLES), default="ramp",
                   help="ramp, edges, shape, braille or halfblock")
    p.add_argument("--charset", default="simple", help="one of %s, or custom" % ", ".join(CHARSETS))
    p.add_argument("--chars", default=None, help="your own characters (implies --charset custom)")
    p.add_argument("--aspect", type=float, default=0.5, help="letter width / height (default 0.5)")
    p.add_argument("--brightness", type=int, default=0)
    p.add_argument("--contrast", type=int, default=0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--sharpen", type=float, default=0.0)
    p.add_argument("--no-auto-levels", action="store_true")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--light-page", action="store_true", help="dark letters on a light page")
    p.add_argument("--dither", choices=list(DITHERS), default="none")
    p.add_argument("--threshold", type=int, default=50, help="braille / half blocks (0-100)")
    p.add_argument("--edge-threshold", type=int, default=30)
    p.add_argument("--no-edge-fill", action="store_true", help="outline style: leave flat areas empty")
    p.add_argument("--color", action="store_true", help="keep the picture's colours")
    p.add_argument("-o", "--output", help="file to write; the ending picks the format (.txt .png .html .ansi .md)")
    p.add_argument("--out-dir", help="write one file per picture into this folder")
    p.add_argument("--format", choices=list(FORMATS), default=None, help="format for --out-dir (default txt)")
    p.add_argument("--font-size", type=int, default=15, help="letter size in pixels for .png (default 15)")
    p.add_argument("--version", action="version", version="CharCanvas " + __version__)
    return p


def options_from_args(a) -> Options:
    charset = "custom" if a.chars else a.charset
    return Options(style=a.style, width=a.width, charset=charset, custom_chars=a.chars or " .:-=+*#%@",
                   aspect=a.aspect, brightness=a.brightness, contrast=a.contrast, gamma=a.gamma,
                   sharpen=a.sharpen, auto_levels=not a.no_auto_levels, invert=a.invert,
                   dark_bg=not a.light_page, dither=a.dither, threshold=a.threshold,
                   edge_threshold=a.edge_threshold, edge_fill=not a.no_edge_fill, color=a.color).clean()


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    a = build_parser().parse_args(argv)
    opts = options_from_args(a)
    files = expand_inputs(a.inputs)
    if not files:
        print("No pictures found.", file=sys.stderr)
        return 2
    if a.output and len(files) > 1:
        print("Use --out-dir when converting more than one picture.", file=sys.stderr)
        return 2
    bg = blank_color(opts.dark_bg)
    failures = 0
    for f in files:
        try:
            art = convert(load_image(f, bg), opts)
            if a.output:
                fmt = save_art(art, a.output, None, a.font_size)
                print(f"{f.name} -> {a.output} ({art.cols}×{art.rows}, {fmt})", file=sys.stderr)
            elif a.out_dir:
                fmt = a.format or "txt"
                dest = Path(a.out_dir) / (f.stem + "." + fmt)
                save_art(art, dest, fmt, a.font_size)
                print(f"{f.name} -> {dest}", file=sys.stderr)
            else:
                sys.stdout.write(to_ansi(art) if opts.color else to_text(art))
        except Exception as e:
            failures += 1
            print(f"Could not convert {f}: {e}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
