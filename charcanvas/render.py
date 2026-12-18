"""Turn an Art into files: text, colour terminal text, HTML, Markdown, PNG."""
from __future__ import annotations

import html as _html
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .convert import Art, BRAILLE_BASE, _BRAILLE_BITS, _font

MAX_PNG_PIXELS = 60_000_000


# --------------------------------------------------------------------------
# plain text
# --------------------------------------------------------------------------
def to_text(art: Art, trim: bool = True) -> str:
    lines = [ln.rstrip(" ") for ln in art.chars] if trim else list(art.chars)
    return "\n".join(lines) + "\n"


def to_markdown(art: Art) -> str:
    return "```text\n" + to_text(art) + "```\n"


def _rgb(c) -> tuple:
    return int(c[0]), int(c[1]), int(c[2])


def to_ansi(art: Art) -> str:
    """Text with 24-bit colour codes; paste it into a modern terminal."""
    out = []
    for r, line in enumerate(art.chars):
        if art.fg is None and art.bg is None:
            out.append(line)
            continue
        parts, last = [], None
        for c, ch in enumerate(line):
            fg = _rgb(art.fg[r, c]) if art.fg is not None else None
            bg = _rgb(art.bg[r, c]) if art.bg is not None else None
            key = (fg, bg)
            if key != last:
                codes = []
                if fg is not None:
                    codes.append("38;2;%d;%d;%d" % fg)
                if bg is not None:
                    codes.append("48;2;%d;%d;%d" % bg)
                parts.append("\x1b[" + ";".join(codes) + "m")
                last = key
            parts.append(ch)
        parts.append("\x1b[0m")
        out.append("".join(parts))
    return "\n".join(out) + "\n"


def to_html(art: Art, title: str = "CharCanvas", font_px: int = 12) -> str:
    bg = "#%02x%02x%02x" % art.page_bg
    fg = "#%02x%02x%02x" % art.page_fg
    rows = []
    for r, line in enumerate(art.chars):
        if art.fg is None and art.bg is None:
            rows.append(_html.escape(line))
            continue
        parts, run, last = [], [], None

        def flush():
            if not run:
                return
            style = []
            if last[0] is not None:
                style.append("color:#%02x%02x%02x" % last[0])
            if last[1] is not None:
                style.append("background:#%02x%02x%02x" % last[1])
            parts.append('<span style="%s">%s</span>' % (";".join(style), _html.escape("".join(run))))
        for c, ch in enumerate(line):
            key = (_rgb(art.fg[r, c]) if art.fg is not None else None,
                   _rgb(art.bg[r, c]) if art.bg is not None else None)
            if key != last:
                flush()
                run, last = [], key
            run.append(ch)
        flush()
        rows.append("".join(parts))
    body = "\n".join(rows)
    return (
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>%s</title>\n"
        "<style>body{margin:0;background:%s}pre{margin:0;padding:16px;color:%s;"
        "font-family:'DejaVu Sans Mono',Consolas,'Cascadia Mono',monospace;"
        "font-size:%dpx;line-height:1.2;letter-spacing:0;white-space:pre}</style></head>\n"
        "<body><pre>%s</pre></body></html>\n" % (_html.escape(title), bg, fg, font_px, body)
    )


# --------------------------------------------------------------------------
# picture (PNG): every character becomes a small bitmap, then they are tiled
# --------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _metrics(px: int):
    f = _font(px)
    asc, desc = f.getmetrics()
    return max(1, round(f.getlength("M"))), asc + desc


def _special(c: str, cw: int, ch: int):
    """Characters drawn exactly by us (no font): braille dots and half/full blocks."""
    cp = ord(c)
    if BRAILLE_BASE <= cp <= BRAILLE_BASE + 255:
        bits = cp - BRAILLE_BASE
        s = 4
        im = Image.new("L", (cw * s, ch * s), 0)
        d = ImageDraw.Draw(im)
        px, py = cw * s / 2, ch * s / 4
        rad = min(px, py) * 0.40
        for (dx, dy), bit in _BRAILLE_BITS.items():
            if bits & bit:
                cx, cy = (dx + 0.5) * px, (dy + 0.5) * py
                d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=255)
        return np.asarray(im.resize((cw, ch), Image.BOX), dtype=np.float32) / 255.0
    a = np.zeros((ch, cw), dtype=np.float32)
    mid_y, mid_x = ch // 2, cw // 2
    if c == "█":
        a[:] = 1
    elif c == "▀":
        a[:mid_y] = 1
    elif c == "▄":
        a[mid_y:] = 1
    elif c == "▌":
        a[:, :mid_x] = 1
    elif c == "▐":
        a[:, mid_x:] = 1
    else:
        return None
    return a


@lru_cache(maxsize=16)
def atlas(chars: tuple, px: int):
    cw, ch = _metrics(px)
    f = _font(px)
    out = np.zeros((len(chars), ch, cw), dtype=np.float32)
    for i, c in enumerate(chars):
        sp = _special(c, cw, ch)
        if sp is not None:
            out[i] = sp
        elif c != " ":
            im = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(im).text((0, 0), c, font=f, fill=255)
            out[i] = np.asarray(im, dtype=np.float32) / 255.0
    return out, cw, ch


def to_array(art: Art, font_px: int = 15, mono_fg=None, mono_bg=None):
    """Draw the art. Returns (height×width×3 uint8 array, font size actually used)."""
    rows, cols = art.rows, art.cols
    if rows == 0 or cols == 0:
        return np.zeros((1, 1, 3), np.uint8), font_px
    px = max(4, int(font_px))
    while True:
        cw, ch = _metrics(px)
        if rows * ch * cols * cw <= MAX_PNG_PIXELS or px <= 4:
            break
        px -= 1
    chars = tuple(sorted({c for line in art.chars for c in line}))
    index = {c: i for i, c in enumerate(chars)}
    al, cw, ch = atlas(chars, px)
    idx = np.array([[index[c] for c in line] for line in art.chars], dtype=np.int32)

    page_bg = np.array(mono_bg or art.page_bg, dtype=np.float32)
    page_fg = np.array(mono_fg or art.page_fg, dtype=np.float32)
    out = np.empty((rows * ch, cols * cw, 3), dtype=np.uint8)
    step = max(1, int(4_000_000 // (cols * ch * cw)))  # rows per band, keeps memory small
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        a = al[idx[r0:r1]][..., None]                     # (r, c, ch, cw, 1)
        n = r1 - r0
        fg = (art.fg[r0:r1].astype(np.float32) if art.fg is not None
              else np.broadcast_to(page_fg, (n, cols, 3)))
        bg = (art.bg[r0:r1].astype(np.float32) if art.bg is not None
              else np.broadcast_to(page_bg, (n, cols, 3)))
        band = bg[:, :, None, None, :] * (1 - a) + fg[:, :, None, None, :] * a
        band = band.transpose(0, 2, 1, 3, 4).reshape(n * ch, cols * cw, 3)
        out[r0 * ch:r1 * ch] = np.clip(band + 0.5, 0, 255).astype(np.uint8)
    return out, px


def to_image(art: Art, font_px: int = 15, **kw) -> Image.Image:
    arr, _ = to_array(art, font_px, **kw)
    return Image.fromarray(arr)


# --------------------------------------------------------------------------
# saving
# --------------------------------------------------------------------------
FORMATS = {"txt": "Plain text (.txt)", "png": "Picture (.png)", "html": "Web page (.html)",
           "ansi": "Colour terminal text (.ansi)", "md": "Markdown (.md)"}
_SUFFIX_TO_FORMAT = {".txt": "txt", ".text": "txt", ".png": "png", ".html": "html", ".htm": "html",
                     ".ansi": "ansi", ".ans": "ansi", ".md": "md", ".markdown": "md"}


def format_for(path) -> str:
    from pathlib import Path
    return _SUFFIX_TO_FORMAT.get(Path(path).suffix.lower(), "txt")


def save_art(art: Art, path, fmt: str | None = None, font_px: int = 15) -> str:
    """Write the art to `path`. Returns the format used."""
    from pathlib import Path
    path = Path(path)
    fmt = fmt or format_for(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "png":
        to_image(art, font_px).save(path, format="PNG")
    elif fmt == "html":
        path.write_text(to_html(art, title=path.stem), encoding="utf-8")
    elif fmt == "ansi":
        path.write_text(to_ansi(art), encoding="utf-8", newline="\n")
    elif fmt == "md":
        path.write_text(to_markdown(art), encoding="utf-8")
    else:
        path.write_text(to_text(art), encoding="utf-8")
    return fmt
