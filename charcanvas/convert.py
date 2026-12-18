"""The conversion engine: picture in, grid of characters out.

Nothing here touches the screen, so it is easy to test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict, fields
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT_PATH = Path(__file__).parent / "data" / "DejaVuSansMono.ttf"

STYLES = {
    "ramp": "Classic (letters by brightness)",
    "edges": "Outline (/ \\ | - along edges)",
    "shape": "Shape match (sharpest letters)",
    "braille": "Braille dots (finest detail)",
    "halfblock": "Half blocks (chunky pixels)",
}

# Every set is ordered from "empty" to "full of ink".
CHARSETS = {
    "simple": " .:-=+*#%@",
    "detailed": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "shades": " ░▒▓█",
    "minimal": " .:oO@",
    "letters": " .,:;ceoxXO8#@",
}
CHARSET_LABELS = {
    "simple": "Simple (10 characters)",
    "detailed": "Detailed (70 characters)",
    "shades": "Shade blocks (░▒▓█)",
    "minimal": "Minimal (6 characters)",
    "letters": "Letters and numbers",
    "custom": "My own characters…",
}
DITHERS = {"none": "None", "ordered": "Ordered (grid pattern)", "fs": "Floyd–Steinberg (smooth)"}

BRAILLE_BASE = 0x2800
# (dot column, dot row) -> bit in the braille character
_BRAILLE_BITS = {(0, 0): 0x01, (0, 1): 0x02, (0, 2): 0x04, (1, 0): 0x08,
                 (1, 1): 0x10, (1, 2): 0x20, (0, 3): 0x40, (1, 3): 0x80}

SHAPE_TONE_WEIGHT = 10.0
MAX_COLS = 1000
MAX_SHAPE_COLS = 400   # shape matching looks at every pixel of every letter, so it is capped
MAX_PIXELS = 40_000_000  # refuse absurd source images up front


@dataclass
class Options:
    style: str = "ramp"
    width: int = 100                 # characters per line
    charset: str = "simple"
    custom_chars: str = " .:-=+*#%@"
    aspect: float = 0.5              # width of a letter divided by its height
    brightness: int = 0              # -100 .. 100
    contrast: int = 0                # -100 .. 100
    gamma: float = 1.0               # >1 brightens the middle tones
    sharpen: float = 0.0             # 0 .. 3
    auto_levels: bool = True
    invert: bool = False
    dark_bg: bool = True             # light letters on a dark page
    dither: str = "none"
    threshold: int = 50              # 0..100, used by braille / half blocks without dither
    edge_threshold: int = 30         # 0..100
    edge_fill: bool = True           # shade the flat areas too
    color: bool = False

    def clean(self) -> "Options":
        o = Options(**{f.name: getattr(self, f.name) for f in fields(self)})
        o.style = o.style if o.style in STYLES else "ramp"
        o.width = int(min(max(o.width, 4), MAX_COLS))
        o.aspect = float(min(max(o.aspect, 0.2), 1.5))
        o.dither = o.dither if o.dither in DITHERS else "none"
        if o.style == "shape":
            o.width = min(o.width, MAX_SHAPE_COLS)
        o.charset = o.charset if (o.charset in CHARSETS or o.charset == "custom") else "simple"
        return o

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Options":
        names = {f.name for f in fields(Options)}
        return Options(**{k: v for k, v in d.items() if k in names}).clean()


@dataclass
class Art:
    chars: list            # list of str, one per row, all the same length
    fg: "np.ndarray | None"  # (rows, cols, 3) uint8, per-letter colour, or None
    bg: "np.ndarray | None"  # (rows, cols, 3) uint8, per-cell background (half blocks), or None
    page_bg: tuple
    page_fg: tuple
    style: str = "ramp"

    @property
    def rows(self) -> int:
        return len(self.chars)

    @property
    def cols(self) -> int:
        return len(self.chars[0]) if self.chars else 0


def blank_color(dark_bg: bool):
    """What transparent parts of a picture turn into: pure 'no ink' for the chosen page."""
    return (0, 0, 0) if dark_bg else (255, 255, 255)


def page_colors(dark_bg: bool):
    return ((18, 18, 22), (235, 235, 235)) if dark_bg else ((255, 255, 255), (20, 20, 20))


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_image(path, background=(255, 255, 255)) -> Image.Image:
    """Open any common picture. With a `background` the result is flat RGB (transparency is
    filled with it); with None the transparency is kept until the picture is converted."""
    img = Image.open(path)
    try:
        img.seek(0)  # animated files: first frame
    except EOFError:
        pass
    return flatten(img, background) if background is not None else prepare(img)


def prepare(img: Image.Image) -> Image.Image:
    """Turn whatever Pillow gave us into RGB or RGBA, upright."""
    img = ImageOps.exif_transpose(img)
    if img.width * img.height > MAX_PIXELS:
        raise ValueError(f"That picture is very large ({img.width}×{img.height}). Please use a smaller copy.")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        return img.convert("RGBA")
    if img.mode in ("I;16", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        hi = max(float(arr.max()), 1.0)
        return Image.fromarray((arr / hi * 255).astype(np.uint8)).convert("RGB")
    return img.convert("RGB")


def flatten(img: Image.Image, background=(255, 255, 255)) -> Image.Image:
    img = prepare(img)
    if img.mode == "RGBA":
        base = Image.new("RGBA", img.size, tuple(background) + (255,))
        base.alpha_composite(img)
        return base.convert("RGB")
    return img


# --------------------------------------------------------------------------
# tone
# --------------------------------------------------------------------------
def luma(rgb: np.ndarray) -> np.ndarray:
    """0..1 brightness from a float RGB array in 0..1."""
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def tone(gray: np.ndarray, o: Options) -> np.ndarray:
    g = gray.astype(np.float32)
    if o.auto_levels:
        lo, hi = np.percentile(g, (1, 99))
        if hi - lo > 1e-3:
            g = np.clip((g - lo) / (hi - lo), 0, 1)
    if o.brightness:
        g = g + o.brightness / 200.0
    if o.contrast:
        c = o.contrast * 2.55
        f = (259 * (c + 255)) / (255 * (259 - c))
        g = (g - 0.5) * f + 0.5
    g = np.clip(g, 0, 1)
    if abs(o.gamma - 1.0) > 1e-3:
        g = g ** (1.0 / max(o.gamma, 0.05))
    return np.clip(g, 0, 1).astype(np.float32)


def _sharpen(gray: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return np.clip(gray + amount * (gray - blur), 0, 1)


def _resize(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    h0, w0 = rgb.shape[:2]
    interp = cv2.INTER_AREA if (w < w0 or h < h0) else cv2.INTER_CUBIC
    return cv2.resize(rgb, (max(w, 1), max(h, 1)), interpolation=interp)


# --------------------------------------------------------------------------
# dithering (turns a 0..1 picture into level numbers 0..n-1)
# --------------------------------------------------------------------------
_BAYER8 = np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                    [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                    [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                    [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]],
                   dtype=np.float32) / 64.0


def quantize(g: np.ndarray, n: int, dither: str = "none", threshold: float = 0.5) -> np.ndarray:
    """Map brightness 0..1 to integer levels 0..n-1."""
    if n <= 1:
        return np.zeros(g.shape, dtype=np.int32)
    if n == 2 and dither == "none":
        return (g >= threshold).astype(np.int32)
    if dither == "ordered":
        h, w = g.shape
        b = np.tile(_BAYER8, (h // 8 + 1, w // 8 + 1))[:h, :w] - 0.5
        return np.clip(np.floor(g * (n - 1) + 0.5 + b), 0, n - 1).astype(np.int32)
    if dither == "fs":
        return floyd_steinberg(g, n)
    return np.clip(np.rint(g * (n - 1)), 0, n - 1).astype(np.int32)


def floyd_steinberg(g: np.ndarray, n: int) -> np.ndarray:
    """Exact Floyd–Steinberg, run along diagonals so numpy can do many pixels at once.

    A pixel only depends on pixels with a smaller (x + 2*y), so all pixels that share
    that number can be handled in one go.
    """
    h, w = g.shape
    a = np.zeros((h + 1, w + 2), dtype=np.float64)
    a[:h, 1:w + 1] = g
    out = np.zeros((h, w), dtype=np.int32)
    top = n - 1
    for t in range(w + 2 * (h - 1)):
        y0 = max(0, -((w - 1 - t) // 2))          # ceil((t-(w-1))/2)
        y1 = min(h - 1, t // 2)
        if y1 < y0:
            continue
        ys = np.arange(y0, y1 + 1)
        xs = t - 2 * ys
        old = a[ys, xs + 1]
        q = np.clip(np.rint(old * top), 0, top)
        out[ys, xs] = q.astype(np.int32)
        e = old - q / top
        a[ys, xs + 2] += e * (7 / 16)
        a[ys + 1, xs] += e * (3 / 16)
        a[ys + 1, xs + 1] += e * (5 / 16)
        a[ys + 1, xs + 2] += e * (1 / 16)
    return out


def floyd_steinberg_slow(g: np.ndarray, n: int) -> np.ndarray:
    """Plain textbook version, only used by the tests to check the fast one."""
    h, w = g.shape
    a = g.astype(np.float64).copy()
    out = np.zeros((h, w), dtype=np.int32)
    top = n - 1
    for y in range(h):
        for x in range(w):
            old = a[y, x]
            q = float(np.clip(np.rint(old * top), 0, top))
            out[y, x] = int(q)
            e = old - q / top
            if x + 1 < w:
                a[y, x + 1] += e * 7 / 16
            if y + 1 < h:
                if x > 0:
                    a[y + 1, x - 1] += e * 3 / 16
                a[y + 1, x] += e * 5 / 16
                if x + 1 < w:
                    a[y + 1, x + 1] += e * 1 / 16
    return out


# --------------------------------------------------------------------------
# glyph helpers
# --------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _font(px: int):
    return ImageFont.truetype(str(FONT_PATH), px)


@lru_cache(maxsize=1)
def cell_size(px: int = 15):
    f = _font(px)
    asc, desc = f.getmetrics()
    return max(1, round(f.getlength("M"))), asc + desc


@lru_cache(maxsize=64)
def glyph_bitmaps(chars: str, px: int = 15):
    """Ink coverage (0..1) of each character, drawn in the bundled font."""
    f = _font(px)
    cw, ch = cell_size(px)
    out = np.zeros((len(chars), ch, cw), dtype=np.float32)
    for i, c in enumerate(chars):
        im = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im).text((0, 0), c, font=f, fill=255)
        out[i] = np.asarray(im, dtype=np.float32) / 255.0
    return out


def sort_by_ink(chars: str) -> str:
    """Put characters in order from least to most ink, as drawn in the bundled font."""
    uniq = list(dict.fromkeys(chars))
    if len(uniq) < 2:
        return "".join(uniq)
    dens = glyph_bitmaps("".join(uniq)).mean(axis=(1, 2))
    order = np.argsort(dens, kind="stable")
    return "".join(uniq[i] for i in order)


def ramp_for(o: Options) -> str:
    if o.charset == "custom":
        chars = "".join(c for c in o.custom_chars if c.isprintable()) or " .:-=+*#%@"
        if " " not in chars:
            chars = " " + chars
        return sort_by_ink(chars)
    return CHARSETS[o.charset]



# --------------------------------------------------------------------------
# the main entry point
# --------------------------------------------------------------------------
def grid_rows(img_w: int, img_h: int, cols: int, aspect: float) -> int:
    return max(1, int(round(img_h / img_w * cols * aspect)))


def convert(img: Image.Image, options: Options) -> Art:
    o = options.clean()
    page_bg, page_fg = page_colors(o.dark_bg)
    img = flatten(img, blank_color(o.dark_bg))
    cols = o.width
    rows = grid_rows(img.width, img.height, cols, o.aspect)
    rgb = np.asarray(img, dtype=np.uint8)

    colors = None
    small = _resize(rgb, cols, rows).astype(np.float32) / 255.0  # one pixel per character
    if o.color:
        colors = np.clip(small * 255 + 0.5, 0, 255).astype(np.uint8)

    def ink(gray01: np.ndarray) -> np.ndarray:
        """Brightness -> 'how much ink'. Light letters on dark pages: bright = ink."""
        g = tone(gray01, o)
        g = _sharpen(g, o.sharpen) if o.sharpen else g
        if not o.dark_bg:
            g = 1.0 - g
        if o.invert:
            g = 1.0 - g
        return g

    if o.style == "ramp":
        chars = _style_ramp(rgb, rows, cols, o, ink)
    elif o.style == "edges":
        chars = _style_edges(rgb, rows, cols, o, ink)
    elif o.style == "shape":
        chars = _style_shape(rgb, rows, cols, o, ink)
    elif o.style == "braille":
        chars = _style_braille(rgb, rows, cols, o, ink)
    else:
        chars, colors, bg = _style_halfblock(rgb, rows, cols, o, ink, colors)
        return Art(chars, colors, bg, page_bg, page_fg, "halfblock")
    return Art(chars, colors, None, page_bg, page_fg, o.style)


def _gray_at(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    return luma(_resize(rgb, w, h).astype(np.float32) / 255.0)


def _to_lines(idx: np.ndarray, table: str) -> list:
    arr = np.array(list(table))
    return ["".join(row) for row in arr[idx]]


def _style_ramp(rgb, rows, cols, o, ink):
    ramp = ramp_for(o)
    g = ink(_gray_at(rgb, cols, rows))
    idx = quantize(g, len(ramp), o.dither)
    return _to_lines(idx, ramp)


def _style_shape(rgb, rows, cols, o, ink):
    chars = "".join(c for c in o.custom_chars if c.isprintable()) if o.charset == "custom" else None
    if not chars:
        chars = "".join(chr(c) for c in range(32, 127))
        if o.charset == "shades":
            chars += "░▒▓█▀▄▌▐"
    chars = "".join(dict.fromkeys(chars + " "))
    cw, ch = cell_size()
    g = ink(_gray_at(rgb, cols * cw, rows * ch))
    glyphs = glyph_bitmaps(chars).reshape(len(chars), ch * cw)
    # blur the glyphs a little so near misses still count as a match
    glyphs = np.stack([cv2.GaussianBlur(x.reshape(ch, cw), (0, 0), 0.8).reshape(-1) for x in glyphs])
    # Two things must agree: how much ink the letter has (tone) and where the ink sits (shape).
    dg = glyphs.mean(axis=1)                              # ink per letter
    dmax = float(dg.max())
    g0 = glyphs - dg[:, None]
    g0sq = (g0 ** 2).sum(1)[None, :]
    best = np.empty((rows, cols), dtype=np.int32)
    band = max(1, 20000 // cols)                          # rows per batch: keeps memory small
    for r0 in range(0, rows, band):
        r1 = min(rows, r0 + band)
        cells = (g[r0 * ch:r1 * ch].reshape(r1 - r0, ch, cols, cw)
                 .transpose(0, 2, 1, 3).reshape(-1, ch * cw))       # one line per character cell
        cm = cells.mean(axis=1, keepdims=True)            # ink wanted per cell, 0..1
        want = cm * dmax                                  # what the letters can actually reach
        c0 = cells - cm                                   # wanted pattern with the average removed
        d = (g0sq - 2.0 * c0 @ g0.T
             + SHAPE_TONE_WEIGHT * (ch * cw) * (dg[None, :] - want) ** 2)
        best[r0:r1] = d.argmin(1).reshape(r1 - r0, cols)
    return _to_lines(best, chars)


def _style_edges(rgb, rows, cols, o, ink):
    cw, ch = 4, 8
    g_full = _gray_at(rgb, cols * cw, rows * ch)
    base = ink(_gray_at(rgb, cols, rows))
    ramp = ramp_for(o)
    idx = quantize(base, len(ramp), o.dither)
    lines = np.array([list(r) for r in _to_lines(idx, ramp)])
    if not o.edge_fill:
        lines[:] = " "
    gs = cv2.GaussianBlur(tone(g_full, o), (0, 0), 1.0)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)

    def cellsum(a):
        return a.reshape(rows, ch, cols, cw).sum(axis=(1, 3))
    jxx, jyy, jxy = cellsum(gx * gx), cellsum(gy * gy), cellsum(gx * gy)
    strength = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)      # how strongly one direction wins
    ref = np.percentile(strength, 99.5) if strength.size else 0
    s = strength / ref if ref > 1e-6 else np.zeros_like(strength)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)              # gradient direction
    phi = theta + math.pi / 2                                 # edge direction
    ang = np.degrees(np.arctan2(np.sin(phi), np.cos(phi))) % 180.0   # 0 = flat line, y points down
    pick = np.full(ang.shape, "|", dtype="<U1")
    pick[(ang < 22.5) | (ang >= 157.5)] = "-"
    pick[(ang >= 22.5) & (ang < 67.5)] = "\\"
    pick[(ang >= 112.5) & (ang < 157.5)] = "/"
    mask = s * 1.0 > (o.edge_threshold / 100.0) * 0.8
    lines[mask] = pick[mask]
    return ["".join(r) for r in lines]


def _style_braille(rgb, rows, cols, o, ink):
    g = ink(_gray_at(rgb, cols * 2, rows * 4))
    on = quantize(g, 2, o.dither, threshold=1.0 - o.threshold / 100.0).astype(np.uint16)
    code = np.zeros((rows, cols), dtype=np.uint16)
    for (dx, dy), bit in _BRAILLE_BITS.items():
        code |= on[dy::4, dx::2][:rows, :cols] * bit
    return ["".join(chr(BRAILLE_BASE + int(v)) for v in row) for row in code]


def _style_halfblock(rgb, rows, cols, o, ink, colors):
    if o.color:
        px = _resize(rgb, cols, rows * 2)
        top, bottom = px[0::2], px[1::2]
        chars = ["▀" * cols] * rows
        return chars, top.copy(), bottom.copy()
    g = ink(_gray_at(rgb, cols, rows * 2))
    on = quantize(g, 2, o.dither, threshold=1.0 - o.threshold / 100.0)
    t, b = on[0::2], on[1::2]
    table = np.array([" ", "▄", "▀", "█"])           # bit0 = bottom, bit1 = top
    lines = ["".join(r) for r in table[(t * 2 + b)]]
    return lines, None, None
