import cv2
import numpy as np
import pytest
from PIL import Image

from charcanvas import convert as C


def gradient(w=256, h=40, reverse=False):
    row = np.linspace(0, 255, w, dtype=np.uint8)
    if reverse:
        row = row[::-1]
    return Image.fromarray(np.tile(row, (h, 1))).convert("RGB")


def ink_index(line, ramp):
    return [ramp.index(c) for c in line]


# ---- tone -> characters ------------------------------------------------
def test_gradient_goes_from_empty_to_full():
    o = C.Options(width=16, auto_levels=False)
    line = C.convert(gradient(), o).chars[0]
    ramp = C.CHARSETS["simple"]
    idx = ink_index(line, ramp)
    assert idx == sorted(idx)                      # never gets lighter going right
    assert line[0] == " " and line[-1] == "@"
    assert len(set(line)) >= 8                     # uses most of the ramp


def test_light_page_and_invert_flip_the_gradient():
    ramp = C.CHARSETS["simple"]
    base = ink_index(C.convert(gradient(), C.Options(width=16, auto_levels=False)).chars[0], ramp)
    light = ink_index(C.convert(gradient(), C.Options(width=16, auto_levels=False, dark_bg=False)).chars[0], ramp)
    inv = ink_index(C.convert(gradient(), C.Options(width=16, auto_levels=False, invert=True)).chars[0], ramp)
    assert light == inv == base[::-1] or light == inv
    assert light[0] > light[-1]
    both = ink_index(C.convert(gradient(), C.Options(width=16, auto_levels=False, invert=True, dark_bg=False)).chars[0], ramp)
    assert both == base


def test_brightness_contrast_gamma_move_the_right_way():
    flat = Image.new("RGB", (60, 30), (128, 128, 128))
    def mean_ink(**kw):
        a = C.convert(flat, C.Options(width=10, auto_levels=False, charset="detailed", **kw))
        ramp = C.CHARSETS["detailed"]
        return np.mean([ramp.index(c) for line in a.chars for c in line])
    base = mean_ink()
    assert mean_ink(brightness=40) > base
    assert mean_ink(brightness=-40) < base
    assert mean_ink(gamma=2.0) > base
    assert mean_ink(gamma=0.5) < base
    bright = Image.new("RGB", (60, 30), (200, 200, 200))
    a = C.convert(bright, C.Options(width=10, auto_levels=False, charset="detailed", contrast=50))
    b = C.convert(bright, C.Options(width=10, auto_levels=False, charset="detailed"))
    ramp = C.CHARSETS["detailed"]
    assert ramp.index(a.chars[0][0]) > ramp.index(b.chars[0][0])


def test_auto_levels_stretches_a_dull_picture():
    dull = Image.fromarray(np.tile(np.linspace(100, 140, 100, dtype=np.uint8), (20, 1))).convert("RGB")
    on = C.convert(dull, C.Options(width=20, auto_levels=True)).chars[0]
    off = C.convert(dull, C.Options(width=20, auto_levels=False)).chars[0]
    assert len(set(on)) > len(set(off))


def test_custom_characters_are_sorted_by_ink_and_get_a_space():
    o = C.Options(charset="custom", custom_chars="@.")
    ramp = C.ramp_for(o)
    assert ramp[0] == " " and ramp.index(".") < ramp.index("@")
    o = C.Options(charset="custom", custom_chars="")
    assert C.ramp_for(o)                           # falls back to something usable


# ---- size ---------------------------------------------------------------
def test_rows_follow_picture_shape_and_letter_aspect():
    img = Image.new("RGB", (200, 100), (90, 90, 90))
    assert C.convert(img, C.Options(width=80, aspect=0.5)).rows == 20
    assert C.convert(img, C.Options(width=80, aspect=1.0)).rows == 40
    a = C.convert(img, C.Options(width=80))
    assert a.cols == 80 and all(len(r) == 80 for r in a.chars)


@pytest.mark.parametrize("size", [(1, 1), (1, 500), (500, 1), (3, 3)])
def test_extreme_picture_shapes_do_not_crash(size):
    img = Image.new("RGB", size, (200, 10, 10))
    for style in C.STYLES:
        a = C.convert(img, C.Options(style=style, width=30, color=True))
        assert a.rows >= 1 and a.cols >= 1


def test_width_limits_and_shape_cap():
    o = C.Options(width=10_000).clean()
    assert o.width == C.MAX_COLS
    assert C.Options(width=1).clean().width == 4
    assert C.Options(style="shape", width=900).clean().width == C.MAX_SHAPE_COLS
    assert C.Options(style="nope", dither="x", charset="x").clean().style == "ramp"
    assert C.Options.from_dict({"width": 55, "junk": 1}).width == 55


# ---- transparency and file loading -------------------------------------
def test_transparent_pixels_become_the_page():
    img = Image.new("RGBA", (40, 20), (255, 0, 0, 0))
    a = C.convert(img, C.Options(width=10))
    assert set("".join(a.chars)) == {" "}


def test_load_gif_first_frame_and_exif_free(tmp_path):
    frames = [Image.new("P", (20, 10), i) for i in (1, 2)]
    p = tmp_path / "a.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:])
    img = C.load_image(p)
    assert img.size == (20, 10) and img.mode == "RGB"


def test_huge_picture_is_refused_politely():
    with pytest.raises(ValueError):
        C.flatten(Image.new("L", (10000, 10000)))   # 100 megapixels


# ---- dithering ----------------------------------------------------------
@pytest.mark.parametrize("shape,n", [((13, 17), 5), ((40, 9), 2), ((3, 30), 3), ((1, 8), 4), ((8, 1), 4)])
def test_fast_floyd_steinberg_equals_the_textbook_one(shape, n):
    x = np.random.default_rng(3).random(shape)
    assert (C.floyd_steinberg(x, n) == C.floyd_steinberg_slow(x, n)).all()


def test_dithering_keeps_the_average_brightness():
    g = np.full((60, 60), 0.37)
    for mode in ("ordered", "fs"):
        q = C.quantize(g, 2, mode)
        assert abs(q.mean() - 0.37) < 0.03
    assert C.quantize(g, 2, "none").mean() == 0.0   # plain cut-off loses it


def test_dithered_gradient_has_more_variety_than_plain():
    img = gradient(128, 32)
    plain = C.convert(img, C.Options(style="braille", width=32, auto_levels=False)).chars[0]
    fs = C.convert(img, C.Options(style="braille", width=32, auto_levels=False, dither="fs")).chars[0]
    assert len(set(fs)) > len(set(plain))


# ---- outline style ------------------------------------------------------
def edges_only(img):
    return C.convert(img, C.Options(style="edges", width=40, auto_levels=False, edge_fill=False))


def test_outline_style_picks_the_right_stroke():
    n = 320
    vert = np.zeros((n, n), np.uint8); vert[:, n // 2:] = 255
    horiz = np.zeros((n, n), np.uint8); horiz[n // 2:, :] = 255
    slash = np.zeros((n, n), np.uint8); cv2.line(slash, (0, n), (n, 0), 255, 14)
    back = np.zeros((n, n), np.uint8); cv2.line(back, (0, 0), (n, n), 255, 14)

    def dominant(a):
        s = "".join(a.chars).replace(" ", "")
        assert s, "no edges found"
        return max(set(s), key=s.count), s

    for arr, want in ((vert, "|"), (horiz, "-"), (slash, "/"), (back, "\\")):
        ch, s = dominant(edges_only(Image.fromarray(arr).convert("RGB")))
        assert ch == want, (want, ch)
        assert s.count(ch) / len(s) > 0.8


def test_outline_leaves_flat_picture_empty_and_fill_shades_it():
    flat = Image.new("RGB", (100, 100), (200, 200, 200))
    assert set("".join(edges_only(flat).chars)) == {" "}
    filled = C.convert(flat, C.Options(style="edges", width=20, auto_levels=False))
    assert set("".join(filled.chars)) != {" "}


# ---- braille / blocks ---------------------------------------------------
def test_braille_white_and_black():
    w = C.convert(Image.new("RGB", (64, 64), (255, 255, 255)), C.Options(style="braille", width=8, auto_levels=False))
    b = C.convert(Image.new("RGB", (64, 64), (0, 0, 0)), C.Options(style="braille", width=8, auto_levels=False))
    assert set("".join(w.chars)) == {"\u28ff"}
    assert set("".join(b.chars)) == {"\u2800"}


@pytest.mark.parametrize("px,py,code", [(0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04), (1, 0, 0x08),
                                         (1, 1, 0x10), (1, 2, 0x20), (0, 3, 0x40), (1, 3, 0x80)])
def test_braille_dot_positions(px, py, code):
    # 8×16 picture, 4 characters wide -> exactly one picture pixel per braille dot
    a = np.zeros((16, 8), np.uint8)
    a[py, px] = 255
    art = C.convert(Image.fromarray(a).convert("RGB"), C.Options(style="braille", width=4, auto_levels=False))
    assert art.rows == 4 and art.cols == 4
    assert art.chars[0][0] == chr(0x2800 + code)
    assert set("".join(art.chars)) - {chr(0x2800 + code), "\u2800"} == set()
    assert "".join(art.chars).count(chr(0x2800 + code)) == 1


def test_half_blocks_mono_and_colour():
    a = np.zeros((8, 4), np.uint8)
    a[0, 0] = 255          # top of cell (0,0)
    a[3, 1] = 255          # bottom of cell (1,1)
    a[4, 2] = a[5, 2] = 255   # both halves of cell (2,2)
    art = C.convert(Image.fromarray(a).convert("RGB"), C.Options(style="halfblock", width=4, auto_levels=False))
    assert art.chars[0][0] == "▀" and art.chars[1][1] == "▄" and art.chars[2][2] == "█" and art.chars[3][3] == " "
    rgb = np.zeros((8, 4, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0); rgb[1, 0] = (0, 0, 255)
    col = C.convert(Image.fromarray(rgb), C.Options(style="halfblock", width=4, color=True))
    assert col.chars[0][0] == "▀"
    assert tuple(col.fg[0, 0]) == (255, 0, 0) and tuple(col.bg[0, 0]) == (0, 0, 255)


# ---- shape matching -----------------------------------------------------
def cell_pattern(kind):
    cw, ch = C.cell_size()
    a = np.zeros((ch, cw), np.float32)
    if kind == "|":
        a[:, cw // 2 - 1:cw // 2 + 2] = 1
    elif kind == "-":
        a[ch // 2 - 1:ch // 2 + 1, :] = 1
    return a


def test_shape_match_follows_strokes():
    cw, ch = C.cell_size()
    text = "|-|-- ||-"
    row = np.concatenate([cell_pattern(c) if c != " " else np.zeros((ch, cw), np.float32) for c in text], axis=1)
    img = Image.fromarray((row * 255).astype(np.uint8)).convert("RGB")
    o = C.Options(style="shape", width=len(text), aspect=cw / ch, auto_levels=False, charset="custom", custom_chars=" |-_")
    assert C.convert(img, o).chars[0] == text


def test_shape_match_covers_every_ascii_letter_without_crashing():
    a = C.convert(gradient(100, 50), C.Options(style="shape", width=30))
    assert set("".join(a.chars)) <= set(chr(c) for c in range(32, 127))
    s = C.convert(gradient(100, 50), C.Options(style="shape", width=30, charset="shades"))
    assert s.rows >= 1


# ---- colour -------------------------------------------------------------
def test_colour_follows_the_picture():
    img = Image.new("RGB", (40, 20), (200, 30, 90))
    for style in ("ramp", "edges", "shape", "braille"):
        a = C.convert(img, C.Options(style=style, width=10, color=True))
        assert a.fg is not None and a.fg.shape == (a.rows, a.cols, 3)
        assert tuple(a.fg[0, 0]) == (200, 30, 90)
    assert C.convert(img, C.Options(width=10)).fg is None


# ---- how faithful is each style? (measured, not assumed) ------------------
def test_fidelity_ordering_on_a_synthetic_picture():
    from charcanvas import render as R
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    base = 0.2 + 0.6 * xx / 200
    base += 0.3 * (((xx - 100) ** 2 + (yy - 90) ** 2) < 50 ** 2)
    base = np.clip(base, 0, 1)
    img = Image.fromarray((base * 255).astype(np.uint8)).convert("RGB")

    def psnr(**kw):
        o = C.Options(width=80, auto_levels=False, **kw)
        arr, px = R.to_array(C.convert(img, o), 15)
        g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        ref = cv2.resize(base, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        s = R._metrics(px)[0] * 1.35
        a, b = cv2.GaussianBlur(g, (0, 0), s), cv2.GaussianBlur(ref, (0, 0), s)
        norm = lambda x: np.clip((x - np.percentile(x, 1)) / (np.percentile(x, 99) - np.percentile(x, 1)), 0, 1)
        return 10 * np.log10(1 / max(((norm(a) - norm(b)) ** 2).mean(), 1e-9))

    simple = psnr(style="ramp")
    detailed = psnr(style="ramp", charset="detailed")
    shape = psnr(style="shape")
    braille = psnr(style="braille", dither="fs")
    halfblock = psnr(style="halfblock", dither="fs")
    print(f"PSNR simple {simple:.1f} detailed {detailed:.1f} shape {shape:.1f} braille+fs {braille:.1f} half+fs {halfblock:.1f}")
    assert detailed > simple
    assert shape > detailed
    assert braille > detailed + 8
    assert halfblock > detailed + 8
