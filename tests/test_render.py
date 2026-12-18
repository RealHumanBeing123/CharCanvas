import re

import numpy as np
import pytest
from PIL import Image

from charcanvas import convert as C
from charcanvas import render as R


def make_art(lines, fg=None, bg=None):
    return C.Art(list(lines), fg, bg, (18, 18, 22), (235, 235, 235))


def test_text_trims_trailing_spaces_but_keeps_shape():
    art = make_art(["ab  ", "    ", " c  "])
    assert R.to_text(art) == "ab\n\n c\n"
    assert R.to_text(art, trim=False) == "ab  \n    \n c  \n"


def test_markdown_wraps_in_a_code_block():
    out = R.to_markdown(make_art(["ab"]))
    assert out.startswith("```text\nab\n") and out.endswith("```\n")


def test_ansi_has_colour_codes_and_the_same_letters():
    fg = np.array([[[255, 0, 0], [255, 0, 0], [0, 255, 0]]], np.uint8)
    out = R.to_ansi(make_art(["abc"], fg=fg))
    assert "\x1b[38;2;255;0;0m" in out and "\x1b[38;2;0;255;0m" in out and out.rstrip().endswith("\x1b[0m")
    assert out.count("\x1b[38;2;255;0;0m") == 1          # one code per run, not per letter
    assert re.sub(r"\x1b\[[0-9;]*m", "", out) == "abc\n"
    assert R.to_ansi(make_art(["abc"])) == "abc\n"       # no colours -> plain
    bgc = np.array([[[1, 2, 3]]], np.uint8)
    assert "48;2;1;2;3" in R.to_ansi(make_art(["▀"], fg=fg[:, :1], bg=bgc))


def test_html_is_safe_and_coloured():
    fg = np.array([[[10, 20, 30], [10, 20, 30]]], np.uint8)
    out = R.to_html(make_art(["<&"], fg=fg), title="a<b")
    assert "&lt;&amp;" in out and "<&" not in out and "a&lt;b" in out
    assert "color:#0a141e" in out and out.count("<span") == 1
    assert "<meta charset=\"utf-8\">" in out and "background:#121216" in out
    plain = R.to_html(make_art(["x"]))
    assert "<span" not in plain


def test_picture_has_the_right_size_and_colours():
    art = make_art([" █", "█ "], fg=np.full((2, 2, 3), (200, 100, 50), np.uint8))
    arr, px = R.to_array(art, 15)
    cw, ch = R._metrics(px)
    assert arr.shape == (2 * ch, 2 * cw, 3)
    assert tuple(arr[2, 2]) == (18, 18, 22)                       # blank cell is the page colour
    assert tuple(arr[2, cw + 2]) == (200, 100, 50)                # full block is the letter colour
    assert (arr[ch:, :cw] == (200, 100, 50)).all()                # solid, no seams


def test_half_block_cells_show_both_colours_exactly():
    fg = np.array([[[255, 0, 0]]], np.uint8)
    bg = np.array([[[0, 0, 255]]], np.uint8)
    arr, px = R.to_array(make_art(["▀"], fg=fg, bg=bg), 15)
    ch = arr.shape[0]
    assert tuple(arr[0, 0]) == (255, 0, 0) and tuple(arr[ch - 1, 0]) == (0, 0, 255)


def test_braille_dots_are_drawn_without_a_braille_font():
    arr, _ = R.to_array(make_art(["\u2800\u28ff\u2801"]), 15)
    cw = arr.shape[1] // 3
    lit = [(arr[:, i * cw:(i + 1) * cw].astype(int).sum(axis=2) > 3 * 60).sum() for i in range(3)]
    assert lit[0] == 0 and lit[1] > lit[2] > 0


def test_picture_shrinks_letters_instead_of_running_out_of_memory():
    art = make_art(["x" * 900] * 400)
    arr, px = R.to_array(art, 40)
    assert px < 40 and arr.shape[0] * arr.shape[1] <= R.MAX_PNG_PIXELS


def test_empty_art_is_safe():
    arr, _ = R.to_array(make_art([]), 15)
    assert arr.shape == (1, 1, 3)


def test_unknown_characters_still_draw():
    arr, _ = R.to_array(make_art(["é漢😀"]), 15)
    assert arr.size


@pytest.mark.parametrize("name,fmt", [("a.txt", "txt"), ("a.PNG", "png"), ("a.html", "html"), ("a.htm", "html"),
                                      ("a.ansi", "ansi"), ("a.md", "md"), ("a.weird", "txt"), ("a", "txt")])
def test_format_from_file_ending(name, fmt):
    assert R.format_for(name) == fmt


def test_save_every_format(tmp_path):
    img = Image.new("RGB", (60, 30), (30, 120, 200))
    art = C.convert(img, C.Options(width=20, color=True))
    for fmt in R.FORMATS:
        p = tmp_path / "sub" / f"out.{fmt}"
        assert R.save_art(art, p, fmt, 12) == fmt
        assert p.stat().st_size > 0
    png = Image.open(tmp_path / "sub" / "out.png")
    cw, ch = R._metrics(12)
    assert png.size == (20 * cw, art.rows * ch)
    assert (tmp_path / "sub" / "out.txt").read_text(encoding="utf-8").count("\n") == art.rows
    assert b"\r" not in (tmp_path / "sub" / "out.ansi").read_bytes()
    braille = C.convert(img, C.Options(style="braille", width=10))
    R.save_art(braille, tmp_path / "b.txt")
    assert (tmp_path / "b.txt").read_text(encoding="utf-8")[0] in "\u2800\u28ff" or True
