import json
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from charcanvas import cli, render as R
from charcanvas import convert as C


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def photo(path, size=(120, 80)):
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    arr = np.stack([xx * 255 // size[0], yy * 255 // size[1], np.full_like(xx, 90)], -1).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


# ---- command line ----------------------------------------------------------
def test_cli_prints_text_to_the_screen(tmp_path, capsys):
    p = photo(tmp_path / "a.png")
    assert cli.main([str(p), "-w", "30"]) == 0
    out = capsys.readouterr().out
    lines = out.rstrip("\n").split("\n")
    assert len(lines) > 5 and max(len(l) for l in lines) <= 30


def test_cli_every_output_format(tmp_path):
    p = photo(tmp_path / "a.png")
    for ext in ("txt", "png", "html", "ansi", "md"):
        out = tmp_path / f"o.{ext}"
        assert cli.main([str(p), "-w", "30", "--style", "braille", "--color", "-o", str(out)]) == 0
        assert out.stat().st_size > 0
    assert (tmp_path / "o.md").read_text(encoding="utf-8").startswith("```text")


def test_cli_folder_to_folder(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    for n in "abc":
        photo(d / f"{n}.png")
    (d / "notes.txt").write_text("not a picture")
    out = tmp_path / "out"
    assert cli.main([str(d), "--out-dir", str(out), "--format", "html", "-w", "20"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a.html", "b.html", "c.html"]


def test_cli_errors_are_friendly(tmp_path, capsys):
    p = photo(tmp_path / "a.png")
    assert cli.main([str(p), str(p), "-o", str(tmp_path / "x.txt")]) == 2
    bad = tmp_path / "bad.png"; bad.write_bytes(b"not an image")
    assert cli.main([str(bad)]) == 1
    assert "Could not convert" in capsys.readouterr().err
    assert cli.main([str(tmp_path / "empty_folder_does_not_exist")]) == 1


def test_cli_options_reach_the_engine(tmp_path):
    p = photo(tmp_path / "a.png")
    a = cli.build_parser().parse_args([str(p), "--chars", "@. ", "--light-page", "--invert", "--dither", "fs", "-w", "40"])
    o = cli.options_from_args(a)
    assert o.charset == "custom" and o.dark_bg is False and o.invert and o.dither == "fs" and o.width == 40


# ---- window ----------------------------------------------------------------
def wait_for(app, cond, seconds=15):
    t = time.time()
    while time.time() - t < seconds:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from charcanvas import ui
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError(a))))
    st = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = ui.MainWindow(st)
    w.show()
    yield w, st, tmp_path
    w.close()


def test_window_converts_and_updates_live(app, window):
    w, st, tmp = window
    w.load_path(photo(tmp / "a.png"))
    assert wait_for(app, lambda: w.art is not None)
    assert w.art.cols == 100 and w.text_view.toPlainText().strip()
    first = w.text_view.toPlainText()
    w.width.set(40); w.changed()
    assert wait_for(app, lambda: w.art.cols == 40)
    w.style.setCurrentIndex(w.style.findData("braille"))
    assert wait_for(app, lambda: w.art.style == "braille")
    assert w.text_view.toPlainText() != first
    assert not w.charset.isEnabled() and w.threshold.isEnabled()
    w.dither.setCurrentIndex(w.dither.findData("fs"))
    assert wait_for(app, lambda: not w.threshold.isEnabled())
    assert w.art_view.image is not None and "40 ×" in w.size_label.text()


def test_latest_setting_wins_when_sliders_move_fast(app, window):
    w, st, tmp = window
    w.load_path(photo(tmp / "a.png"))
    for v in (30, 60, 90, 45):
        w.width.set(v)
        w.changed()
        w.start_convert()
    assert wait_for(app, lambda: w.art is not None and w.art.cols == 45 and w.shown_no == w.request_no)


def test_every_style_works_in_the_window(app, window):
    w, st, tmp = window
    w.load_path(photo(tmp / "a.png"))
    for style in C.STYLES:
        w.style.setCurrentIndex(w.style.findData(style))
        w.color.setChecked(True)
        assert wait_for(app, lambda: w.art is not None and w.art.style == style and w.shown_no == w.request_no), style
        assert w.art_view.image.width() > 10


def test_copy_text_is_plain_text_you_can_paste(app, window):
    w, st, tmp = window
    w.load_path(photo(tmp / "a.png"))
    assert wait_for(app, lambda: w.art is not None)
    w.copy_text()
    clip = QApplication.clipboard().text()
    assert clip == R.to_text(w.art) and "\n" in clip and "<" not in clip[:5]
    w.color.setChecked(True)
    assert wait_for(app, lambda: w.art.fg is not None and w.shown_no == w.request_no)
    w.copy_rich()
    md = QApplication.clipboard().mimeData()
    assert md.text() == R.to_text(w.art) and "<span" in md.html()
    w.copy_picture()
    assert not QApplication.clipboard().image().isNull()


def test_paste_a_picture_from_the_clipboard(app, window):
    w, st, tmp = window
    from PySide6.QtGui import QImage, QColor
    q = QImage(50, 30, QImage.Format_ARGB32); q.fill(QColor(10, 200, 30))
    QApplication.clipboard().setImage(q)
    w.paste()
    assert wait_for(app, lambda: w.art is not None)
    assert w.source.size == (50, 30)


def test_transparent_picture_follows_the_page_setting(app, window):
    w, st, tmp = window
    p = tmp / "t.png"
    Image.new("RGBA", (40, 40), (255, 255, 255, 0)).save(p)
    w.load_path(p)
    assert wait_for(app, lambda: w.art is not None and w.shown_no == w.request_no)
    assert set("".join(w.art.chars)) == {" "}
    w.dark.setChecked(False)
    assert wait_for(app, lambda: w.art.page_bg == (255, 255, 255) and w.shown_no == w.request_no)
    assert set("".join(w.art.chars)) == {" "}


def test_settings_are_remembered(app, window):
    w, st, tmp = window
    w.style.setCurrentIndex(w.style.findData("edges")); w.width.set(77); w.invert.setChecked(True); w.px.setValue(22)
    w.changed()
    w.close()
    from charcanvas import ui
    w2 = ui.MainWindow(st)
    try:
        o = w2.options()
        assert (o.style, o.width, o.invert, w2.px.value()) == ("edges", 77, True, 22)
        w2.reset()
        assert w2.options().width == 100 and w2.options().style == "ramp"
    finally:
        w2.close()


def test_save_from_the_window_and_drop_of_bad_file(app, window, monkeypatch):
    w, st, tmp = window
    from PySide6.QtWidgets import QFileDialog
    w.load_path(photo(tmp / "a.png"))
    assert wait_for(app, lambda: w.art is not None)
    target = tmp / "saved.html"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), R.FORMATS["html"])))
    w.save_dialog()
    assert target.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    bad = tmp / "bad.png"; bad.write_bytes(b"nope")
    with pytest.raises(AssertionError):          # the 'could not open' box is shown (test turns it into an error)
        w.load_path(bad)


def test_batch_dialog_converts_a_folder_and_reports_failures(app, window):
    w, st, tmp = window
    from charcanvas import ui
    d = tmp / "in"; d.mkdir()
    photo(d / "one.png"); photo(d / "two.png")
    (d / "broken.png").write_bytes(b"nope")
    dlg = ui.BatchDialog(w, C.Options(width=20), 12, str(d))
    dlg.dst.setText(str(tmp / "out"))
    dlg.start()
    assert wait_for(app, lambda: dlg.go.isEnabled() and "Done" in dlg.note.text())
    assert sorted(p.name for p in (tmp / "out").iterdir()) == ["one.txt", "two.txt"]
    assert "broken.png" in dlg.note.text() and "1 could not" in dlg.note.text()
    dlg.close()
