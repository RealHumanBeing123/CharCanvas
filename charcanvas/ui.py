"""The CharCanvas window."""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QFont, QFontDatabase, QImage, QKeySequence, QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from . import __version__, paths, render, theme
from .cli import IMAGE_EXTS
from .convert import (CHARSET_LABELS, DITHERS, FONT_PATH, STYLES, Options, blank_color, convert,
                      flatten)

ORG = "CharCanvas"
PREVIEW_FONT_PX = 12
PREVIEW_MAX_SIDE = 2400   # pictures bigger than this are shrunk for the preview/conversion only


def qimage_from_array(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def pil_to_qimage(img: Image.Image) -> QImage:
    return qimage_from_array(np.asarray(img.convert("RGB")))


def shrink(img: Image.Image, side: int = PREVIEW_MAX_SIDE) -> Image.Image:
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if max(img.size) <= side:
        return img
    k = side / max(img.size)
    return img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)


# --------------------------------------------------------------------------
# small widgets
# --------------------------------------------------------------------------
class SliderSpin(QWidget):
    """A slider and a number box that stay in step."""
    valueChanged = Signal()

    def __init__(self, lo, hi, value, decimals=0, step=1, tip=""):
        super().__init__()
        self.scale = 10 ** decimals
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(round(lo * self.scale), round(hi * self.scale))
        self.spin = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            self.spin.setDecimals(decimals)
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setFixedWidth(72)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.setToolTip(tip)
        self.set(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _from_slider(self, v):
        self.spin.blockSignals(True)
        self.spin.setValue(v / self.scale)
        self.spin.blockSignals(False)
        self.valueChanged.emit()

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(round(v * self.scale))
        self.slider.blockSignals(False)
        self.valueChanged.emit()

    def set(self, v):
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setValue(round(v * self.scale))
        self.spin.setValue(v)
        for w in (self.slider, self.spin):
            w.blockSignals(False)

    def value(self):
        v = self.spin.value()
        return float(v) if self.scale > 1 else int(v)


class ImageView(QScrollArea):
    """Shows a picture, either shrunk to fit or at a chosen zoom."""

    def __init__(self, placeholder=""):
        super().__init__()
        self.label = QLabel(placeholder)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setWordWrap(True)
        self.setWidget(self.label)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 200)
        self.image: QImage | None = None
        self.zoom = None      # None = fit, else a factor
        self._placeholder = placeholder

    def set_image(self, img: QImage | None):
        self.image = img
        self._apply()

    def set_zoom(self, z):
        self.zoom = z
        self._apply()

    def _apply(self):
        if self.image is None:
            self.label.setPixmap(QPixmap())
            self.label.setText(self._placeholder)
            self.label.resize(max(self.viewport().width(), 10), max(self.viewport().height(), 10))
            return
        vw, vh = max(self.viewport().width() - 2, 10), max(self.viewport().height() - 2, 10)
        if self.zoom is None:
            k = min(vw / self.image.width(), vh / self.image.height())
        else:
            k = self.zoom
        w, h = max(1, round(self.image.width() * k)), max(1, round(self.image.height() * k))
        mode = Qt.SmoothTransformation if (k < 1 or self.zoom is None) else Qt.FastTransformation
        self.label.setPixmap(QPixmap.fromImage(self.image.scaled(w, h, Qt.IgnoreAspectRatio, mode)))
        self.label.resize(max(w, vw), max(h, vh))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.zoom is None:
            self._apply()


# --------------------------------------------------------------------------
# background work
# --------------------------------------------------------------------------
class ConvertThread(QThread):
    """Converts in the background. If you keep moving a slider only the newest request is done."""
    done = Signal(int, object, object, float)     # request number, Art, preview array, milliseconds
    failed = Signal(int, str)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._pending = None

    def request(self, number, img, opts):
        with self._lock:
            self._pending = (number, img, opts)
        if not self.isRunning():
            self.start()

    def run(self):
        while True:
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                return
            number, img, opts = job
            t = time.perf_counter()
            try:
                art = convert(img, opts)
                arr, _ = render.to_array(art, PREVIEW_FONT_PX)
                self.done.emit(number, art, arr, (time.perf_counter() - t) * 1000)
            except Exception as e:      # shown in the status bar instead of crashing
                traceback.print_exc()
                self.failed.emit(number, f"{type(e).__name__}: {e}")


class BatchThread(QThread):
    progress = Signal(int, int, str)
    finished_all = Signal(int, list)

    def __init__(self, files, out_dir, fmt, opts, font_px):
        super().__init__()
        self.files, self.out_dir, self.fmt, self.opts, self.font_px = files, out_dir, fmt, opts, font_px
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        from .convert import load_image
        ok, bad = 0, []
        bg = blank_color(self.opts.dark_bg)
        for i, f in enumerate(self.files):
            if self._stop:
                break
            self.progress.emit(i, len(self.files), f.name)
            try:
                art = convert(load_image(f, bg), self.opts)
                render.save_art(art, Path(self.out_dir) / (f.stem + "." + self.fmt), self.fmt, self.font_px)
                ok += 1
            except Exception as e:
                bad.append(f"{f.name}: {e}")
        self.finished_all.emit(ok, bad)


class BatchDialog(QDialog):
    def __init__(self, parent, opts: Options, font_px: int, folder: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Convert a whole folder")
        self.opts, self.font_px, self.runner = opts, font_px, None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Every picture in the folder is converted with the settings you have now."))
        form = QFormLayout()
        self.src = QLineEdit(folder)
        self.dst = QLineEdit()
        self.fmt = QComboBox()
        for k, v in render.FORMATS.items():
            self.fmt.addItem(v, k)
        for edit, label in ((self.src, "Pictures in:"), (self.dst, "Save results in:")):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            b = QPushButton("Browse…")
            b.clicked.connect(lambda _=False, e=edit: self.browse(e))
            row.addWidget(b)
            form.addRow(label, row)
        form.addRow("Save as:", self.fmt)
        lay.addLayout(form)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        lay.addWidget(self.bar)
        lay.addWidget(self.note)
        btns = QHBoxLayout()
        self.go = QPushButton("Start")
        self.go.clicked.connect(self.start)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(self.go)
        btns.addWidget(self.close_btn)
        lay.addLayout(btns)
        self.resize(560, 240)

    def browse(self, edit):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder", edit.text() or str(Path.home()))
        if d:
            edit.setText(d)
            if edit is self.src and not self.dst.text():
                self.dst.setText(str(Path(d) / "text art"))

    def start(self):
        src = Path(self.src.text().strip())
        if not src.is_dir():
            self.note.setText("Please choose the folder that holds your pictures.")
            return
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            self.note.setText("That folder has no pictures I can read.")
            return
        out = Path(self.dst.text().strip() or (src / "text art"))
        self.dst.setText(str(out))
        self.bar.setRange(0, len(files))
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.go.setEnabled(False)
        self.runner = BatchThread(files, out, self.fmt.currentData(), self.opts, self.font_px)
        self.runner.progress.connect(lambda i, n, name: (self.bar.setValue(i), self.note.setText(f"{i + 1} of {n}: {name}")))
        self.runner.finished_all.connect(self.on_finished)
        self.runner.start()

    def on_finished(self, ok, bad):
        self.bar.setValue(self.bar.maximum())
        self.go.setEnabled(True)
        text = f"Done: {ok} saved in {self.dst.text()}."
        if bad:
            text += f"\n{len(bad)} could not be converted:\n" + "\n".join(bad[:8])
        self.note.setText(text)

    def reject(self):
        if self.runner and self.runner.isRunning():
            self.runner.stop()
            self.runner.wait(30000)
        super().reject()


# --------------------------------------------------------------------------
# main window
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings(ORG, ORG)
        self.setWindowTitle("CharCanvas")
        self.resize(1360, 820)
        self.setAcceptDrops(True)
        QFontDatabase.addApplicationFont(str(FONT_PATH))
        self.source: Image.Image | None = None
        self.source_name = "picture"
        self.art = None
        self.request_no = 0
        self.shown_no = 0
        self.worker = ConvertThread()
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self.start_convert)

        self.build_ui()
        self.build_menu()
        self.restore_settings()
        self.update_enabled()
        self.status.showMessage("Open a picture, drop one here, or press Ctrl+V to paste one.")

    # ---- layout ------------------------------------------------------
    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        # controls (left)
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 6, 0)

        g = QGroupBox("Picture")
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        b_open = QPushButton("Open…")
        b_open.clicked.connect(self.open_dialog)
        b_paste = QPushButton("Paste")
        b_paste.setToolTip("Paste a picture you copied (Ctrl+V)")
        b_paste.clicked.connect(self.paste)
        row.addWidget(b_open)
        row.addWidget(b_paste)
        gl.addLayout(row)
        b_batch = QPushButton("Convert a whole folder…")
        b_batch.clicked.connect(self.batch)
        gl.addWidget(b_batch)
        pl.addWidget(g)

        g = QGroupBox("Style")
        f = QFormLayout(g)
        self.style = QComboBox()
        for k, v in STYLES.items():
            self.style.addItem(v, k)
        self.style.setToolTip("Braille dots give the most detail. Classic letters look the most 'ASCII'.")
        f.addRow(self.style)
        self.charset = QComboBox()
        for k, v in CHARSET_LABELS.items():
            self.charset.addItem(v, k)
        self.charset.setToolTip("Which characters may be used, from lightest to darkest.")
        f.addRow("Characters:", self.charset)
        self.custom = QLineEdit(" .:-=+*#%@")
        self.custom.setToolTip("Type the characters you want. They are sorted from light to dark for you.")
        f.addRow("My characters:", self.custom)
        self.dither = QComboBox()
        for k, v in DITHERS.items():
            self.dither.addItem(v, k)
        self.dither.setToolTip("Dithering mixes characters to imitate shades they do not have. Smooth looks best for photos.")
        f.addRow("Dithering:", self.dither)
        pl.addWidget(g)

        g = QGroupBox("Size")
        f = QFormLayout(g)
        self.width = SliderSpin(20, 400, 100, tip="How many characters wide the art is. More = more detail.")
        f.addRow("Width (characters):", self.width)
        self.aspect = SliderSpin(0.3, 1.0, 0.5, decimals=2, step=0.05,
                                 tip="Letters are taller than they are wide. 0.50 suits most fonts; raise it for squarer letters.")
        f.addRow("Letter shape:", self.aspect)
        pl.addWidget(g)

        g = QGroupBox("Look")
        f = QFormLayout(g)
        self.brightness = SliderSpin(-100, 100, 0)
        self.contrast = SliderSpin(-100, 100, 0)
        self.gamma = SliderSpin(0.3, 3.0, 1.0, decimals=2, step=0.05, tip="Above 1 lightens the middle tones.")
        self.sharpen = SliderSpin(0.0, 3.0, 0.0, decimals=1, step=0.1)
        self.threshold = SliderSpin(0, 100, 50, tip="Dots/blocks only: how bright a spot must be to count (when dithering is off).")
        self.edge_thr = SliderSpin(0, 100, 30, tip="Outline style: lower finds more edges.")
        for label, w in (("Brightness:", self.brightness), ("Contrast:", self.contrast), ("Gamma:", self.gamma),
                         ("Sharpen:", self.sharpen), ("Cut-off:", self.threshold), ("Edge finding:", self.edge_thr)):
            f.addRow(label, w)
        self.auto = QCheckBox("Stretch the shades automatically")
        self.auto.setChecked(True)
        self.edge_fill = QCheckBox("Outline style: also shade flat areas")
        self.edge_fill.setChecked(True)
        f.addRow(self.auto)
        f.addRow(self.edge_fill)
        pl.addWidget(g)

        g = QGroupBox("Page and colour")
        gl = QVBoxLayout(g)
        self.dark = QCheckBox("Light letters on a dark page")
        self.dark.setChecked(True)
        self.dark.setToolTip("Untick for dark letters on white paper (good for printing).")
        self.invert = QCheckBox("Swap light and dark")
        self.color = QCheckBox("Keep the picture's colours")
        for c in (self.dark, self.invert, self.color):
            gl.addWidget(c)
        b_reset = QPushButton("Reset all settings")
        b_reset.clicked.connect(self.reset)
        gl.addWidget(b_reset)
        pl.addWidget(g)
        pl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        scroll.setFrameShape(QScrollArea.NoFrame)
        root.addWidget(scroll)

        # views (right)
        right = QVBoxLayout()
        split = QSplitter(Qt.Horizontal)
        self.orig_view = ImageView("Drop a picture here")
        left_box = QWidget()
        lb = QVBoxLayout(left_box)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.addWidget(QLabel("Original"))
        lb.addWidget(self.orig_view, 1)
        split.addWidget(left_box)

        self.tabs = QTabWidget()
        self.art_view = ImageView("Your text art appears here")
        pic = QWidget()
        pv = QVBoxLayout(pic)
        pv.setContentsMargins(0, 0, 0, 0)
        zr = QHBoxLayout()
        for label, z in (("Fit", None), ("100%", 1.0), ("200%", 2.0)):
            b = QToolButton()
            b.setText(label)
            b.clicked.connect(lambda _=False, z=z: self.art_view.set_zoom(z))
            zr.addWidget(b)
        zr.addStretch(1)
        pv.addLayout(zr)
        pv.addWidget(self.art_view, 1)
        self.tabs.addTab(pic, "Picture")
        self.text_view = QPlainTextEdit()
        self.text_view.setReadOnly(True)      # you can still select and copy from here (Ctrl+C)
        self.text_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        mono = QFont("DejaVu Sans Mono")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(8)
        self.text_view.setFont(mono)
        self.tabs.addTab(self.text_view, "Text")
        split.addWidget(self.tabs)
        split.setSizes([380, 700])
        right.addWidget(split, 1)

        bar = QHBoxLayout()
        self.b_copy = QPushButton("Copy text")
        self.b_copy.clicked.connect(self.copy_text)
        self.b_copy.setToolTip("Copies the art as ordinary text. Paste it into a chat, email or document. "
                               "Use a fixed-width font (like Consolas) there so the lines stay lined up.")
        self.b_copy_rich = QPushButton("Copy with colours")
        self.b_copy_rich.setToolTip("Text that keeps the colours, for apps like Word or email. Apps that only take plain text get the plain version.")
        self.b_copy_rich.clicked.connect(self.copy_rich)
        self.b_copy_img = QPushButton("Copy picture")
        self.b_copy_img.clicked.connect(self.copy_picture)
        self.b_save = QPushButton("Save as…")
        self.b_save.clicked.connect(self.save_dialog)
        self.px = QSpinBox()
        self.px.setRange(8, 40)
        self.px.setValue(15)
        self.px.setSuffix(" px")
        self.px.setToolTip("Size of each letter in saved pictures (.png). Bigger = larger, sharper file.")
        bar.addWidget(self.b_copy)
        bar.addWidget(self.b_copy_rich)
        bar.addWidget(self.b_copy_img)
        bar.addStretch(1)
        bar.addWidget(QLabel("Saved picture letter size:"))
        bar.addWidget(self.px)
        bar.addWidget(self.b_save)
        right.addLayout(bar)
        root.addLayout(right, 1)

        self.status = self.statusBar()
        self.size_label = QLabel("")
        self.status.addPermanentWidget(self.size_label)

        # any change -> redo the conversion shortly
        for w in (self.width, self.aspect, self.brightness, self.contrast, self.gamma, self.sharpen,
                  self.threshold, self.edge_thr):
            w.valueChanged.connect(self.changed)
        for w in (self.style, self.charset, self.dither):
            w.currentIndexChanged.connect(self.changed)
        for w in (self.auto, self.edge_fill, self.dark, self.invert, self.color):
            w.toggled.connect(self.changed)
        self.custom.textChanged.connect(self.changed)
        self.px.valueChanged.connect(lambda *_: self.save_settings())
        self.controls = [self.style, self.charset, self.custom, self.dither, self.width, self.aspect, self.brightness,
                         self.contrast, self.gamma, self.sharpen, self.threshold, self.edge_thr, self.auto,
                         self.edge_fill, self.dark, self.invert, self.color]

    def build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("&Open…", QKeySequence.Open, self.open_dialog), ("&Paste picture", QKeySequence.Paste, self.paste),
                              ("Convert a whole &folder…", None, self.batch), ("&Save as…", QKeySequence.Save, self.save_dialog),
                              ("&Copy text", "Ctrl+Shift+C", self.copy_text), ("&Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(lambda _=False, fn=fn: fn())
            m.addAction(a)
        theme.add_menu(self, self.settings)
        h = self.menuBar().addMenu("&Help")
        a = QAction("&About CharCanvas", self)
        a.triggered.connect(self.about)
        h.addAction(a)

    def about(self):
        QMessageBox.about(self, "CharCanvas", f"<b>CharCanvas {__version__}</b><br>Turns pictures into text art, offline.<br><br>"
                          "Letters are drawn with DejaVu Sans Mono (free font, licence in the NOTICE file).")

    # ---- options -----------------------------------------------------
    def options(self) -> Options:
        return Options(style=self.style.currentData(), width=self.width.value(), charset=self.charset.currentData(),
                       custom_chars=self.custom.text(), aspect=self.aspect.value(), brightness=self.brightness.value(),
                       contrast=self.contrast.value(), gamma=self.gamma.value(), sharpen=self.sharpen.value(),
                       auto_levels=self.auto.isChecked(), invert=self.invert.isChecked(), dark_bg=self.dark.isChecked(),
                       dither=self.dither.currentData(), threshold=self.threshold.value(),
                       edge_threshold=self.edge_thr.value(), edge_fill=self.edge_fill.isChecked(),
                       color=self.color.isChecked()).clean()

    def apply_options(self, o: Options):
        for w in self.controls:
            w.blockSignals(True)
        self.style.setCurrentIndex(max(0, self.style.findData(o.style)))
        self.charset.setCurrentIndex(max(0, self.charset.findData(o.charset)))
        self.dither.setCurrentIndex(max(0, self.dither.findData(o.dither)))
        self.custom.setText(o.custom_chars)
        for w, v in ((self.width, o.width), (self.aspect, o.aspect), (self.brightness, o.brightness),
                     (self.contrast, o.contrast), (self.gamma, o.gamma), (self.sharpen, o.sharpen),
                     (self.threshold, o.threshold), (self.edge_thr, o.edge_threshold)):
            w.set(v)
        for w, v in ((self.auto, o.auto_levels), (self.edge_fill, o.edge_fill), (self.dark, o.dark_bg),
                     (self.invert, o.invert), (self.color, o.color)):
            w.setChecked(v)
        for w in self.controls:
            w.blockSignals(False)
        self.update_enabled()

    def reset(self):
        self.apply_options(Options())
        self.changed()

    def update_enabled(self):
        st = self.style.currentData()
        uses_chars = st in ("ramp", "edges", "shape")
        self.charset.setEnabled(uses_chars)
        self.custom.setEnabled(uses_chars and self.charset.currentData() == "custom")
        self.dither.setEnabled(st != "shape")
        self.threshold.setEnabled(st in ("braille", "halfblock") and self.dither.currentData() == "none")
        self.edge_thr.setEnabled(st == "edges")
        self.edge_fill.setEnabled(st == "edges")
        self.sharpen.setEnabled(True)

    def save_settings(self):
        self.settings.setValue("options", json.dumps(self.options().to_dict()))
        self.settings.setValue("px", self.px.value())
        self.settings.setValue("geometry", self.saveGeometry())

    def restore_settings(self):
        try:
            self.apply_options(Options.from_dict(json.loads(str(self.settings.value("options", "{}")))))
        except Exception:
            self.apply_options(Options())
        try:
            self.px.setValue(int(self.settings.value("px", 15)))
        except Exception:
            pass
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ---- loading -----------------------------------------------------
    def load_path(self, path):
        path = Path(path)
        try:
            from .convert import load_image
            img = load_image(path, None)
        except Exception as e:
            QMessageBox.warning(self, "Could not open", f"I could not open that picture.\n\n{e}")
            return
        self.set_source(img, path.stem)

    def set_source(self, img: Image.Image, name: str):
        self.source = shrink(img)
        self.source_name = name or "picture"
        self.orig_view.set_image(pil_to_qimage(flatten(self.source, (255, 255, 255))))
        self.setWindowTitle(f"CharCanvas - {self.source_name}")
        self.start_convert()

    def open_dialog(self):
        exts = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        start = str(self.settings.value("last_dir", str(Path.home())))
        f, _ = QFileDialog.getOpenFileName(self, "Open a picture", start, f"Pictures ({exts});;All files (*)")
        if f:
            self.settings.setValue("last_dir", str(Path(f).parent))
            self.load_path(f)

    def paste(self):
        md = QApplication.clipboard().mimeData()
        if md.hasImage():
            q = QImage(QApplication.clipboard().image()).convertToFormat(QImage.Format_RGBA8888)
            arr = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine() // 4, 4)[:, :q.width()]
            self.set_source(Image.fromarray(arr.copy(), "RGBA"), "pasted")
        elif md.hasUrls() and md.urls()[0].isLocalFile():
            self.load_path(md.urls()[0].toLocalFile())
        else:
            self.status.showMessage("There is no picture on the clipboard.", 4000)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasImage():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            p = Path(e.mimeData().urls()[0].toLocalFile())
            if p.is_dir():
                self.batch(str(p))
            elif p.exists():
                self.load_path(p)

    def batch(self, folder=""):
        self.save_settings()
        BatchDialog(self, self.options(), self.px.value(), folder if isinstance(folder, str) else "").exec()

    # ---- converting --------------------------------------------------
    def changed(self, *_):
        self.update_enabled()
        self.save_settings()
        if self.source is not None:
            self.timer.start()

    def start_convert(self):
        if self.source is None:
            return
        self.request_no += 1
        self.status.showMessage("Converting…")
        self.worker.request(self.request_no, self.source, self.options())

    def on_done(self, number, art, arr, ms):
        if number < self.shown_no:
            return
        self.shown_no = number
        self.art = art
        self.art_view.set_image(qimage_from_array(arr))
        self.text_view.setPlainText(render.to_text(art))
        self.size_label.setText(f"{art.cols} × {art.rows} characters ({art.cols * art.rows:,})")
        if number == self.request_no:
            self.status.showMessage(f"Converted in {ms:.0f} ms", 5000)

    def on_failed(self, number, message):
        self.status.showMessage("Could not convert: " + message)

    # ---- output ------------------------------------------------------
    def need_art(self) -> bool:
        if self.art is None:
            self.status.showMessage("Open a picture first.", 4000)
            return False
        return True

    def copy_text(self):
        if self.need_art():
            QApplication.clipboard().setText(render.to_text(self.art))
            self.status.showMessage("Text copied. Paste it with Ctrl+V.", 4000)

    def copy_rich(self):
        if self.need_art():
            from PySide6.QtCore import QMimeData
            md = QMimeData()
            md.setText(render.to_text(self.art))
            md.setHtml(render.to_html(self.art, font_px=12))
            QApplication.clipboard().setMimeData(md)
            note = "" if (self.art.fg is not None or self.art.bg is not None) else " (turn on 'Keep the picture's colours' to include colours)"
            self.status.showMessage("Copied. Paste it with Ctrl+V." + note, 6000)

    def copy_picture(self):
        if self.need_art():
            arr, _ = render.to_array(self.art, self.px.value())
            QApplication.clipboard().setImage(qimage_from_array(arr))
            self.status.showMessage("Picture copied.", 4000)

    def save_dialog(self):
        if not self.need_art():
            return
        filters = ";;".join(render.FORMATS.values())
        start = str(Path(str(self.settings.value("save_dir", str(Path.home())))) / self.source_name)
        path, chosen = QFileDialog.getSaveFileName(self, "Save text art", start, filters, render.FORMATS["txt"])
        if not path:
            return
        fmt = next((k for k, v in render.FORMATS.items() if v == chosen), "txt")
        if Path(path).suffix == "":
            path += "." + fmt
        else:
            fmt = render.format_for(path)
        try:
            render.save_art(self.art, path, fmt, self.px.value())
        except Exception as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return
        self.settings.setValue("save_dir", str(Path(path).parent))
        self.status.showMessage(f"Saved {path}", 6000)

    def closeEvent(self, e):
        self.save_settings()
        self.worker.wait(30000)
        super().closeEvent(e)


def install_crash_log():
    import faulthandler
    log = paths.app_home() / "crash.log"
    try:
        faulthandler.enable(open(log, "a", buffering=1))
    except Exception:
        pass

    def report(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except Exception:
            pass
        sys.stderr.write(text)
        try:
            if QApplication.instance() and threading.current_thread() is threading.main_thread():
                QMessageBox.critical(None, "CharCanvas hit a problem",
                                     f"Something went wrong, but CharCanvas is still running.\n\n{kind.__name__}: {value}\n\nDetails were saved in:\n{log}")
        except Exception:
            pass
    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    return log


def run():
    app = QApplication(sys.argv)
    install_crash_log()
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
