"""Debug/test panels: camera feed, the algorithm's intermediate results, parameters, log.

These are dock widgets: hidden in the minimal run view, shown with View > Debug panels.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from me320_sensing import mat
from me320_sensing.config import AppSettings
from me320_sensing.detection import SpearAnalysis
from me320_sensing.mat_detection import MatAnalysis
from me320_sensing.ui_widgets import ImageView, SettingsForm


class CameraPanel(QWidget):
    connect_requested = Signal(int)
    disconnect_requested = Signal()
    snapshot_requested = Signal()
    load_image_requested = Signal()
    scene_changed = Signal(str)

    def __init__(self, demo_scenes: list[str] | None = None) -> None:
        super().__init__()
        self.view = ImageView("No camera connected")
        self.index = QSpinBox()
        self.index.setRange(0, 9)
        self.index.setPrefix("camera ")
        connect = QPushButton("Connect")
        connect.clicked.connect(lambda: self.connect_requested.emit(self.index.value()))
        disconnect = QPushButton("Disconnect")
        disconnect.clicked.connect(self.disconnect_requested)
        snapshot = QPushButton("Save snapshot")
        snapshot.clicked.connect(self.snapshot_requested)
        load = QPushButton("Load image…")
        load.setToolTip("Analyse a saved photo instead of the live camera")
        load.clicked.connect(self.load_image_requested)
        self.show_calibration = QCheckBox("Mat overlay")
        self.show_calibration.setChecked(True)
        self.show_detection = QCheckBox("Last detection overlay")
        self.info = QLabel("–")
        self.info.setWordWrap(True)

        row = QHBoxLayout()
        for w in (self.index, connect, disconnect, snapshot, load):
            row.addWidget(w)
        if demo_scenes:
            self.scene = QComboBox()
            self.scene.addItems(demo_scenes)
            self.scene.currentTextChanged.connect(self.scene_changed)
            row.addWidget(QLabel("SIMULATED scene:"))
            row.addWidget(self.scene)
        row.addStretch()
        toggles = QHBoxLayout()
        toggles.addWidget(self.show_calibration)
        toggles.addWidget(self.show_detection)
        toggles.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addLayout(toggles)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.info)


def _item(text: str) -> QTableWidgetItem:
    return QTableWidgetItem(text)


def _fmt(v: float | None, digits: int = 2) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


class AlgorithmPanel(QWidget):
    """What the algorithm saw and concluded for the last burst, measured on the mat."""

    COLUMNS = ["found", "x mm", "tip y mm", "width mm", "magnification", "L*", "C*"]

    def __init__(self) -> None:
        super().__init__()
        self.tabs = QTabWidget()
        self.overlay = ImageView("Run a detection")
        self.rectified = ImageView("Rectified spear zone of the mat")
        self.mask = ImageView("Spear-pixel mask")
        self.tabs.addTab(self.overlay, "Result")
        self.tabs.addTab(self.rectified, "Rectified view")
        self.tabs.addTab(self.mask, "Mask")

        self.frames = QTableWidget(0, len(self.COLUMNS))
        self.frames.setHorizontalHeaderLabels(self.COLUMNS)
        self.frames.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.frames.setMaximumHeight(170)
        mono = QFont("Menlo")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.summary = QPlainTextEdit("–")
        self.summary.setReadOnly(True)
        self.summary.setFont(mono)
        self.summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(QLabel("Per-frame measurements (burst), in mat mm:"))
        layout.addWidget(self.frames)
        layout.addWidget(self.summary, 1)

    def show_analysis(
        self, m: MatAnalysis, overlay: np.ndarray, spear_diameter_mm: float = 9.0
    ) -> None:
        """Show one burst. Works for every outcome: mat not found (no rectified view,
        no frames), no spear, or a full measurement."""
        a, fit = m.analysis, m.fit
        self.overlay.set_image(overlay)
        self.rectified.set_image(_annotated_rectified(a))
        self.mask.set_image(None if a.debug_mask is None else a.debug_mask * 255)
        self.frames.setRowCount(len(a.frames))
        for r, f in enumerate(a.frames):
            lightness = chroma = None
            if f.color_stats is not None:
                lightness, chroma = f.color_stats.lab_median[0], f.color_stats.chroma_median
            # What this frame alone says the mat's magnification is (width / real width).
            k = f.width_mm / spear_diameter_mm if f.found and spear_diameter_mm > 0 else None
            cells = [
                "yes" if f.found else f"no: {f.reason}",
                _fmt(f.x_mm, 1),
                _fmt(f.tip_y_mm),
                _fmt(f.width_mm),
                _fmt(k),
                _fmt(lightness, 1),
                _fmt(chroma, 1),
            ]
            for col, text in enumerate(cells):
                self.frames.setItem(r, col, _item(text))

        lines = [f"decision   {a.decision.decision}  conf {a.decision.confidence:.2f}"]
        lines += [f"  reason   {r}" for r in a.decision.reasons]
        if a.height:
            lines.append(
                f"height     {a.height.height_mm:.2f} ± {a.height.uncertainty_mm:.2f} mm  "
                f"(from: {a.base_source})"
            )
            lines += [f"  ± {k:<20} {v:5.2f} mm" for k, v in a.uncertainty_terms.items()]
            lines += [f"  warning  {w}" for w in a.height.warnings]
        name = f"  nearest box: {a.color.name}" if a.color.name else ""
        lines.append(f"colour     {a.color.color}  conf {a.color.confidence:.2f}{name}")
        lines += [f"  note     {w}" for w in a.color.warnings]
        if m.magnification is not None:
            width = _fmt(m.stem_width_mat_mm)
            lines.append(f"magnif.    {m.magnification:.3f}  (stem {width} mm wide on the mat)")
        if fit.valid:
            lines.append(
                f"mat        {len(fit.marker_corners_px)}/{len(mat.MARKERS_MM)} markers, "
                f"RMS {_fmt(fit.reprojection_rms_px)} px, {_fmt(fit.px_per_mat_mm)} px/mm"
            )
        else:
            lines.append("mat        NOT FOUND: " + "; ".join(fit.problems))
        lines += [f"  warning  {w}" for w in fit.warnings]
        roi = m.roi
        lines.append(
            "rectangle  whole picture"
            if roi is None
            else f"rectangle  x {roi[0]}-{roi[2]}, y {roi[1]}-{roi[3]}"
        )
        if m.references:
            lines.append(
                "boxes L*   "
                + ", ".join(f"{n} {s.lab_median[0]:.0f}" for n, s in m.references.items())
            )
        lines.append("timing     " + ", ".join(f"{k} {v:.0f} ms" for k, v in a.timings_ms.items()))
        lines += list(a.notes)
        self.summary.setPlainText("\n".join(lines))


def _annotated_rectified(a: SpearAnalysis) -> np.ndarray | None:
    """Rectified spear zone with the 80 mm line (blue) and the tip (magenta) drawn."""
    if a.debug_view is None or a.geometry is None:
        return None
    g = a.geometry
    img = a.debug_view.copy()
    w = img.shape[1]
    if a.base_y_mm is not None:
        y = int(round(g.row(a.base_y_mm)))
        cv2.line(img, (0, y), (w - 1, y), (255, 120, 0), 1)
    if a.x_mm is not None and a.tip_y_mm is not None:
        cx = int(round((a.x_mm - g.x0_mm) * g.px_per_mm))
        half = int(10 * g.px_per_mm)
        y = int(round(g.row(a.tip_y_mm)))
        cv2.line(img, (cx - half, y), (cx + half, y), (255, 0, 255), 2)
    return img


class ParametersPanel(QWidget):
    """Live-edit detection/colour/decision settings and re-run the last burst."""

    reanalyze_requested = Signal()
    save_requested = Signal()
    reset_requested = Signal()

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.forms = {
            "Detection (experimental)": SettingsForm(settings.detection),
            "Colour": SettingsForm(settings.color),
            "Decision": SettingsForm(settings.decision),
            "Harvest (arm)": SettingsForm(settings.harvest),
        }
        for form in self.forms.values():
            for name, editor in form._editors.items():
                # The firmware accepts angles 0-180 and speeds of 0-99 ms per degree.
                if name.endswith("_ms_per_deg"):
                    editor.setRange(0, 99)
                elif name.endswith("_deg"):
                    editor.setRange(0, 180)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        for title, form in self.forms.items():
            box = QGroupBox(title)
            QVBoxLayout(box).addWidget(form)
            inner_layout.addWidget(box)
        inner_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)

        reanalyze = QPushButton("Re-analyse last burst")
        reanalyze.setToolTip("Run the algorithm again on the same frames with these settings")
        reanalyze.clicked.connect(self.reanalyze_requested)
        save = QPushButton("Save settings")
        save.clicked.connect(self.save_requested)
        reset = QPushButton("Reset to defaults")
        reset.clicked.connect(self.reset_requested)
        buttons = QHBoxLayout()
        for b in (reanalyze, save, reset):
            buttons.addWidget(b)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addLayout(buttons)

    def reload(self, settings: AppSettings) -> None:
        """Point every form at `settings`: a form left on an old object would keep
        editing values nothing reads any more."""
        self.forms["Detection (experimental)"].reload(settings.detection)
        self.forms["Colour"].reload(settings.color)
        self.forms["Decision"].reload(settings.decision)
        self.forms["Harvest (arm)"].reload(settings.harvest)


class LogPanel(QPlainTextEdit):
    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)
        font = QFont("Menlo")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)

    def log(self, message: str, level: str = "INFO") -> None:
        self.appendPlainText(f"{time.strftime('%H:%M:%S')} {level:5} {message}")


class ArduinoPanel(QWidget):
    """Serial port, LCD preview, test commands and the (disabled) actuator test."""

    connect_requested = Signal(str)
    disconnect_requested = Signal()
    ping_requested = Signal()
    lcd_test_requested = Signal()
    status_requested = Signal(str)
    harvest_requested = Signal()

    def __init__(self) -> None:
        from me320_sensing.serial_link import StatusState

        super().__init__()
        self.port = QComboBox()
        self.port.setMinimumWidth(240)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_ports)
        connect = QPushButton("Connect")
        connect.clicked.connect(lambda: self.connect_requested.emit(self.port.currentData()))
        disconnect = QPushButton("Disconnect")
        disconnect.clicked.connect(self.disconnect_requested)
        ping = QPushButton("Ping")
        ping.clicked.connect(self.ping_requested)
        lcd_test = QPushButton("LCD test")
        lcd_test.clicked.connect(self.lcd_test_requested)
        self.status_state = QComboBox()
        self.status_state.addItems([s.value for s in StatusState])
        send_status = QPushButton("Send status")
        send_status.clicked.connect(
            lambda: self.status_requested.emit(self.status_state.currentText())
        )

        mono = QFont("Menlo")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(15)
        self.lcd = QLabel("                \n                ")
        self.lcd.setFont(mono)
        self.lcd.setStyleSheet(
            "background: #2b4a1e; color: #c8f7a0; padding: 8px; border: 3px solid #222;"
        )
        self.lcd_note = QLabel("LCD text as echoed by the firmware (serial-only mode shows it too)")
        self.lcd_note.setStyleSheet("color: #757575;")
        self.last_tx = QLabel("TX: –")
        self.last_rx = QLabel("RX: –")
        for lbl in (self.last_tx, self.last_rx):
            lbl.setFont(QFont("Menlo"))

        actuators = QGroupBox("Actuators (V1: no hardware configured)")
        self.actuators_enabled = QCheckBox("Enable actuator test commands")
        self.actuators_enabled.setChecked(False)  # never persisted: OFF at every start
        self.harvest = QPushButton("Send HARVEST test command")
        self.harvest.setEnabled(False)
        self.actuators_enabled.toggled.connect(self.harvest.setEnabled)
        self.harvest.clicked.connect(self.harvest_requested)
        note = QLabel(
            "Independent of detection results: ELIGIBLE never sends HARVEST. "
            "V1 firmware refuses HARVEST (ACTUATORS_DISABLED)."
        )
        note.setWordWrap(True)
        box = QVBoxLayout(actuators)
        for w in (self.actuators_enabled, self.harvest, note):
            box.addWidget(w)

        row1 = QHBoxLayout()
        for w in (self.port, refresh, connect, disconnect):
            row1.addWidget(w)
        row1.addStretch()
        row2 = QHBoxLayout()
        for w in (ping, lcd_test, self.status_state, send_status):
            row2.addWidget(w)
        row2.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(row1)
        layout.addLayout(row2)
        layout.addWidget(self.lcd)
        layout.addWidget(self.lcd_note)
        layout.addWidget(self.last_tx)
        layout.addWidget(self.last_rx)
        layout.addWidget(actuators)
        layout.addStretch()
        self.refresh_ports()

    def refresh_ports(self) -> None:
        from me320_sensing.serial_link import list_ports

        current = self.port.currentData()
        self.port.clear()
        for p in list_ports():
            label = f"{p.device} — {p.description}" + ("  (Arduino?)" if p.likely_arduino else "")
            self.port.addItem(label, p.device)
        if current:
            i = self.port.findData(current)
            if i >= 0:
                self.port.setCurrentIndex(i)

    def select_port(self, device: str) -> None:
        i = self.port.findData(device)
        if i >= 0:
            self.port.setCurrentIndex(i)

    def show_link(self, lcd: tuple[str, str] | None, tx: str, rx: str) -> None:
        if lcd is not None:
            self.lcd.setText(f"{lcd[0]:<16}\n{lcd[1]:<16}")
        self.last_tx.setText(f"TX: {tx or '–'}")
        self.last_rx.setText(f"RX: {rx or '–'}")
