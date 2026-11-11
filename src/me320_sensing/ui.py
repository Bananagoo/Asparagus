"""ME-320 Sensing Lab main window.

Layout: a minimal *run view* (what an operator needs on test day) plus dockable
*debug panels* (View > Debug panels, Ctrl+D) showing the live feed and every
intermediate result of the algorithm. Camera reading runs on the FrameGrabber
thread; calibration/detection work runs on a QThreadPool so the UI never blocks.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from me320_sensing import calibration as calib
from me320_sensing import demo
from me320_sensing.camera import (
    CameraError,
    FrameGrabber,
    GeneratedSource,
    OpenCVCamera,
    image_source,
    load_image,
)
from me320_sensing.config import (
    BOARD_CALIBRATION_PATH,
    CAPTURE_DIR,
    LOG_DIR,
    SETTINGS_PATH,
    AppSettings,
)
from me320_sensing.detection import (
    SpearAnalysis,
    analyze_burst,
    capture_backdrop_reference,
    draw_detection_overlay,
)
from me320_sensing.models import Decision
from me320_sensing.serial_link import (
    SIMULATED_PORT,
    ArduinoLink,
    Reply,
    ReplyKind,
    StatusState,
    list_ports,
)
from me320_sensing.storage import (
    StorageError,
    append_csv,
    load_json,
    save_json,
    settings_from_dict,
    settings_to_dict,
)
from me320_sensing.ui_debug import (
    AlgorithmPanel,
    ArduinoPanel,
    CameraPanel,
    LogPanel,
    ParametersPanel,
)
from me320_sensing.ui_widgets import SwatchDialog

DECISION_COLORS = {
    Decision.ELIGIBLE: "#2e7d32",
    Decision.REJECT: "#c62828",
    Decision.UNKNOWN: "#ef8f00",
}
PILL = "padding: 4px 10px; border-radius: 10px; color: white; background: {};"
GREEN, RED, AMBER, GREY, BLUE = "#2e7d32", "#c62828", "#ef8f00", "#757575", "#1565c0"


# ------------------------------------------------------------ background work


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _LogBridge(QObject):
    """Lets worker threads log safely: the signal is delivered on the GUI thread."""

    message = Signal(str, str)


class _Task(QRunnable):
    def __init__(self, fn: Callable[[], object]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = _Signals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # reported in the UI, never swallowed
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.done.emit(result)


# ------------------------------------------------------------ main window


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings, demo_mode: bool = False) -> None:
        super().__init__()
        self.settings = settings
        self.demo_mode = demo_mode
        self.grabber: FrameGrabber | None = None
        self.camera_index: int | None = None
        self.cal: calib.BoardCalibration | None = None
        self.cal_image: np.ndarray | None = None
        self.last_frames: list[np.ndarray] = []
        self.last_analysis: SpearAnalysis | None = None
        self.busy = False
        self._reported_error: str | None = None
        self._tasks: set[_Task] = set()
        self.pool = QThreadPool.globalInstance()
        self._log_bridge = _LogBridge()
        self._log_bridge.message.connect(self.log)
        self.link = ArduinoLink(
            settings.serial, log=lambda m: self._log_bridge.message.emit(m, "INFO")
        )
        self._heartbeat_inflight = False

        self.setWindowTitle("ME-320 Sensing Lab" + (" — SIMULATED DEMO" if demo_mode else ""))
        self.resize(1280, 820)
        self._build_run_view()
        self._build_debug_docks()
        self._build_menus()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.heartbeat = QTimer(self)  # lets both sides notice a dead link
        self.heartbeat.timeout.connect(self._heartbeat)
        self.heartbeat.start(5000)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.detect)

        if not demo_mode and BOARD_CALIBRATION_PATH.exists():
            self.load_calibration(BOARD_CALIBRATION_PATH, quiet=True)
        self.log("Demo mode: all frames are SIMULATED." if demo_mode else "Real camera mode.")
        self._update_status()

    # ---------------------------------------------------------------- layout
    def _build_run_view(self) -> None:
        self.camera_pill, self.cal_pill, self.arduino_pill = QLabel(), QLabel(), QLabel()
        pills = QHBoxLayout()
        for p in (self.camera_pill, self.cal_pill, self.arduino_pill):
            pills.addWidget(p)
        pills.addStretch()
        debug_btn = QPushButton("Debug panels (Ctrl+D)")
        debug_btn.clicked.connect(lambda: self.toggle_debug(not self._debug_visible()))
        pills.addWidget(debug_btn)

        setup = QGroupBox("Setup (once per run)")
        grid = QGridLayout(setup)
        self.step_buttons = {
            "board": QPushButton("1. Calibrate board"),
            "swatch": QPushButton("2. Select black PLA swatch"),
            "backdrop": QPushButton("3. Remove board, capture backdrop"),
        }
        self.step_buttons["board"].clicked.connect(self.calibrate)
        self.step_buttons["swatch"].clicked.connect(self.select_swatch)
        self.step_buttons["backdrop"].clicked.connect(self.capture_backdrop)
        self.step_labels = {k: QLabel("–") for k in self.step_buttons}
        for row, key in enumerate(self.step_buttons):
            grid.addWidget(self.step_buttons[key], row, 0)
            grid.addWidget(self.step_labels[key], row, 1)
        grid.setColumnStretch(1, 1)
        save = QPushButton("Save calibration")
        save.clicked.connect(lambda: self.save_calibration(BOARD_CALIBRATION_PATH))
        load = QPushButton("Load calibration")
        load.clicked.connect(lambda: self.load_calibration(BOARD_CALIBRATION_PATH))
        self.ack_button = QPushButton("Acknowledge: same camera, new index")
        self.ack_button.clicked.connect(self.acknowledge_camera_index)
        self.ack_button.hide()
        cal_row = QHBoxLayout()
        for w in (save, load, self.ack_button):
            cal_row.addWidget(w)
        if self.demo_mode:
            quick = QPushButton("Use demo calibration")
            quick.setToolTip("Runs all three steps on SIMULATED frames")
            quick.clicked.connect(self.use_demo_calibration)
            cal_row.addWidget(quick)
        cal_row.addStretch()
        grid.addLayout(cal_row, 3, 0, 1, 2)

        self.detect_button = QPushButton("DETECT  (Space)")
        self.detect_button.setMinimumHeight(64)
        self.detect_button.setStyleSheet("font-size: 22px; font-weight: 600;")
        self.detect_button.clicked.connect(self.detect)
        self.wait_still = QCheckBox("Wait until the image is still before capturing")
        self.wait_still.setChecked(True)

        self.decision_label = QLabel("–")
        self.decision_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.decision_label.setStyleSheet("font-size: 54px; font-weight: 700; color: #757575;")
        self.height_label = QLabel("Height: –")
        self.color_label = QLabel("Colour: –")
        for lbl in (self.height_label, self.color_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-size: 24px;")
        self.reason_label = QLabel("")
        self.reason_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reason_label.setWordWrap(True)
        self.reason_label.setStyleSheet("font-size: 15px;")
        self.warning_label = QLabel("")
        self.warning_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(f"color: {AMBER};")
        experimental = QLabel(
            "EXPERIMENTAL: measurements are not yet validated on real spears. "
            "A result is never a harvest command."
        )
        experimental.setAlignment(Qt.AlignmentFlag.AlignCenter)
        experimental.setStyleSheet("color: #757575; font-size: 11px;")

        layout = QVBoxLayout()
        layout.addLayout(pills)
        if self.demo_mode:
            banner = QLabel("SIMULATED DEMO — synthetic frames, not a real camera")
            banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
            banner.setStyleSheet(f"background: {BLUE}; color: white; padding: 6px;")
            layout.addWidget(banner)
        layout.addWidget(setup)
        layout.addWidget(self.detect_button)
        layout.addWidget(self.wait_still)
        layout.addSpacing(12)
        for w in (self.decision_label, self.height_label, self.color_label, self.reason_label):
            layout.addWidget(w)
        layout.addWidget(self.warning_label)
        self.lcd_label = QLabel("")
        self.lcd_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lcd_label.setStyleSheet("font-family: Menlo; color: #555;")
        layout.addWidget(self.lcd_label)
        layout.addStretch()
        layout.addWidget(experimental)
        central = QWidget()
        central.setLayout(layout)
        central.setMaximumWidth(760)
        wrapper = QWidget()
        outer = QHBoxLayout(wrapper)
        outer.addStretch()
        outer.addWidget(central, 1)
        outer.addStretch()
        self.setCentralWidget(wrapper)

    def _build_debug_docks(self) -> None:
        scenes = list(demo.DEMO_SCENES) if self.demo_mode else None
        self.camera_panel = CameraPanel(scenes)
        self.camera_panel.index.setValue(self.settings.camera.index)
        self.camera_panel.connect_requested.connect(self.connect_camera)
        self.camera_panel.disconnect_requested.connect(self.disconnect_camera)
        self.camera_panel.snapshot_requested.connect(self.save_snapshot)
        self.camera_panel.load_image_requested.connect(self.load_image_dialog)
        self.camera_panel.scene_changed.connect(self._set_demo_scene)
        self.algorithm_panel = AlgorithmPanel()
        self.params_panel = ParametersPanel(self.settings)
        self.params_panel.reanalyze_requested.connect(self.reanalyze)
        self.params_panel.save_requested.connect(self.save_settings)
        self.params_panel.reset_requested.connect(self.reset_settings)
        self.log_panel = LogPanel()
        self.arduino_panel = ArduinoPanel()
        self.arduino_panel.connect_requested.connect(self.connect_arduino)
        self.arduino_panel.disconnect_requested.connect(self.disconnect_arduino)
        self.arduino_panel.ping_requested.connect(
            lambda: self._serial(self.link.ping, self._on_reply, "Ping")
        )
        self.arduino_panel.lcd_test_requested.connect(
            lambda: self._serial(self.link.display_test, self._on_reply, "LCD test")
        )
        self.arduino_panel.status_requested.connect(
            lambda st: self._serial(
                lambda: self.link.send_status(StatusState(st)), self._on_reply, "Status"
            )
        )
        self.arduino_panel.harvest_requested.connect(self.send_harvest_test)

        area = Qt.DockWidgetArea
        self.docks = []
        for title, widget, where in (
            ("Camera", self.camera_panel, area.LeftDockWidgetArea),
            ("Algorithm", self.algorithm_panel, area.RightDockWidgetArea),
            ("Parameters", self.params_panel, area.RightDockWidgetArea),
            ("Log", self.log_panel, area.BottomDockWidgetArea),
            ("Arduino", self.arduino_panel, area.RightDockWidgetArea),
        ):
            dock = QDockWidget(title, self)
            dock.setObjectName(title)
            dock.setWidget(widget)
            self.addDockWidget(where, dock)
            dock.hide()
            self.docks.append(dock)
        self.tabifyDockWidget(self.docks[1], self.docks[2])
        self.tabifyDockWidget(self.docks[1], self.docks[4])

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        for text, slot in (
            ("Load image for analysis…", self.load_image_dialog),
            ("Save snapshot", self.save_snapshot),
            ("Save last burst frames", self.save_burst),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        view = self.menuBar().addMenu("&View")
        self.debug_action = QAction("Debug panels", self, checkable=True)
        self.debug_action.setShortcut(QKeySequence("Ctrl+D"))
        self.debug_action.toggled.connect(self.toggle_debug)
        view.addAction(self.debug_action)
        view.addSeparator()
        for dock in self.docks:
            view.addAction(dock.toggleViewAction())

    def _debug_visible(self) -> bool:
        return any(d.isVisible() for d in self.docks)

    def toggle_debug(self, on: bool) -> None:
        for dock in self.docks:
            dock.setVisible(on)
        if on:
            self.docks[1].raise_()
            # Give the camera feed and the algorithm view room; the run view shrinks.
            self.resizeDocks(self.docks[:2], [560, 620], Qt.Orientation.Horizontal)
        self.debug_action.blockSignals(True)
        self.debug_action.setChecked(on)
        self.debug_action.blockSignals(False)

    # ---------------------------------------------------------------- helpers
    def log(self, message: str, level: str = "INFO") -> None:
        self.log_panel.log(message, level)
        self.statusBar().showMessage(message, 8000)

    def _run(self, fn, on_done, what: str) -> None:
        if self.busy:
            self.log(f"Busy — ignored: {what}", "WARN")
            return
        self.busy = True
        self._set_buttons_enabled(False)
        task = _Task(fn)
        self._tasks.add(task)

        def finish(handler, payload):
            self._tasks.discard(task)
            self.busy = False
            self._set_buttons_enabled(True)
            handler(payload)
            self._update_status()

        task.signals.done.connect(lambda r: finish(on_done, r))
        task.signals.failed.connect(lambda msg: finish(lambda m: self._fail(what, m), msg))
        self.pool.start(task)

    def _fail(self, what: str, message: str) -> None:
        self.log(f"{what} failed: {message}", "ERROR")
        QMessageBox.warning(self, f"{what} failed", message)

    def _set_buttons_enabled(self, on: bool) -> None:
        self.detect_button.setEnabled(on)
        for b in self.step_buttons.values():
            b.setEnabled(on)

    def _camera_running(self) -> bool:
        return self.grabber is not None and self.grabber.running

    def _require_camera(self) -> bool:
        if self._camera_running():
            return True
        self.log("No camera running: connect one first (debug panels > Camera).", "WARN")
        QMessageBox.information(
            self, "No camera", "Connect a camera first (Ctrl+D → Camera panel → Connect)."
        )
        return False

    def _cal_camera_index(self) -> int | None:
        return None if self.demo_mode else self.camera_index

    # ---------------------------------------------------------------- camera
    def connect_camera(self, index: int | None = None) -> None:
        self.disconnect_camera()
        if self.demo_mode:
            scene = self.camera_panel.scene.currentText()
            source = GeneratedSource(lambda i: demo.render(scene, i), f"SIMULATED: {scene}")
        else:
            index = self.camera_panel.index.value() if index is None else index
            self.settings.camera.index = index
            source = OpenCVCamera(self.settings.camera)
        grabber = FrameGrabber(source)
        self.log("Connecting camera…")

        def done(info) -> None:
            self.grabber = grabber
            self.camera_index = None if self.demo_mode else index
            self._reported_error = None
            self.log(
                f"Camera: {info.name}, {info.width}x{info.height}, open {info.open_seconds:.1f} s"
            )
            for w in info.warnings:
                self.log(w, "WARN")
            if info.controls:
                self.log(
                    "Driver-reported controls (not locked by this app): "
                    + ", ".join(f"{k}={v:g}" for k, v in info.controls)
                )

        self._run(grabber.start, done, "Connect camera")

    def disconnect_camera(self) -> None:
        if self.grabber is not None:
            self.grabber.stop()
            self.grabber = None
            self.log("Camera disconnected.")
        self._update_status()

    def _set_demo_scene(self, scene: str) -> None:
        if self.demo_mode and self.grabber is not None:
            src = self.grabber.source
            if isinstance(src, GeneratedSource):
                src.set_generator(lambda i: demo.render(scene, i), f"SIMULATED: {scene}")
                self.log(f"Demo scene: {scene} — {demo.DEMO_SCENES[scene].description}")

    def _switch_demo_scene(self, scene: str) -> None:
        """Demo convenience: show the scene a setup step needs."""
        if self.demo_mode and self.camera_panel.scene.currentText() != scene:
            self.camera_panel.scene.setCurrentText(scene)

    def load_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load image", str(CAPTURE_DIR), "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> None:
        try:
            image = load_image(path)
        except CameraError as exc:
            self._fail("Load image", str(exc))
            return
        self.disconnect_camera()
        grabber = FrameGrabber(image_source(image, f"image {Path(path).name}"))
        grabber.start()
        self.grabber = grabber
        self.log(f"Analysing loaded image {path} (repeated frame: no frame-to-frame variation).")
        self._update_status()

    # ---------------------------------------------------------------- calibration
    def calibrate(self) -> None:
        if not self._require_camera():
            return
        self._switch_demo_scene("board")
        grabber, info = self.grabber, self.grabber.info

        def work():
            if self.demo_mode:
                time.sleep(0.1)  # let the scene switch reach the grabber
            images = [f.image for f in grabber.burst(3)]
            image = np.median(np.stack(images), axis=0).astype(np.uint8)  # less noise
            cal = calib.calibrate_board(
                image,
                self.settings.calibration,
                camera_index=self._cal_camera_index(),
                camera_name=info.name if info else "",
                simulated=self.demo_mode or bool(info and info.simulated),
            )
            return cal, image

        def done(result) -> None:
            cal, image = result
            self.cal, self.cal_image = cal, image
            if cal.valid:
                self.log(
                    f"Board calibrated: RMS {cal.reprojection_rms_px:.2f} px "
                    f"(~{cal.reprojection_rms_mm:.2f} mm), {cal.px_per_mm_at_spear:.2f} px/mm"
                )
                self._autosave()
            else:
                self.log("Calibration REJECTED: " + "; ".join(cal.problems), "ERROR")
            for w in cal.warnings:
                self.log(w, "WARN")

        self._run(work, done, "Calibrate board")

    def select_swatch(self) -> None:
        if self.cal is None or not self.cal.valid:
            QMessageBox.information(self, "Swatch", "Calibrate the board first.")
            return
        image = self.cal_image
        if image is None:  # calibration was loaded from file: use a fresh frame
            if not self._require_camera():
                return
            frame = self.grabber.latest()
            image = None if frame is None else frame.image
        if image is None:
            return
        cal = self.cal
        dialog = SwatchDialog(image, lambda roi: calib.select_swatch(cal, image, roi)[1], self)
        if dialog.exec() and dialog.roi is not None:
            sample, problems = calib.select_swatch(cal, image, dialog.roi)
            if sample is None:
                self._fail("Swatch", "; ".join(problems))
                return
            self.cal = calib.with_swatch(cal, sample)
            s = sample.stats
            self.log(f"Swatch: L* {s.lab_median[0]:.1f}, C* {s.chroma_median:.1f}, {s.pixels} px")
            self._autosave()
        self._update_status()

    def capture_backdrop(self) -> None:
        if self.cal is None or not self.cal.valid:
            QMessageBox.information(self, "Backdrop", "Calibrate the board first.")
            return
        if not self._require_camera():
            return
        self._switch_demo_scene("backdrop")
        grabber, cal, det = self.grabber, self.cal, self.settings.detection

        def work():
            if self.demo_mode:
                time.sleep(0.1)
            frames = [f.image for f in grabber.burst(3)]
            return capture_backdrop_reference(frames, cal, det)

        def done(result) -> None:
            ref, problems = result
            if ref is None:
                self._fail("Backdrop reference", "; ".join(problems))
                return
            self.cal = replace(self.cal, backdrop_reference=ref)
            self.log(f"Backdrop reference: L* {ref.lab_median[0]:.1f}")
            self._autosave()

        self._run(work, done, "Capture backdrop")

    def use_demo_calibration(self) -> None:
        self._run(demo.demo_calibration, self._set_demo_cal, "Demo calibration")

    def _set_demo_cal(self, cal) -> None:
        self.cal, self.cal_image = cal, demo.render("board")
        self.log("SIMULATED calibration loaded (board, swatch, backdrop).")
        self._switch_demo_scene("dark-healthy-long")

    def acknowledge_camera_index(self) -> None:
        if self.cal is not None:
            self.log(
                f"Acknowledged: calibration from camera {self.cal.camera_index} used with "
                f"camera {self.camera_index} (operator confirmed same device).",
                "WARN",
            )
            self.cal = replace(self.cal, camera_index=self.camera_index)
            self._autosave()
        self._update_status()

    def _autosave(self) -> None:
        if not self.demo_mode and self.cal is not None:  # never overwrite with SIMULATED data
            self.save_calibration(BOARD_CALIBRATION_PATH, quiet=True)

    def save_calibration(self, path: Path, quiet: bool = False) -> None:
        if self.cal is None:
            self.log("No calibration to save.", "WARN")
            return
        if self.demo_mode and not quiet:
            path = path.with_name("demo_" + path.name)
        calib.save_calibration(self.cal, path)
        self.log(f"Calibration saved to {path}")

    def load_calibration(self, path: Path, quiet: bool = False) -> None:
        if self.demo_mode:
            path = path.with_name("demo_" + path.name)
        try:
            self.cal = calib.load_calibration(path)
        except StorageError as exc:
            if not quiet:
                self._fail("Load calibration", str(exc))
            return
        self.cal_image = None
        self.log(f"Calibration loaded from {path} (created {self.cal.created_at})")
        self._update_status()

    # ---------------------------------------------------------------- detection
    def detect(self) -> None:
        if self.busy or not self._require_camera():
            return
        grabber, s = self.grabber, self.settings
        wait = self.wait_still.isChecked()
        cal = self.cal or calib.BoardCalibration(False, ("not calibrated",), (), 0, 0)
        index = self._cal_camera_index()
        t0 = time.perf_counter()

        def work():
            waited = None
            if wait:
                still, waited = grabber.wait_until_still(
                    s.detection.still_max_motion, s.detection.still_timeout_s
                )
                if not still:
                    waited = -waited  # negative: timed out while still moving
            frames = [f.image for f in grabber.burst(max(1, s.detection.burst_frames))]
            t_captured = time.perf_counter()
            a = analyze_burst(frames, cal, s.detection, s.color, s.decision, index)
            return frames, a, waited, (t_captured - t0) * 1000, (time.perf_counter() - t0) * 1000

        self.decision_label.setText("…")
        self._run(work, self._show_detection, "Detect")

    def reanalyze(self) -> None:
        if not self.last_frames:
            self.log("No burst to re-analyse yet.", "WARN")
            return
        frames, s = self.last_frames, self.settings
        cal = self.cal or calib.BoardCalibration(False, ("not calibrated",), (), 0, 0)
        index = self._cal_camera_index()

        def work():
            t0 = time.perf_counter()
            a = analyze_burst(frames, cal, s.detection, s.color, s.decision, index)
            return frames, a, None, 0.0, (time.perf_counter() - t0) * 1000

        self.log("Re-analysing the last burst with current parameters…")
        self._run(work, self._show_detection, "Re-analyse")

    def _show_detection(self, result) -> None:
        frames, a, waited, capture_ms, total_ms = result
        self.last_frames, self.last_analysis = frames, a
        d = a.decision
        color = DECISION_COLORS[d.decision]
        self.decision_label.setText(str(d.decision))
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {color};")
        if a.height is not None:
            self.height_label.setText(
                f"Height: {a.height.height_mm:.1f} ± {a.height.uncertainty_mm:.1f} mm"
            )
        else:
            self.height_label.setText("Height: –")
        self.color_label.setText(f"Colour: {a.color.color}  ({a.color.confidence:.2f})")
        self.reason_label.setText(d.reasons[0] if d.reasons else "")
        warnings = list(d.warnings) + list(a.color.warnings)
        if waited is not None and waited < 0:
            warnings.insert(0, f"image never became still ({-waited:.1f} s): spear may be moving")
        self.warning_label.setText("\n".join(f"⚠ {w}" for w in warnings[:4]))

        overlay = frames[-1]
        if self.cal is not None and self.cal.homography is not None:
            overlay = draw_detection_overlay(frames[-1], a, self.cal)
        self.algorithm_panel.show_analysis(a, frames[-1], overlay, self.cal or _EMPTY_CAL)
        timing = f"capture {capture_ms:.0f} ms, total {total_ms:.0f} ms"
        if waited is not None:
            timing = f"still-wait {abs(waited):.2f} s, " + timing
        h = f"{a.height.height_mm:.1f}±{a.height.uncertainty_mm:.1f}" if a.height else "–"
        self.log(f"{d.decision}: h={h} colour={a.color.color} — {d.reasons[0]} ({timing})")
        self._log_csv(a, total_ms)
        if self.link.connected:  # report to the LCD; a RESULT never actuates anything
            h = a.height.height_mm if a.height else None
            self._serial(
                lambda: self.link.send_result(h, d.color, d.decision, d.confidence),
                self._on_reply,
                "Send result",
                quiet=True,
            )

    def _log_csv(self, a: SpearAnalysis, total_ms: float) -> None:
        h = a.height
        append_csv(
            LOG_DIR / "detections.csv",
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "simulated": self.demo_mode,
                "source": self.grabber.info.name if self.grabber and self.grabber.info else "",
                "decision": a.decision.decision,
                "height_mm": f"{h.height_mm:.2f}" if h else "",
                "uncertainty_mm": f"{h.uncertainty_mm:.2f}" if h else "",
                "colour": a.color.color,
                "colour_conf": f"{a.color.confidence:.2f}",
                "base_source": a.base_source,
                "x_mm": f"{a.x_mm:.1f}" if a.x_mm is not None else "",
                "reasons": " | ".join(a.decision.reasons),
                "warnings": " | ".join((h.warnings if h else ()) + a.color.warnings),
                "total_ms": f"{total_ms:.0f}",
            },
        )

    # ---------------------------------------------------------------- files
    def save_snapshot(self) -> None:
        frame = self.grabber.latest() if self.grabber else None
        if frame is None:
            self.log("No frame to save.", "WARN")
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        tag = "sim_" if self.demo_mode else ""
        path = CAPTURE_DIR / f"{tag}snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(path), frame.image)
        self.log(f"Snapshot saved: {path}")

    def save_burst(self) -> None:
        if not self.last_frames:
            self.log("No burst to save yet.", "WARN")
            return
        tag = "sim_" if self.demo_mode else ""
        folder = CAPTURE_DIR / f"{tag}burst_{time.strftime('%Y%m%d_%H%M%S')}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(self.last_frames):
            cv2.imwrite(str(folder / f"frame_{i}.png"), f)
        if self.last_analysis is not None:
            (folder / "result.txt").write_text(self.algorithm_panel.summary.toPlainText() + "\n")
        self.log(f"Burst saved: {folder}")

    def save_settings(self) -> None:
        save_json(SETTINGS_PATH, settings_to_dict(self.settings))
        self.log(f"Settings saved to {SETTINGS_PATH}")

    def reset_settings(self) -> None:
        camera = self.settings.camera
        self.settings = AppSettings(camera=camera)
        self.params_panel.reload(self.settings)
        self.log("Detection/colour/decision settings reset to defaults (not saved).")

    # ---------------------------------------------------------------- arduino
    def _serial(self, fn, on_done, what: str, quiet: bool = False, on_fail=None) -> None:
        """Serial work on the pool. Independent of `busy` (the link has its own lock)."""
        task = _Task(fn)
        self._tasks.add(task)

        def done(result) -> None:
            self._tasks.discard(task)
            on_done(result)
            self._refresh_link()

        def failed(message: str) -> None:
            self._tasks.discard(task)
            self.log(f"{what} failed: {message}", "ERROR")
            if on_fail:
                on_fail()
            if not quiet:
                QMessageBox.warning(self, f"{what} failed", message)
            self._refresh_link()

        task.signals.done.connect(done)
        task.signals.failed.connect(failed)
        self.pool.start(task)

    def connect_arduino(self, port: str | None) -> None:
        if not port:
            return
        self.arduino_panel.select_port(port)
        self.settings.serial.port = None if port == SIMULATED_PORT else port

        def done(_result) -> None:
            self.log(f"Arduino connected on {port}")
            ready = self.cal is not None and not self.cal.missing_steps
            state = StatusState.CALIBRATED if ready else StatusState.UNCALIBRATED
            self._serial(lambda: self.link.send_status(state), self._on_reply, "Status", True)

        self.log(f"Connecting to Arduino on {port} (the Uno resets: ~2 s)…")
        self._serial(lambda: self.link.open(port), done, "Connect Arduino")

    def disconnect_arduino(self) -> None:
        self.link.close()
        self.link.port = None
        self.log("Arduino disconnected.")
        self._refresh_link()

    def _on_reply(self, reply: Reply) -> None:
        level = "INFO" if reply.kind is ReplyKind.ACK else "WARN"
        self.log(f"Arduino reply: {self.link.last_rx}", level)

    def send_harvest_test(self) -> None:
        enabled = self.arduino_panel.actuators_enabled.isChecked()
        self.log("Sending HARVEST test command (explicit operator action).", "WARN")
        self._serial(lambda: self.link.send_harvest(enabled), self._on_reply, "HARVEST test")

    def _heartbeat(self) -> None:
        if not self.link.connected or self._heartbeat_inflight:
            return
        self._heartbeat_inflight = True

        def clear(*_args) -> None:
            self._heartbeat_inflight = False

        self._serial(self.link.ping, clear, "Heartbeat", quiet=True, on_fail=clear)

    def _refresh_link(self) -> None:
        link = self.link
        self.arduino_panel.show_link(link.lcd, link.last_tx, link.last_rx)
        if link.connected and link.lcd:
            self.lcd_label.setText(f"LCD  [{link.lcd[0]:<16}]  [{link.lcd[1]:<16}]")
        elif not link.connected:
            self.lcd_label.setText("")
        self._update_status()

    # ---------------------------------------------------------------- status
    def _tick(self) -> None:
        g = self.grabber
        if g is not None and g.error and g.error != self._reported_error:
            self._reported_error = g.error
            self.log(g.error, "ERROR")
            self._update_status()
        if g is None or not self.docks[0].isVisible():
            return
        frame = g.latest()
        if frame is None:
            return
        image = frame.image
        cal = self.cal
        same_size = cal is not None and (cal.image_width, cal.image_height) == image.shape[1::-1]
        if same_size and self.camera_panel.show_calibration.isChecked():
            image = calib.draw_calibration_overlay(image, cal)
        if (
            self.last_analysis is not None
            and cal is not None
            and cal.homography is not None
            and self.camera_panel.show_detection.isChecked()
        ):
            image = draw_detection_overlay(image, self.last_analysis, cal)
        self.camera_panel.view.set_image(image)
        info = g.info
        if info is not None:
            name = getattr(g.source, "name", info.name)  # demo scene may have changed
            self.camera_panel.info.setText(
                f"{name} · {info.width}x{info.height} · measured {g.fps_measured:.1f} fps"
            )

    def _update_status(self) -> None:
        g = self.grabber
        if g is None:
            self._pill(self.camera_pill, "Camera: not connected", GREY)
        elif g.error:
            self._pill(self.camera_pill, "Camera: LOST", RED)
        elif g.info and g.info.simulated:
            self._pill(self.camera_pill, "Camera: SIMULATED", BLUE)
        else:
            name = g.info.name if g.info else "?"
            self._pill(self.camera_pill, f"Camera: {name}", GREEN)
        if self.link.connected:
            sim = self.link.simulated
            self._pill(
                self.arduino_pill,
                "Arduino: SIMULATED" if sim else "Arduino: OK",
                BLUE if sim else GREEN,
            )
        elif self.link.port is not None:
            self._pill(self.arduino_pill, "Arduino: LOST", RED)
        else:
            self._pill(self.arduino_pill, "Arduino: not connected", GREY)

        cal = self.cal
        self.ack_button.hide()
        problems = []
        if cal is not None and g is not None and g.info is not None and not g.error:
            problems = cal.compatibility_problems(g.info.width, g.info.height, self.camera_index)
            res_ok = (g.info.width, g.info.height) == (cal.image_width, cal.image_height)
            if problems and res_ok and not self.demo_mode:
                self.ack_button.show()
        if cal is None:
            self._pill(self.cal_pill, "Calibration: none", GREY)
        elif not cal.valid:
            self._pill(self.cal_pill, "Calibration: INVALID", RED)
        elif problems:
            self._pill(self.cal_pill, "Calibration: does not match camera", RED)
        elif cal.missing_steps:
            self._pill(self.cal_pill, "Calibration: incomplete", AMBER)
        else:
            sim = " (SIM)" if cal.simulated else ""
            self._pill(self.cal_pill, f"Calibration: READY{sim}", GREEN)
        if problems:
            self.warning_label.setText("\n".join(f"⚠ {p}" for p in problems))

        ok, todo = "✓", "✗"
        self.step_labels["board"].setText(
            f"{ok} RMS {cal.reprojection_rms_px:.2f} px"
            if cal is not None and cal.valid
            else f"{todo} " + ("; ".join(cal.problems)[:80] if cal else "not calibrated")
        )
        swatch = cal.swatch if cal else None
        self.step_labels["swatch"].setText(
            f"{ok} L* {swatch.stats.lab_median[0]:.1f}" if swatch else f"{todo} not selected"
        )
        ref = cal.backdrop_reference if cal else None
        self.step_labels["backdrop"].setText(
            f"{ok} L* {ref.lab_median[0]:.1f}" if ref else f"{todo} not captured"
        )

    @staticmethod
    def _pill(label: QLabel, text: str, color: str) -> None:
        label.setText(text)
        label.setStyleSheet(PILL.format(color))

    # ---------------------------------------------------------------- shutdown
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.timer.stop()
        self.heartbeat.stop()
        self.link.close()
        if self.grabber is not None:
            self.grabber.stop()
        self.pool.waitForDone(3000)
        super().closeEvent(event)


_EMPTY_CAL = calib.BoardCalibration(False, ("not calibrated",), (), 0, 0)


def load_settings() -> AppSettings:
    if SETTINGS_PATH.exists():
        try:
            return settings_from_dict(AppSettings, load_json(SETTINGS_PATH))
        except StorageError as exc:
            print(f"WARNING: ignoring settings file: {exc}")
    return AppSettings()


def run_gui(demo_mode: bool = False, camera_index: int | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ME-320 Sensing Lab")
    settings = load_settings()
    if camera_index is not None:
        settings.camera.index = camera_index
    window = MainWindow(settings, demo_mode)
    window.show()
    window.connect_camera(None if demo_mode else settings.camera.index)
    port = SIMULATED_PORT if demo_mode else settings.serial.port
    if port and port in {p.device for p in list_ports()}:
        window.connect_arduino(port)
    return app.exec()
