"""ME-320 Sensing Lab main window.

Layout: the live camera on the left; on the right the last result above three tabs
(Setup, Testing, Run). Dockable *advanced panels* (View menu, Ctrl+D) show every
intermediate result of the algorithm, the parameters, the Arduino port and the log.
Camera reading runs on the FrameGrabber thread; mat finding and detection run on a
QThreadPool so the UI never blocks.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from me320_sensing import mat, mat_sim
from me320_sensing import mat_detection as md
from me320_sensing.camera import (
    CameraError,
    FrameGrabber,
    GeneratedSource,
    OpenCVCamera,
    image_source,
    load_image,
    motion_score,
)
from me320_sensing.config import (
    CAPTURE_DIR,
    HARVEST_THRESHOLD_MM,
    LOG_DIR,
    SETTINGS_PATH,
    AppSettings,
    HarvestSettings,
)
from me320_sensing.detection import SpearAnalysis
from me320_sensing.harvest import (
    ROUTINE,
    clear_view,
    return_to_wait,
    run_bunch,
    run_led_test,
    run_pick,
    verdict,
)
from me320_sensing.models import ColorClass, ColorEstimate, Decision
from me320_sensing.runs import RunSession, SpearRecord, format_elapsed
from me320_sensing.serial_link import (
    SERVO_MAX_DEG,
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
from me320_sensing.ui_widgets import ImageView, RectangleDialog

DECISION_COLORS = {
    Decision.ELIGIBLE: "#2e7d32",
    Decision.REJECT: "#c62828",
    Decision.UNKNOWN: "#ef8f00",
}
RUN_COLUMNS = ["#", "Run time", "Height", "Colour", "Outcome", "Pick"]
PILL = "padding: 4px 10px; border-radius: 10px; color: white; background: {};"
GREEN, RED, AMBER, GREY, BLUE = "#2e7d32", "#c62828", "#ef8f00", "#757575", "#1565c0"
MUTED = "#8a8a8a"  # secondary text, readable on light and dark themes
# The result word: large for a verdict (readable from a distance), smaller when idle.
DECISION_PX, IDLE_PX = 46, 26
MEASURE_PX = 18  # the height and colour lines under it
# Run table Outcome cell colours; outcomes not listed keep the normal text colour.
OUTCOME_COLORS = {
    "harvested": GREEN,
    "rejected": GREY,
    "pick failed": AMBER,
    "unsure, not picked": AMBER,
}
HELP_HTML = """
<h3>Keys</h3>
<table cellspacing="4">
<tr><td><b>Space</b></td><td>Detect. It picks only on the Run tab with <b>Arm enabled</b>
ticked; on the other tabs it only measures and lights the LEDs.</td></tr>
<tr><td><b>Esc</b></td><td>STOP ARM: halts all three motors where they are.</td></tr>
<tr><td><b>Ctrl+D</b></td><td>Show or hide the Advanced panels.</td></tr>
</table>
<h3>Workflow</h3>
<ol>
<li><b>Setup</b>: connect the camera and the Arduino.</li>
<li><b>Find mat</b>: all 6 markers found; adjust the rectangle if needed.</li>
<li>Check with an <b>80 mm</b> black spear: it must read REJECT with a red height LED.</li>
<li><b>Testing</b>: LED test, then power and nudge each motor by hand.</li>
<li>Tick <b>Arm enabled</b> with hands clear.</li>
<li><b>Run</b>: Start run, then Space for each spear.</li>
</ol>
"""
# Arm test buttons: (servo, row title, ((HarvestSettings field holding the angle, text), ...))
JOG_MOVES = (
    (
        "SWING",
        "Swing",
        (
            ("swing_rest_deg", "Rest"),
            ("swing_wait_deg", "Wait"),
            ("swing_spear_deg", "At spear"),
            ("swing_release_deg", "Release"),
        ),
    ),
    ("GRIP", "Gripper", (("grip_open_deg", "Open"), ("grip_closed_deg", "Close"))),
    ("BUNCH", "Buncher", (("bunch_rest_deg", "Rest"), ("bunch_open_deg", "Release bunch"))),
)
MOTOR_NAMES = {servo: title for servo, title, _moves in JOG_MOVES}
# What a lower / higher angle does to each motor, as reported by the team on 2026-12-12
# (not yet checked by this software on the robot): correct them here after testing.
# Captions sit over the nudge buttons; {n} in a tooltip is the nudge size in degrees.
DIRECTIONS = {
    "SWING": {
        "down": "◀ to rest",
        "up": "to spear ▶",
        "down_tip": "Swing {n}° towards rest, out of the camera's view",
        "up_tip": "Swing {n}° towards the spear",
    },
    "GRIP": {
        "down": "◀ opens",
        "up": "closes ▶",
        "down_tip": "Open the gripper by {n}°",
        "up_tip": "Close the gripper by {n}°",
    },
    "BUNCH": {
        "down": "◀ back to rest",
        "up": "releases ▶",
        "down_tip": "Move the buncher {n}° back towards rest",
        "up_tip": "Move the buncher {n}° towards releasing the bunch",
    },
}
NUDGE_STEPS = (-10, -5, -1, 1, 5, 10)  # degrees; small moves for finding a motor's limits
# Per servo: (HarvestSettings field for its speed, field for its rest angle)
SERVO_SETTINGS = {
    "SWING": ("swing_ms_per_deg", "swing_rest_deg"),
    "GRIP": ("grip_ms_per_deg", "grip_open_deg"),
    "BUNCH": ("bunch_ms_per_deg", "bunch_rest_deg"),
}
# Routine editor, Timing area: (field, label, unit, maximum, decimals; 0 = whole number)
TIMING_FIELDS = (
    ("swing_ms_per_deg", "Swing speed", " ms/°", 99, 0),
    ("grip_ms_per_deg", "Gripper speed", " ms/°", 99, 0),
    ("bunch_ms_per_deg", "Buncher speed", " ms/°", 99, 0),
    ("settle_after_swing_s", "Settle after a swing", " s", 10, 2),
    ("settle_after_close_s", "Settle after closing", " s", 10, 2),
    ("settle_after_open_s", "Settle after opening", " s", 10, 2),
)
BUNCH_FIELDS = (
    ("bunch_rest_deg", "Rest", "°", 180, 0),
    ("bunch_open_deg", "Open", "°", 180, 0),
    ("bunch_step_deg", "Step", "°", 180, 0),
    ("bunch_step_pause_s", "Pause per step", " s", 10, 2),
    ("bunch_hold_s", "Hold open", " s", 30, 1),
)
AUTOSAVE_MS = 500  # routine edits are saved this long after the last change
MAT_REFIT_S = 0.5  # the live view looks for the mat again this often
ZERO_BURSTS = 3  # "Zero on this spear" averages this many bursts


def analyze_on_mat(frames, settings: AppSettings, roi, reference: md.MatFit | None):
    """Measure a burst against the mat.

    The burst's own mat fit always comes first: the mat is in every picture, so a camera
    that was nudged since Find mat does not matter. Only when the burst's markers cannot
    be read (soft focus, glare) is the Find mat fit used instead, and then only if at
    least two markers of this burst confirm that the mat has not moved.
    """
    m = md.analyze_mat(frames, settings, roi)
    height, width = frames[0].shape[:2]
    if (
        not m.fit.valid
        and reference is not None
        and reference.valid
        and (reference.image_width, reference.image_height) == (width, height)
    ):
        m = md.analyze_mat(frames, settings, roi, reference_fit=reference)
    return m


ROI_FIELDS = ("roi_x0", "roi_y0", "roi_x1", "roi_y1", "roi_image_width", "roi_image_height")


def _typed(box: QSpinBox) -> int:
    """The angle in `box`, with whatever was just typed applied and shown.

    On macOS clicking a button does not take the focus from the box, so text the
    box has not accepted yet would stay on screen while the value kept its old
    number.
    """
    box.interpretText()
    box.setValue(box.value())  # redraw the text even when the number did not change
    return box.value()


class _SpaceDetects(QObject):
    """Lets the Space shortcut through when a number box has the focus. A box would
    otherwise swallow Space, so after fixing an angle detect would not work."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        # Swallowed before the box can accept it, so the window's shortcut fires.
        return event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space


def _paint(button: QPushButton, color: str, font_px: int) -> None:
    """A solid coloured button that still greys out when disabled."""
    button.setStyleSheet(
        f"QPushButton {{ font-size: {font_px}px; font-weight: 700; color: white; "
        f"background: {color}; border-radius: 8px; padding: 6px 14px; }}"
        "QPushButton:disabled { background: #9e9e9e; color: #e0e0e0; }"
    )


class _Line(QLabel):
    """A label that takes no room while it has no text."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        super().setText(text)
        self.setVisible(bool(text))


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
        # The calibration mat as the live view last saw it (inside the rectangle, if one
        # is set). None until Find mat is pressed or a rectangle exists.
        self.mat_fit: md.MatFit | None = None
        self._mat_fit_at = 0.0
        # The whole-picture fit of the last successful Find mat: the fallback when a
        # burst's own markers cannot be read (see analyze_on_mat).
        self.reference_fit: md.MatFit | None = None
        # A rectangle set on SIMULATED frames must never reach the real robot (and the
        # real one means nothing on simulated frames): demo mode starts without one and
        # writes back the rectangle it found in the settings.
        self._kept_roi = {f: getattr(settings.mat, f) for f in ROI_FIELDS}
        if demo_mode:
            for f in ROI_FIELDS:
                setattr(settings.mat, f, 0)
        self._mat_searched = False  # Find mat was pressed since the camera was connected
        self.last_frames: list[np.ndarray] = []
        self.last_analysis: SpearAnalysis | None = None
        self.last_mat: md.MatAnalysis | None = None  # last_analysis with its mat fit
        self.busy = False
        self.picking = False  # the arm may be moving: other arm actions are refused
        # True while a detection owns the arm: it swung out of view to measure, and must
        # end with a pick or a return to the wait pose.
        self._arm_cycle = False
        # Set by STOP ARM: a pick, a bunch and the swings around a measurement check it
        # between moves, as a STOP that lands during a pause stops nothing on the Arduino.
        self._arm_stop = threading.Event()
        self._led_testing = False
        self._sleep = time.sleep  # LED test pauses; tests replace it
        self.run: RunSession | None = None  # the current (or last) timed run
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
        # Routine and mat edits are saved by themselves, once the operator stops changing them.
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(AUTOSAVE_MS)
        self._save_timer.timeout.connect(self._autosave)
        self._build_run_view()
        self._build_debug_docks()
        self._build_menus()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.heartbeat = QTimer(self)  # lets both sides notice a dead link
        self.heartbeat.timeout.connect(self._heartbeat)
        self.heartbeat.start(5000)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._space_pressed)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.stop_arm)

        # Nothing measured is kept from an earlier session: the mat is found again in
        # every frame. Only the analysed rectangle is remembered, for the same picture size.
        self.log("Demo mode: all frames are SIMULATED." if demo_mode else "Real camera mode.")
        self._update_status()

    # ---------------------------------------------------------------- layout
    def _build_run_view(self) -> None:
        """Top bar (status + arm safety), live camera on the left, and on the right
        the last result above three tabs: Setup, Testing, Run."""
        # ---- top bar: always visible
        self.camera_pill, self.mat_pill, self.arduino_pill = QLabel(), QLabel(), QLabel()
        top = QHBoxLayout()
        for p in (self.camera_pill, self.mat_pill, self.arduino_pill):
            top.addWidget(p)
        top.addStretch()
        self.harvest_enabled = QCheckBox("Arm enabled")
        self.harvest_enabled.setToolTip(
            "Powers the three motors: a limp motor jumps to the start pose now (swing at "
            "its wait angle, gripper closed, buncher at rest); a motor already powered "
            "stays where it is. DETECT & PICK then swings the arm out of view, measures, "
            "and picks valid spears. Always off when the app starts."
        )
        self.harvest_enabled.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.harvest_enabled.setChecked(False)  # never remembered: OFF at every start
        self.harvest_enabled.toggled.connect(self._toggle_harvest)
        self.stop_button = QPushButton("STOP ARM  (Esc)")
        self.stop_button.setToolTip(
            "Halt all three motors (swing, gripper, buncher) where they are, even mid-pick "
            "or mid-bunch. Keyboard: Esc."
        )
        _paint(self.stop_button, RED, 22)  # the emergency control: the biggest button up here
        self.stop_button.setMinimumSize(220, 52)
        self.stop_button.clicked.connect(self.stop_arm)
        top.addWidget(self.harvest_enabled)
        top.addWidget(self.stop_button)

        # ---- left: live camera
        self.live_view = ImageView("No camera connected")
        self.live_info = QLabel("")
        self.live_info.setStyleSheet(f"color: {MUTED};")
        self.steady_label = QLabel("")
        self.steady_label.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.steady_override = QCheckBox("Override: judge even if not steady")
        self.steady_override.setToolTip(
            "Normally a detection is refused until the image has been still for a few "
            "frames. With this ticked it waits the same short time, then judges anyway "
            "and shows a warning."
        )
        self.steady_override.setChecked(False)  # never remembered: OFF at every start
        self._steady_prev: tuple[int, np.ndarray] | None = None
        steady_row = QHBoxLayout()
        steady_row.addWidget(self.steady_label)
        steady_row.addStretch()
        steady_row.addWidget(self.steady_override)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.live_view, 1)
        left_layout.addLayout(steady_row)
        left_layout.addWidget(self.live_info)

        # ---- right, top: the last result
        self.decision_label = QLabel()
        self.decision_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._show_decision("–", MUTED, verdict=False)
        self.height_label = QLabel()
        self.color_label = QLabel()
        for lbl in (self.height_label, self.color_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._clear_measures()
        # Empty lines take no room, so the panel stays small until there is something to say.
        self.reason_label = _Line()
        self.warning_label = _Line()
        self.last_label = _Line()
        for lbl in (self.reason_label, self.warning_label, self.last_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
        self.reason_label.setStyleSheet("font-size: 14px;")
        self.warning_label.setStyleSheet(f"color: {AMBER};")
        self.last_label.setStyleSheet(f"font-size: 14px; color: {MUTED};")
        result = QFrame()
        result.setObjectName("result")
        result.setStyleSheet(
            "#result { border: 1px solid rgba(136, 136, 136, 0.4); border-radius: 10px; }"
        )
        result_layout = QVBoxLayout(result)
        result_layout.setContentsMargins(8, 2, 8, 4)
        result_layout.setSpacing(0)
        measures = QHBoxLayout()
        measures.addWidget(self.height_label)
        measures.addWidget(self.color_label)
        result_layout.addWidget(self.decision_label)
        result_layout.addLayout(measures)
        for w in (self.reason_label, self.warning_label, self.last_label):
            result_layout.addWidget(w)

        # ---- right, bottom: tabs
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab { font-size: 16px; padding: 6px 22px; }")
        self.setup_tab = self._build_setup_tab()
        self.testing_tab = self._build_testing_tab()
        self.run_tab = self._build_run_tab()
        self.tabs.addTab(self.setup_tab, "1  Setup")
        self.tabs.addTab(self.testing_tab, "2  Testing")
        self.tabs.addTab(self.run_tab, "3  Run")

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(result)
        right_layout.addWidget(self.tabs, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setChildrenCollapsible(False)
        split.setSizes([450, 650])  # proportions; the user can drag the divider

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        if self.demo_mode:
            banner = QLabel("SIMULATED DEMO — synthetic frames, not a real camera")
            banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
            banner.setStyleSheet(f"background: {BLUE}; color: white; padding: 6px;")
            layout.addWidget(banner)
        layout.addWidget(split, 1)
        self.setCentralWidget(central)
        self.lcd_label = QLabel("")
        self.lcd_label.setStyleSheet(f"font-family: Menlo; color: {MUTED};")
        self.statusBar().addPermanentWidget(self.lcd_label)
        # Space is the detect key: no button may take keyboard focus and swallow it.
        for button in central.findChildren(QPushButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for box in central.findChildren(QCheckBox):
            box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for area in central.findChildren(QScrollArea):
            area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._space_filter = _SpaceDetects(self)
        for box in central.findChildren(QAbstractSpinBox):
            box.installEventFilter(self._space_filter)

    def _show_decision(self, text: str, color: str, verdict: bool = True) -> None:
        """The big word of the result panel: large for a verdict, smaller when idle."""
        size = DECISION_PX if verdict else IDLE_PX
        self.decision_label.setText(text)
        self.decision_label.setStyleSheet(f"font-size: {size}px; font-weight: 700; color: {color};")

    def _clear_measures(self) -> None:
        self.height_label.setText("Height: –")
        self.color_label.setText("Colour: –")
        for label in (self.height_label, self.color_label):
            label.setStyleSheet(f"font-size: {MEASURE_PX}px;")

    def _build_setup_tab(self) -> QWidget:
        """Connections and the calibration mat: what is done in the minute before a run."""
        connections = QGroupBox("Connections")
        self.connect_camera_button = QPushButton("Connect camera")
        self.connect_camera_button.clicked.connect(lambda: self.connect_camera(None))
        self.rotate_camera_button = QPushButton("Rotate camera 90°")
        self.rotate_camera_button.setToolTip(
            "Turns the camera picture a quarter turn clockwise. The mat rectangle is "
            "cleared: it was set on the picture the other way up."
            if not self.demo_mode
            else "The SIMULATED camera is always upright."
        )
        self.rotate_camera_button.setEnabled(not self.demo_mode)
        self.rotate_camera_button.clicked.connect(self.rotate_camera)
        self.connect_arduino_button = QPushButton("Connect Arduino")
        self.connect_arduino_button.setToolTip(
            "Finds the Uno by itself. To pick a port by hand: Advanced → Arduino."
        )
        self.connect_arduino_button.clicked.connect(self.connect_arduino_auto)
        row = QHBoxLayout(connections)
        row.addWidget(self.connect_camera_button)
        row.addWidget(self.rotate_camera_button)
        row.addWidget(self.connect_arduino_button)
        row.addStretch()

        mat_box = QGroupBox("Calibration mat")
        self.find_mat_button = QPushButton("Find mat")
        self.find_mat_button.setToolTip(
            "Looks for the mat's markers in the whole picture and puts the analysed "
            "rectangle around the mat. No spear is needed."
        )
        self.find_mat_button.clicked.connect(self.find_mat)
        self.adjust_roi_button = QPushButton("Adjust rectangle…")
        self.adjust_roi_button.setToolTip(
            "Drag a new rectangle on a frozen frame. Only what is inside it is analysed; "
            "it is accepted only if the mat is found inside it."
        )
        self.adjust_roi_button.clicked.connect(self.adjust_rectangle)
        self.reset_roi_button = QPushButton("Reset rectangle")
        self.reset_roi_button.setToolTip(
            "Forget the rectangle. Until Find mat is pressed again, a detection searches "
            "the whole picture for the mat."
        )
        self.reset_roi_button.clicked.connect(self.reset_rectangle)
        buttons = QHBoxLayout()
        for button in (self.find_mat_button, self.adjust_roi_button, self.reset_roi_button):
            button.setMinimumHeight(40)
            buttons.addWidget(button)
        buttons.addStretch()
        self.mat_status = QLabel("")
        self.mat_status.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.mat_status.setWordWrap(True)
        self.roi_label = QLabel("")
        self.roi_label.setStyleSheet(f"color: {MUTED};")
        self.roi_label.setWordWrap(True)

        ms = self.settings.mat
        self.line_nudge_box = QDoubleSpinBox()
        self.line_nudge_box.setRange(-5.0, 5.0)
        self.line_nudge_box.setSingleStep(0.25)
        self.line_nudge_box.setDecimals(2)
        self.line_nudge_box.setSuffix(" mm")
        self.line_nudge_box.setToolTip(
            "Moves the 80 mm line this far down the mat (negative: up), for a mat that "
            "is not glued exactly where an 80 mm tip appears. Saved by itself."
        )
        self.magnification_box = QDoubleSpinBox()
        self.magnification_box.setRange(0.0, ms.max_magnification)
        self.magnification_box.setSingleStep(0.05)
        self.magnification_box.setDecimals(2)
        self.magnification_box.setSpecialValueText("0 (measured)")
        self.magnification_box.setToolTip(
            "Camera-to-mat distance divided by camera-to-spear distance. 0: measured from "
            f"each spear's width. Otherwise {ms.min_magnification:g} to "
            f"{ms.max_magnification:g}. Saved by itself."
        )
        for box in (self.line_nudge_box, self.magnification_box):
            box.setKeyboardTracking(False)  # a half-typed number is not a setting
            box.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToNearestValue)
            box.setMinimumWidth(130)
        self._refresh_mat_boxes()
        self.line_nudge_box.valueChanged.connect(self._line_nudge_edited)
        self.magnification_box.valueChanged.connect(self._magnification_edited)
        form = QGridLayout()
        form.addWidget(QLabel("80 mm line nudge"), 0, 0)
        form.addWidget(self.line_nudge_box, 0, 1)
        form.addWidget(QLabel("Mat magnification (0 = measure from each spear)"), 1, 0)
        form.addWidget(self.magnification_box, 1, 1)
        self.known_height_box = QDoubleSpinBox()
        self.known_height_box.setRange(50.0, 110.0)
        self.known_height_box.setSingleStep(0.5)
        self.known_height_box.setDecimals(1)
        self.known_height_box.setSuffix(" mm")
        self.known_height_box.setValue(80.0)
        self.known_height_box.setMinimumWidth(130)
        self.known_height_box.setToolTip("The true height of the spear standing on the mat.")
        self.zero_button = QPushButton("Zero on this spear")
        self.zero_button.setToolTip(
            f"Stand a spear of exactly this height on the mat, then press: {ZERO_BURSTS} "
            "bursts are measured and the 80 mm line nudge is set so that it reads its "
            "true height. Does not light the LEDs or move the arm."
        )
        self.zero_button.clicked.connect(self.zero_on_known_spear)
        form.addWidget(QLabel("Known spear height"), 2, 0)
        form.addWidget(self.known_height_box, 2, 1)
        form.addWidget(self.zero_button, 2, 2, Qt.AlignmentFlag.AlignLeft)
        form.setColumnStretch(2, 1)

        instructions = QLabel(
            "Place the mat behind the spear so that the tip of an 80 mm spear touches "
            "the line. Check it: an 80 mm spear must then read REJECT, with a red height "
            f"LED. Only black spears taller than {self.settings.decision.pass_line_mm:g} mm "
            "are picked."
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("font-size: 14px;")
        mat_layout = QVBoxLayout(mat_box)
        mat_layout.addLayout(buttons)
        mat_layout.addWidget(self.mat_status)
        mat_layout.addWidget(self.roi_label)
        mat_layout.addLayout(form)
        mat_layout.addWidget(instructions)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(connections)
        layout.addWidget(mat_box)
        layout.addStretch()
        return tab

    def _build_testing_tab(self) -> QWidget:
        self.test_button = QPushButton("DETECT ONLY  (Space)")
        self.test_button.setToolTip("Measures and lights the LEDs. The arm never moves from here.")
        self.test_button.setMinimumHeight(64)
        _paint(self.test_button, BLUE, 22)
        self.test_button.clicked.connect(lambda: self.detect(allow_pick=False))

        arm = QGroupBox("Move the motors by hand")
        arm_layout = QVBoxLayout(arm)
        self.jog_buttons: dict[str, QPushButton] = {}
        self.angle_boxes: dict[str, QSpinBox] = {}
        self.go_buttons: dict[str, QPushButton] = {}
        self.power_buttons: dict[str, QPushButton] = {}
        self.nudge_buttons: dict[tuple[str, int], QPushButton] = {}
        self.angle_labels: dict[str, QLabel] = {}
        # Two lines per motor so the whole row fits the right-hand pane:
        # name, presets, "now N°" / angle box, Power on, Go, nudges with their direction.
        for servo, title, moves in JOG_MOVES:
            frame = QFrame()
            frame.setObjectName("motor")
            frame.setStyleSheet(
                "#motor { border: 1px solid rgba(136, 136, 136, 0.35); border-radius: 8px; }"
            )
            lines = QVBoxLayout(frame)
            lines.setContentsMargins(8, 6, 8, 6)
            lines.setSpacing(4)
            line1, line2 = QHBoxLayout(), QHBoxLayout()
            name = QLabel(title)
            name.setStyleSheet("font-size: 16px; font-weight: 700;")
            name.setMinimumWidth(72)
            line1.addWidget(name)
            for field, _text in moves:
                button = QPushButton()
                button.setMinimumHeight(32)
                button.clicked.connect(lambda _=False, s=servo, f=field: self.jog(s, f))
                self.jog_buttons[field] = button
                line1.addWidget(button)
            if servo == "BUNCH":
                self.test_bunch_button = QPushButton("BUNCH")
                self.test_bunch_button.setToolTip(self._bunch_tooltip())
                _paint(self.test_bunch_button, "#6a1b9a", 15)
                self.test_bunch_button.clicked.connect(self.bunch)
                line1.addWidget(self.test_bunch_button)
            line1.addStretch()
            now = QLabel("now –")
            now.setMinimumWidth(90)
            now.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            now.setStyleSheet("font-size: 20px; font-weight: 700;")
            now.setToolTip("The absolute angle this motor was last moved to")
            self.angle_labels[servo] = now
            line1.addWidget(now)

            _rate, rest_field = SERVO_SETTINGS[servo]
            box = QSpinBox()
            box.setRange(0, SERVO_MAX_DEG)
            box.setValue(getattr(self.settings.harvest, rest_field))
            box.setSuffix("°")
            box.setMinimumHeight(32)
            # A typed angle outside the range becomes the nearest allowed one, on screen.
            box.setCorrectionMode(QSpinBox.CorrectionMode.CorrectToNearestValue)
            box.setToolTip(
                f"Any angle 0-{SERVO_MAX_DEG}. Limp motor: the angle it is sitting at, "
                "then Power on. Powered motor: where to send it, then Go."
            )
            power = QPushButton("Power on here")
            power.setMinimumHeight(32)
            power.setToolTip(
                "Powers only this motor, holding the angle in the box. It stays still if "
                "that is the angle it is sitting at; otherwise it jumps there at full speed."
            )
            power.clicked.connect(lambda _=False, s=servo, b=box: self.power_on(s, _typed(b)))
            self.power_buttons[servo] = power
            go = QPushButton("Go")
            go.setMinimumHeight(32)
            go.clicked.connect(lambda _=False, s=servo, b=box: self.move_to(s, _typed(b)))
            self.angle_boxes[servo] = box
            self.go_buttons[servo] = go
            for w in (box, power, go):
                line2.addWidget(w, 0, Qt.AlignmentFlag.AlignBottom)
            line2.addStretch()
            nudges = QGridLayout()
            nudges.setHorizontalSpacing(3)
            nudges.setVerticalSpacing(0)
            words = DIRECTIONS[servo]
            half = len(NUDGE_STEPS) // 2
            for c, (key, align) in enumerate(
                (("down", Qt.AlignmentFlag.AlignLeft), ("up", Qt.AlignmentFlag.AlignRight))
            ):
                caption = QLabel(words[key])
                caption.setStyleSheet(f"color: {MUTED}; font-size: 12px; font-weight: 600;")
                nudges.addWidget(caption, 0, c * half, 1, half, align)
            for c, delta in enumerate(NUDGE_STEPS):
                nudge = QPushButton(f"{delta:+d}°")
                nudge.setMinimumHeight(32)
                nudge.setMinimumWidth(44)
                tip = words["up_tip" if delta > 0 else "down_tip"]
                nudge.setToolTip(tip.format(n=abs(delta)) + " from where it is now")
                nudge.clicked.connect(lambda _=False, s=servo, d=delta: self.nudge(s, d))
                self.nudge_buttons[(servo, delta)] = nudge
                nudges.addWidget(nudge, 1, c)
            line2.addLayout(nudges)
            lines.addLayout(line1)
            lines.addLayout(line2)
            arm_layout.addWidget(frame)
        self._refresh_presets()
        self.limp_button = QPushButton("All motors off (limp)")
        self.limp_button.setMinimumHeight(32)
        self.limp_button.setToolTip(
            "Cuts the signal to every motor. Also switches Arm enabled off."
        )
        self.limp_button.clicked.connect(self.all_motors_off)
        note = QLabel(
            "A motor only stays still at power-on if the angle in its box is where it is "
            "sitting. The pick angles and timings: Run tab → Pick routine."
        )
        note.setStyleSheet(f"color: {MUTED};")
        note.setWordWrap(True)
        bottom = QHBoxLayout()
        bottom.addWidget(self.limp_button)
        bottom.addWidget(note, 1)
        arm_layout.addLayout(bottom)

        tools = QGroupBox("Tools")
        tools_grid = QGridLayout(tools)
        self.led_test_button = QPushButton("LED test")
        self.led_test_button.setToolTip(
            "Both LEDs red, green, blue, then off (about 0.6 s each): checks every channel."
        )
        self.led_test_button.clicked.connect(self.led_test)
        for i, (text, slot, tip) in enumerate(
            (
                (
                    "Re-analyse last burst",
                    self.reanalyze,
                    "Same frames, current parameters. No LEDs.",
                ),
                ("Save snapshot", self.save_snapshot, "One camera frame to captures/"),
                ("Save last burst", self.save_burst, "The frames of the last detection"),
                (
                    "Advanced…  (Ctrl+D)",
                    lambda: self.toggle_debug(not self._debug_visible()),
                    "Parameters, algorithm view, Arduino port, log",
                ),
            )
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            tools_grid.addWidget(button, i // 3, i % 3)
        tools_grid.addWidget(self.led_test_button, 1, 1)

        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.addWidget(self.test_button)
        layout.addWidget(arm)
        layout.addWidget(tools)
        layout.addStretch()
        # Scrolls rather than squashing the motor rows on a short screen.
        tab = QScrollArea()
        tab.setWidgetResizable(True)
        tab.setFrameShape(QFrame.Shape.NoFrame)
        tab.setWidget(inner)
        return tab

    def _build_run_tab(self) -> QWidget:
        self.start_run_button = QPushButton("Start run")
        _paint(self.start_run_button, GREEN, 18)
        self.start_run_button.clicked.connect(self.start_run)
        self.stop_run_button = QPushButton("Stop run")
        _paint(self.stop_run_button, "#455a64", 18)
        self.stop_run_button.setEnabled(False)
        self.stop_run_button.clicked.connect(self.stop_run)
        for button in (self.start_run_button, self.stop_run_button):
            button.setMinimumSize(130, 44)
        self.run_timer_label = QLabel("00:00.0")
        self.run_timer_label.setStyleSheet("font-family: Menlo; font-size: 40px; font-weight: 700;")
        run_row = QHBoxLayout()
        run_row.addWidget(self.start_run_button)
        run_row.addWidget(self.stop_run_button)
        run_row.addStretch()
        run_row.addWidget(self.run_timer_label)

        self.detect_button = QPushButton("DETECT  (Space)")
        self.detect_button.setMinimumHeight(60)
        self.detect_button.setToolTip(
            "With Arm enabled: swings the arm out of the camera's view, measures, lights "
            "the LEDs, then picks a valid spear or swings back to wait. Without it: "
            "measures and lights the LEDs only."
        )
        _paint(self.detect_button, BLUE, 24)
        # A lambda: clicked(bool) would otherwise arrive as allow_pick=False.
        self.detect_button.clicked.connect(lambda: self.detect(allow_pick=True))
        self.bunch_button = QPushButton("BUNCH")
        self.bunch_button.setMinimumSize(150, 60)
        self.bunch_button.setToolTip(self._bunch_tooltip())
        _paint(self.bunch_button, "#6a1b9a", 24)
        self.bunch_button.clicked.connect(self.bunch)
        action_row = QHBoxLayout()
        action_row.addWidget(self.detect_button, 1)
        action_row.addWidget(self.bunch_button)
        # What is missing for a full run, or Ready. A run may start anyway.
        self.ready_label = QLabel()
        self.ready_label.setWordWrap(True)
        self.ready_label.setToolTip(
            "Ready needs: a camera, the mat found inside its rectangle, the Arduino "
            "connected and Arm enabled ticked. A run can be started without them."
        )
        self.run_summary_label = QLabel("No run yet. Start run to time and save each spear.")
        self.run_summary_label.setWordWrap(True)
        self.run_summary_label.setStyleSheet(f"color: {MUTED};")
        self.run_table = QTableWidget(0, len(RUN_COLUMNS))
        self.run_table.setHorizontalHeaderLabels(RUN_COLUMNS)
        self.run_table.verticalHeader().hide()
        self.run_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.run_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        header = self.run_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for name in ("#", "Run time", "Pick"):  # short: the colour words get the room
            header.setSectionResizeMode(
                RUN_COLUMNS.index(name), QHeaderView.ResizeMode.ResizeToContents
            )
        self.run_table.setStyleSheet("font-size: 15px;")
        # The header and two rows, always.
        table_min = (
            self.run_table.horizontalHeader().sizeHint().height()
            + 2 * self.run_table.verticalHeader().defaultSectionSize()
            + 2 * self.run_table.frameWidth()
        )
        self.run_table.setMinimumHeight(table_min)

        # The pick routine: folds away so the run controls and table keep their room.
        self.routine_toggle = QPushButton()
        self.routine_toggle.setCheckable(True)
        self.routine_toggle.setStyleSheet(
            "QPushButton { text-align: left; font-size: 15px; font-weight: 700; padding: 4px; }"
        )
        self.routine_toggle.setToolTip("Show or hide the angles and timings of the pick")
        self.routine_area = QScrollArea()
        self.routine_area.setWidgetResizable(True)
        self.routine_area.setWidget(self._build_routine_editor())
        self.routine_toggle.toggled.connect(self._show_routine)

        self._routine_pane = routine = QWidget()
        routine_layout = QVBoxLayout(routine)
        routine_layout.setContentsMargins(0, 0, 0, 0)
        routine_layout.addWidget(self.routine_toggle)
        routine_layout.addWidget(self.routine_area, 1)
        # The operator can drag the divider; folded, the routine is one line.
        self.run_split = QSplitter(Qt.Orientation.Vertical)
        self.run_split.addWidget(self.run_table)
        self.run_split.addWidget(routine)
        self.run_split.setChildrenCollapsible(False)
        self.run_split.setSizes([table_min, 400])

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(6)
        layout.addWidget(self.ready_label)
        layout.addLayout(run_row)
        layout.addLayout(action_row)
        layout.addWidget(self.run_summary_label)
        layout.addWidget(self.run_split, 1)
        self.routine_toggle.setChecked(True)
        self._show_routine(True)
        return tab

    def _show_routine(self, on: bool) -> None:
        self.routine_area.setVisible(on)
        # Folded: the pane shrinks to its title, so the run table gets the room.
        self._routine_pane.setMaximumHeight(
            16777215 if on else self.routine_toggle.sizeHint().height()
        )
        arrow = "▾" if on else "▸"
        self.routine_toggle.setText(f"{arrow}  Pick routine: angles, timing, bunch")

    def _build_routine_editor(self) -> QWidget:
        """One row per move of the detect-and-pick cycle, built from harvest.ROUTINE so
        it shows exactly what the arm does. Edits apply to the next pick and are saved."""
        self.routine_boxes: dict[str, QSpinBox | QDoubleSpinBox] = {}
        self.routine_go_buttons: list[QPushButton] = []
        self._routine_refs: list[tuple[QLabel, str]] = []
        steps = QGridLayout()
        steps.setHorizontalSpacing(8)
        steps.setVerticalSpacing(2)
        for c, text in enumerate(("#", "Move", "Motor", "Angle", "")):
            head = QLabel(text)
            head.setStyleSheet(f"color: {MUTED}; font-weight: 600;")
            steps.addWidget(head, 0, c)
        for r, move in enumerate(ROUTINE, start=1):
            number = QLabel(move.number + ("." if move.number.isdigit() else ""))
            number.setStyleSheet("font-weight: 700;")
            steps.addWidget(number, r, 0)
            steps.addWidget(QLabel(move.description), r, 1)
            steps.addWidget(QLabel(MOTOR_NAMES[move.servo]), r, 2)
            if move.field in self.routine_boxes:
                # One setting used twice (the last step returns to the start pose):
                # one box, and this row says which one it follows.
                ref = QLabel()
                ref.setStyleSheet(f"color: {MUTED};")
                self._routine_refs.append((ref, move.field))
                steps.addWidget(ref, r, 3)
            else:
                steps.addWidget(self._routine_box(move.field, "°", SERVO_MAX_DEG, 0), r, 3)
            go = QPushButton("Go")
            go.setToolTip(
                f"Move the {MOTOR_NAMES[move.servo].lower()} to this angle now (it must be "
                "powered, and the arm not busy)"
            )
            go.clicked.connect(
                lambda _=False, s=move.servo, f=move.field: self.move_to(
                    s, getattr(self.settings.harvest, f)
                )
            )
            self.routine_go_buttons.append(go)
            steps.addWidget(go, r, 4)
        steps.setColumnStretch(1, 1)

        def grid_of(title: str, specs) -> QGroupBox:
            box = QGroupBox(title)
            grid = QGridLayout(box)
            grid.setHorizontalSpacing(8)
            for i, (field, label, unit, top, decimals) in enumerate(specs):
                grid.addWidget(QLabel(label), i // 3, (i % 3) * 2)
                grid.addWidget(
                    self._routine_box(field, unit, top, decimals), i // 3, (i % 3) * 2 + 1
                )
            return box

        timing = grid_of("Timing", TIMING_FIELDS)
        bunch = grid_of("Bunch (BUNCH button)", BUNCH_FIELDS)
        self.routine_boxes["bunch_step_deg"].setMinimum(1)
        self.reset_routine_button = QPushButton("Reset routine to defaults")
        self.reset_routine_button.setToolTip(
            "Every pick angle, speed, settle time and bunch setting back to the default. "
            "Asks first; saved straight away."
        )
        self.reset_routine_button.clicked.connect(self.reset_routine)
        saved = QLabel(f"Changes are saved by themselves to {SETTINGS_PATH}.")
        saved.setStyleSheet(f"color: {MUTED};")
        saved.setWordWrap(True)
        foot = QHBoxLayout()
        foot.addWidget(saved, 1)
        foot.addWidget(self.reset_routine_button)

        editor = QWidget()
        layout = QVBoxLayout(editor)
        layout.setContentsMargins(4, 2, 4, 4)
        layout.setSpacing(6)
        title = QLabel("Moves, in the order the arm does them. An edit applies to the next pick.")
        title.setStyleSheet(f"color: {MUTED};")
        layout.addWidget(title)
        layout.addLayout(steps)
        layout.addWidget(timing)
        layout.addWidget(bunch)
        layout.addLayout(foot)
        self._refresh_routine()
        return editor

    def _routine_box(self, field: str, unit: str, top: float, decimals: int) -> QWidget:
        """A number box for one HarvestSettings field; it cannot hold a value out of range."""
        if decimals:
            box = QDoubleSpinBox()
            box.setDecimals(decimals)
            box.setSingleStep(0.05 if decimals > 1 else 0.5)
        else:
            box = QSpinBox()
        box.setRange(0, top)
        box.setSuffix(unit)
        box.setValue(getattr(self.settings.harvest, field))
        box.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToNearestValue)
        box.setMinimumWidth(80)
        box.valueChanged.connect(lambda v, f=field: self._routine_edited(f, v))
        self.routine_boxes[field] = box
        return box

    def _build_debug_docks(self) -> None:
        scenes = list(mat_sim.DEMO_SCENES) if self.demo_mode else None
        self.camera_panel = CameraPanel(scenes)
        self.camera_panel.show_detection.setChecked(True)  # the main view shows it too
        self.camera_panel.index.setValue(self.settings.camera.index)
        self.camera_panel.connect_requested.connect(self.connect_camera)
        self.camera_panel.disconnect_requested.connect(self.disconnect_camera)
        self.camera_panel.load_image_requested.connect(self.load_image_dialog)
        self.camera_panel.scene_changed.connect(self._set_demo_scene)
        self.algorithm_panel = AlgorithmPanel()
        self.params_panel = ParametersPanel(self.settings)
        self.params_panel.reanalyze_requested.connect(self.reanalyze)
        self.params_panel.save_requested.connect(self.save_settings)
        self.params_panel.reset_requested.connect(self.reset_settings)
        self.params_panel.forms["Harvest (arm)"].changed.connect(self._harvest_form_edited)
        self.params_panel.forms["Mat"].changed.connect(self._mat_form_edited)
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
            ("Save last burst", self.save_burst),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        view = self.menuBar().addMenu("&View")
        self.debug_action = QAction("Advanced panels", self, checkable=True)
        self.debug_action.setShortcut(QKeySequence("Ctrl+D"))
        self.debug_action.toggled.connect(self.toggle_debug)
        view.addAction(self.debug_action)
        view.addSeparator()
        for dock in self.docks:
            view.addAction(dock.toggleViewAction())
        help_menu = self.menuBar().addMenu("&Help")
        self.help_action = QAction("Shortcuts and workflow", self)
        self.help_action.triggered.connect(self.show_help)
        help_menu.addAction(self.help_action)
        self.help_dialog: QDialog | None = None

    def show_help(self) -> None:
        """Help → Shortcuts and workflow: a small read-only window (not modal)."""
        if self.help_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Shortcuts and workflow")
            text = QLabel(HELP_HTML)
            text.setWordWrap(True)
            text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.close)
            layout = QVBoxLayout(dialog)
            layout.addWidget(text)
            layout.addWidget(buttons)
            dialog.resize(520, 420)
            self.help_dialog = dialog
        self.help_dialog.show()
        self.help_dialog.raise_()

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

    def _run(self, fn, on_done, what: str, on_fail=None) -> None:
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

        def failed(message: str) -> None:
            self._fail(what, message)
            if on_fail:
                on_fail()

        task.signals.failed.connect(lambda msg: finish(failed, msg))
        self.pool.start(task)

    def _fail(self, what: str, message: str) -> None:
        self.log(f"{what} failed: {message}", "ERROR")
        QMessageBox.warning(self, f"{what} failed", message)

    def _set_buttons_enabled(self, on: bool) -> None:
        self.detect_button.setEnabled(on)
        self.test_button.setEnabled(on)
        for b in (self.find_mat_button, self.adjust_roi_button, self.zero_button):
            b.setEnabled(on)

    def _camera_running(self) -> bool:
        return self.grabber is not None and self.grabber.running

    def _require_camera(self) -> bool:
        if self._camera_running():
            return True
        self.log("No camera running: connect one first (Setup tab).", "WARN")
        QMessageBox.information(
            self, "No camera", "Connect a camera first (Setup tab → Connect camera)."
        )
        return False

    # ---------------------------------------------------------------- camera
    def connect_camera(self, index: int | None = None) -> None:
        self.disconnect_camera()
        if self.demo_mode:
            scene = self.camera_panel.scene.currentText()
            source = GeneratedSource(lambda i: mat_sim.demo_frame(scene, i), f"SIMULATED: {scene}")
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
            self._new_picture_source(info.width, info.height)
            for w in info.warnings:
                self.log(w, "WARN")
            if info.controls:
                self.log(
                    "Driver-reported controls (not locked by this app): "
                    + ", ".join(f"{k}={v:g}" for k, v in info.controls)
                )

        self._run(grabber.start, done, "Connect camera")

    def rotate_camera(self) -> None:
        """Turn every camera frame a further quarter turn clockwise (Setup tab)."""
        if self.demo_mode or self.busy or self.picking:
            return
        camera = self.settings.camera
        camera.rotate_deg = (camera.rotate_deg + 90) % 360
        self.log(f"Camera picture rotated to {camera.rotate_deg}° clockwise.")
        if self._has_roi() or self._mat_searched:  # set on the picture the other way up
            self._mat_searched = False
            self._set_roi(None)
            self.log("Mat rectangle cleared: press Find mat again on the rotated picture.", "WARN")
        if self.grabber is not None:
            self.connect_camera(self.camera_index)  # reopen: the frame size may have changed
        else:
            self._update_status()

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
                src.set_generator(lambda i: mat_sim.demo_frame(scene, i), f"SIMULATED: {scene}")
                self.log(f"Demo scene: {scene}")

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
        self._new_picture_source(image.shape[1], image.shape[0])
        self._update_status()

    # ---------------------------------------------------------------- calibration mat
    def _has_roi(self) -> bool:
        return self.settings.mat.roi_x1 > self.settings.mat.roi_x0

    def _roi(self, width: int, height: int) -> md.Roi | None:
        """The analysed rectangle, if one is set for a picture of this size."""
        ms = self.settings.mat
        if not self._has_roi() or (ms.roi_image_width, ms.roi_image_height) != (width, height):
            return None
        return (ms.roi_x0, ms.roi_y0, ms.roi_x1, ms.roi_y1)

    def _set_roi(self, roi: md.Roi | None, width: int = 0, height: int = 0) -> None:
        """Store the rectangle with the picture size it belongs to (None: no rectangle).
        Saved shortly after, like a routine edit."""
        ms = self.settings.mat
        ms.roi_x0, ms.roi_y0, ms.roi_x1, ms.roi_y1 = (int(v) for v in roi or (0, 0, 0, 0))
        ms.roi_image_width, ms.roi_image_height = (width, height) if roi else (0, 0)
        self.mat_fit, self._mat_fit_at = None, 0.0  # the live view looks again at once
        if roi is None:
            self.reference_fit = None
        if not self.demo_mode:  # a simulated rectangle is not saved (see _settings_data)
            self._save_timer.start()
        self._update_status()

    def _new_picture_source(self, width: int, height: int) -> None:
        """A camera or image was just connected: a rectangle set on another picture
        size cannot be used on it."""
        self.mat_fit, self._mat_fit_at, self._mat_searched = None, 0.0, False
        self.reference_fit = None
        ms = self.settings.mat
        if self._has_roi() and (ms.roi_image_width, ms.roi_image_height) != (width, height):
            self.log(
                f"Mat rectangle dropped: it was set on a {ms.roi_image_width}x"
                f"{ms.roi_image_height} picture and this one is {width}x{height}. "
                "Press Find mat.",
                "WARN",
            )
            self._set_roi(None)

    def find_mat(self) -> None:
        """Setup tab → Find mat: look for the mat in the whole picture and put the
        analysed rectangle around it."""
        if not self._require_camera():
            return
        grabber, s = self.grabber, self.settings

        def work():
            images = [f.image for f in grabber.burst(3)]
            image = np.median(np.stack(images), axis=0).astype(np.uint8)  # less noise
            fit = md.find_mat(image, None, s.calibration)
            return fit, md.default_roi(fit, image.shape, s.mat.roi_margin_mm)

        def done(result) -> None:
            fit, roi = result
            self._mat_searched = True
            if fit.valid and roi is not None:
                self._set_roi(roi, fit.image_width, fit.image_height)
                self.reference_fit = fit
                self.log(
                    f"Mat found: {len(fit.marker_corners_px)}/{len(mat.MARKERS_MM)} markers, "
                    f"{fit.px_per_mat_mm:.1f} px/mm, fit RMS {fit.reprojection_rms_px:.2f} px. "
                    f"Rectangle set to x {roi[0]}-{roi[2]}, y {roi[1]}-{roi[3]}."
                )
            else:
                kept = " The rectangle is unchanged." if self._has_roi() else ""
                self.log("Mat not found: " + "; ".join(fit.problems) + "." + kept, "ERROR")
            if not self._has_roi() or fit.valid:
                self.mat_fit, self._mat_fit_at = fit, time.monotonic()  # shown at once
            for w in fit.warnings:
                self.log(w, "WARN")

        self._run(work, done, "Find mat")

    def adjust_rectangle(self) -> None:
        """Setup tab → Adjust rectangle: drag a new one on a frozen frame."""
        if self.busy or not self._require_camera():
            return
        frame = self.grabber.latest()
        if frame is None:
            return
        image, cs = frame.image.copy(), self.settings.calibration

        def problems(box: tuple[int, int, int, int]) -> list[str]:
            x, y, w, h = box
            fit = md.find_mat(image, (x, y, x + w, y + h), cs)
            return [] if fit.valid else list(fit.problems) or ["mat not found"]

        dialog = RectangleDialog(image, problems, self)
        if dialog.exec() and dialog.roi is not None:
            x, y, w, h = dialog.roi
            self._mat_searched = True
            self._set_roi((x, y, x + w, y + h), image.shape[1], image.shape[0])
            self.log(f"Rectangle set by hand to x {x}-{x + w}, y {y}-{y + h}.")

    def reset_rectangle(self) -> None:
        """Setup tab → Reset rectangle: forget it (a detection then searches everything)."""
        self._mat_searched = False
        self._set_roi(None)
        self.log("Rectangle reset: none set. Press Find mat to set it again.")

    def zero_on_known_spear(self) -> None:
        """Setup tab → Zero on this spear: set the line nudge so that the spear now on
        the mat reads the height typed next to the button."""
        if self.picking or not self._require_camera():
            return
        grabber, s, true_mm = self.grabber, self.settings, self.known_height_box.value()
        frame = grabber.latest()
        if frame is None:
            return
        roi, reference = self._roi(frame.image.shape[1], frame.image.shape[0]), self.reference_fit

        def work():
            readings = []
            for _ in range(ZERO_BURSTS):
                frames = [f.image for f in grabber.burst(max(1, s.detection.burst_frames))]
                m = analyze_on_mat(frames, s, roi, reference)
                height = m.analysis.height
                if height is None or not m.magnification:
                    return None, "; ".join(m.analysis.decision.reasons) or "no height measured"
                readings.append((height.height_mm, m.magnification))
            return readings, ""

        def done(result) -> None:
            readings, why = result
            ms = self.settings.mat
            if readings is None:
                self.log(f"Zero not done, the spear could not be measured: {why}.", "ERROR")
                return
            heights = [h for h, _ in readings]
            measured = float(np.median(heights))
            k = float(np.median([k for _, k in readings]))
            spread = max(heights) - min(heights)
            offset = md.line_offset_from_reference(measured, true_mm, k, ms.line_offset_mm)
            low, high = self.line_nudge_box.minimum(), self.line_nudge_box.maximum()
            if spread > 0.5:
                self.log(
                    f"Zero not done: the {ZERO_BURSTS} readings differ by {spread:.2f} mm "
                    "(more than 0.5 mm). Steady the spear and the light, then try again.",
                    "ERROR",
                )
            elif not low <= offset <= high:
                self.log(
                    f"Zero not done: the spear reads {measured:.2f} mm, and making it read "
                    f"{true_mm:g} mm needs a line nudge of {offset:+.2f} mm, outside "
                    f"{low:g} to {high:g} mm. Move the mat instead, or check the height typed.",
                    "ERROR",
                )
            else:
                self.log(
                    f"Zeroed on a {true_mm:g} mm spear: it read {measured:.2f} mm (spread "
                    f"{spread:.2f} mm, magnification {k:.3f}). Line nudge "
                    f"{ms.line_offset_mm:+.2f} → {offset:+.2f} mm."
                )
                self.line_nudge_box.setValue(offset)
                # The box shows two decimals; keep exactly what it shows.
                self._line_nudge_edited(self.line_nudge_box.value())

        self._run(work, done, "Zero on a known spear")

    def _refresh_mat_boxes(self) -> None:
        ms = self.settings.mat
        for box, value in (
            (self.line_nudge_box, ms.line_offset_mm),
            (self.magnification_box, ms.mat_magnification),
        ):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _line_nudge_edited(self, value: float) -> None:
        self.settings.mat.line_offset_mm = float(value)
        self.params_panel.forms["Mat"].reload(self.settings.mat)
        self._save_timer.start()

    def _magnification_edited(self, value: float) -> None:
        """0 (measure from each spear) or a real value: nothing in between."""
        ms = self.settings.mat
        if 0 < value < ms.min_magnification:
            # Stepping up from 0 lands on the smallest real value; anything else on 0.
            value = ms.min_magnification if ms.mat_magnification == 0 else 0.0
        ms.mat_magnification = float(value)
        self._refresh_mat_boxes()
        self.params_panel.forms["Mat"].reload(ms)
        self._save_timer.start()

    def _mat_form_edited(self) -> None:
        """Advanced → Parameters → Mat changed a value: the Setup tab shows it too, and
        it is saved like a Setup tab edit. The magnification is 0 or a real value."""
        ms = self.settings.mat
        if 0 < ms.mat_magnification < ms.min_magnification:
            ms.mat_magnification = 0.0
            self.params_panel.forms["Mat"].reload(ms)
        self._refresh_mat_boxes()
        self._mat_fit_at = 0.0  # the live view looks for the mat again at once
        self._save_timer.start()

    # ---------------------------------------------------------------- detection
    def _space_pressed(self) -> None:
        """Space detects. The arm may only pick when the Run tab is the one showing."""
        self.detect(allow_pick=self.tabs.currentWidget() is self.run_tab)

    def detect(self, allow_pick: bool = True) -> None:
        if self.picking or self._led_testing:
            # On screen as well as in the log: Space can be pressed with the log hidden.
            message = (
                "Detect refused: the LED test is running."
                if self._led_testing
                else "Detect refused: the arm is busy (pick, bunch or move). Wait for it, "
                "or press STOP ARM."
            )
            self.warning_label.setText(f"⚠ {message}")
            self.log(message, "WARN")
            return
        if self.busy or not self._require_camera():
            return
        grabber, s, link, stop = self.grabber, self.settings, self.link, self._arm_stop
        reference = self.reference_fit
        override = self.steady_override.isChecked()
        info = grabber.info
        roi = self._roi(info.width, info.height) if info is not None else None
        if roi is None:
            self.log(
                "No mat rectangle set: the whole picture is searched for the mat "
                "(Setup tab → Find mat).",
                "WARN",
            )
        # Only a Run-tab detection with the arm enabled moves the arm; any other
        # detection sends no servo command at all.
        move = allow_pick and self.harvest_enabled.isChecked() and link.connected
        t0 = time.perf_counter()

        def work():
            nonlocal t0
            if link.connected:
                # The last spear's verdict must not be showing while this one is measured.
                try:
                    link.set_leds("OFF", "OFF")
                except Exception as exc:  # the LEDs are only a display: still measure
                    self._log_bridge.message.emit(f"Could not switch the LEDs off: {exc}", "WARN")
            if move:
                try:
                    # Pauses wake early on STOP, and a STOP in a pause ends the cycle.
                    clear_view(link, s.harvest, sleep=stop.wait, stopped=stop.is_set)
                except Exception as exc:  # refused, stopped or timed out: do not measure
                    return _ArmFailed(f"{type(exc).__name__}: {exc}")
                if stop.is_set():  # pressed in the pause after the swing
                    return _ArmFailed("stopped by the operator: nothing was measured")
                t0 = time.perf_counter()  # timings below are for the measurement alone
            det = s.detection
            still, waited = grabber.wait_until_still(
                det.still_max_motion, det.still_timeout_s, det.still_frames
            )
            if not still:
                if not override:
                    return _NotSteady(waited)
                waited = -waited  # negative: judged although still moving
            frames = [f.image for f in grabber.burst(max(1, s.detection.burst_frames))]
            t_captured = time.perf_counter()
            m = analyze_on_mat(frames, s, roi, reference)
            return frames, m, waited, (t_captured - t0) * 1000, (time.perf_counter() - t0) * 1000

        self._arm_cycle = move
        if move:
            stop.clear()  # a STOP pressed before this cycle must not end it
            self.picking = True  # from the first swing until the arm is back at wait
            self.log("Swinging the arm out of the camera's view to measure.")
        self._show_decision("…", MUTED, verdict=False)
        self._run(work, self._show_detection, "Detect", on_fail=self._end_arm_cycle)

    def reanalyze(self) -> None:
        if not self.last_frames:
            self.log("No burst to re-analyse yet.", "WARN")
            return
        frames, s, reference = self.last_frames, self.settings, self.reference_fit
        roi = self._roi(frames[0].shape[1], frames[0].shape[0])

        def work():
            t0 = time.perf_counter()
            m = analyze_on_mat(frames, s, roi, reference)
            return frames, m, None, 0.0, (time.perf_counter() - t0) * 1000

        self.log("Re-analysing the last burst with current parameters…")
        # A re-analysis is for tuning: it must never light LEDs or move the arm.
        self._run(work, lambda r: self._show_detection(r, act=False), "Re-analyse")

    def _show_detection(self, result, act: bool = True) -> None:
        if isinstance(result, _ArmFailed):
            self._show_arm_failed(result)
            return
        if isinstance(result, _NotSteady):
            self._show_not_steady(result)
            self._end_arm_cycle()
            return
        frames, m, waited, capture_ms, total_ms = result
        a = m.analysis
        self.last_frames, self.last_analysis, self.last_mat = frames, a, m
        d = a.decision
        v = verdict(a, self.settings.decision.pass_line_mm)
        color = DECISION_COLORS[d.decision]
        self._show_decision(str(d.decision), color)
        if a.height is not None:
            limit = HARVEST_THRESHOLD_MM
            mark = (
                f"✓ taller than {limit:.0f} mm"
                if v.height_ok
                else f"✗ not taller than {limit:.0f} mm"
            )
            self.height_label.setText(
                f"Height: {a.height.height_mm:.1f} ± {a.height.uncertainty_mm:.1f} mm\n{mark}"
            )
            self.color_label.setText(_colour_text(a.color))
        else:
            self.height_label.setText("Height: –\nno spear found")
            self.color_label.setText("Colour: –")
        for label, ok in ((self.height_label, v.height_ok), (self.color_label, v.color_ok)):
            shade = "#757575" if not v.spear_found else (GREEN if ok else RED)
            label.setStyleSheet(f"font-size: {MEASURE_PX}px; color: {shade};")
        reason = d.reasons[0] if d.reasons else ""
        not_picked = v.spear_found and d.decision is not Decision.ELIGIBLE
        self.reason_label.setText(f"Not picked: {reason}" if not_picked else reason)
        warnings = list(d.warnings) + [w for w in a.color.warnings if w not in d.warnings]
        if waited is not None and waited < 0:
            warnings.insert(0, f"image never became still ({-waited:.1f} s): spear may be moving")
        self.warning_label.setText("\n".join(f"⚠ {w}" for w in warnings[:4]))

        overlay = md.draw_mat_overlay(
            frames[-1], m.fit, m, m.roi, self.settings.decision.pass_line_mm
        )
        self.algorithm_panel.show_analysis(m, overlay, self.settings.mat.spear_diameter_mm)
        timing = f"capture {capture_ms:.0f} ms, total {total_ms:.0f} ms"
        if waited is not None:
            timing = f"still-wait {abs(waited):.2f} s, " + timing
        h = f"{a.height.height_mm:.1f}±{a.height.uncertainty_mm:.1f}" if a.height else "–"
        colour = a.color.name if a.color.name else a.color.color
        self.log(f"{d.decision}: h={h} colour={a.color.color} ({colour}) — {reason} ({timing})")
        self._log_csv(a, total_ms)
        if not act:
            return
        run = self.run if self.run is not None and self.run.active else None
        if self.link.connected:
            self._report_and_pick(a, v, run)
        else:
            self._record(run, a, v, _outcome(v, d.decision))
            self._end_arm_cycle()

    def _show_not_steady(self, result: _NotSteady) -> None:
        """Nothing was judged: no LEDs, no pick, nothing recorded."""
        self._show_decision("NOT STEADY", AMBER)
        self._clear_measures()
        self.reason_label.setText("")
        self.warning_label.setText(
            f"⚠ The image was still moving after {result.waited_s:.1f} s, so nothing was "
            "judged. Press detect again, or tick Override under the camera."
        )
        self.log(f"Not steady after {result.waited_s:.1f} s: detection refused.", "WARN")

    def _report_and_pick(self, a: SpearAnalysis, v, run: RunSession | None = None) -> None:
        """LEDs first, then, if this detection swung the arm out of view: the pick when
        the decision is ELIGIBLE, else back to the wait pose. An UNKNOWN is never picked,
        whatever the LEDs (which show the best estimate) say."""
        d, link, hs, stop = a.decision, self.link, self.settings.harvest, self._arm_stop
        cycle = self._arm_cycle and self.harvest_enabled.isChecked()
        self._arm_cycle = False
        eligible = d.decision is Decision.ELIGIBLE and v.harvest
        pick = eligible and cycle
        reason = d.reasons[0] if d.reasons else str(d.decision)
        h = a.height.height_mm if a.height else None
        if not pick:
            self._record(run, a, v, _outcome(v, d.decision))

        def work():
            link.set_leds(v.top_led, v.bottom_led)
            seconds = None
            if pick:
                # The recorded pick time: the pick alone.
                seconds = run_pick(link, hs, sleep=stop.wait, stopped=stop.is_set)
            elif cycle:
                return_to_wait(link, hs, sleep=stop.wait, stopped=stop.is_set)
            link.send_result(h, d.color, d.decision, d.confidence)  # LCD report only
            return seconds

        def done(seconds) -> None:
            self.picking = False
            if seconds is not None:
                self.log(f"Pick finished in {seconds:.2f} s; arm back at the wait pose.")
                self._record(run, a, v, "harvested", seconds)
                self._ready_for_next()
            elif cycle:
                self.log(f"Not picked: {reason}. Arm back at the wait pose.")

        def failed() -> None:
            self.picking = False
            if pick:
                self._record(run, a, v, "pick failed")

        if pick:
            self.log("Black and taller than 80 mm: picking.")
        elif eligible:
            self.log("Valid spear, arm not moved (Testing detect, or the arm is not enabled).")
        elif not cycle and v.spear_found:
            self.log(f"Not picked: {reason}.")
        if not cycle:
            self.picking = False  # e.g. Arm enabled was unticked while measuring
        what = "Harvest" if pick else ("Return to wait" if cycle else "Send result")
        self._serial(work, done, what, on_fail=failed)

    def _end_arm_cycle(self) -> None:
        """Nothing will be picked: swing back to the wait pose if this detection had
        swung the arm out of view."""
        if not self._arm_cycle:
            return
        self._arm_cycle = False
        link, hs, stop = self.link, self.settings.harvest, self._arm_stop
        if not (link.connected and self.harvest_enabled.isChecked()):
            self.picking = False
            return

        def finished(*_args) -> None:
            self.picking = False

        self._serial(
            lambda: return_to_wait(link, hs, sleep=stop.wait, stopped=stop.is_set),
            finished,
            "Return to wait",
            on_fail=finished,
        )

    def _show_arm_failed(self, result: _ArmFailed) -> None:
        """The swing out of view failed or was stopped: nothing measured, nothing picked,
        and the arm is left where it is."""
        self._arm_cycle = False
        self.picking = False
        self._show_decision("NOT JUDGED", AMBER)
        self.warning_label.setText(
            "⚠ The arm did not swing out of the view, so nothing was measured or picked."
        )
        self._fail("Clear the view", result.message)

    # ---------------------------------------------------------------- runs
    def start_run(self) -> None:
        if self.run is not None and self.run.active:
            return
        tag = "sim_" if self.demo_mode else ""
        folder = LOG_DIR / "runs" / f"{tag}run_{time.strftime('%Y%m%d_%H%M%S')}"
        n = 1
        while folder.exists():  # two runs started within the same second
            n += 1
            folder = folder.with_name(f"{folder.name.split('__')[0]}__{n}")
        self.run = RunSession(folder, simulated=self.demo_mode)
        self.run.start()
        self.run_table.setRowCount(0)
        self.last_label.setText("")
        self.start_run_button.setEnabled(False)
        self.stop_run_button.setEnabled(True)
        self._update_run_summary()
        self.log(f"Run started: saving to {folder}")
        missing = self._missing_for_run()
        if missing:
            self.log("Run started with something missing: " + "; ".join(missing) + ".", "WARN")

    def stop_run(self) -> None:
        run = self.run
        if run is None or not run.active:
            return
        run.stop()
        self.start_run_button.setEnabled(True)
        self.stop_run_button.setEnabled(False)
        self.run_timer_label.setText(format_elapsed(run.elapsed_s))
        self._update_run_summary()
        self.log(
            f"Run stopped: {format_elapsed(run.elapsed_s)}, {run.harvested} harvested of "
            f"{len(run.records)} judged. Saved to {run.folder}"
        )

    def _update_run_summary(self) -> None:
        run = self.run
        if run is None:
            return
        state = "RUNNING" if run.active else "stopped, saved"
        self.run_summary_label.setText(
            f"{state} · {run.harvested} harvested / {len(run.records)} judged · {run.folder}"
        )

    def _record(
        self, run: RunSession | None, a: SpearAnalysis, v, outcome: str, pick_s: float | None = None
    ) -> None:
        """Note the outcome on screen and, when a run is going, save it to the run."""
        h = a.height
        colour = _colour_word(a.color) if h is not None else "–"
        text = f"{h.height_mm:.1f} mm, {colour}" if h is not None else "no spear"
        took = f" in {pick_s:.1f} s" if pick_s is not None else ""
        self.last_label.setText(f"Last: {text}: {outcome}{took}")
        if run is None:
            return
        rec = run.add(
            height_mm=h.height_mm if h else None,
            uncertainty_mm=h.uncertainty_mm if h else None,
            colour=str(a.color.color),
            colour_conf=a.color.confidence,
            height_ok=v.height_ok,
            color_ok=v.color_ok,
            outcome=outcome,
            pick_s=pick_s,
        )
        self._add_run_row(rec, colour)
        self._update_run_summary()

    def _add_run_row(self, rec: SpearRecord, colour: str) -> None:
        """One row of the run table. `colour` is the operator's word for the colour
        (the run files keep the raw class, e.g. NON_BLACK)."""
        row = self.run_table.rowCount()
        self.run_table.insertRow(row)
        cells = (
            str(rec.number),
            format_elapsed(rec.t_s),
            "–" if rec.height_mm is None else f"{rec.height_mm:.1f} mm",
            colour,
            rec.outcome,
            "–" if rec.pick_s is None else f"{rec.pick_s:.1f} s",
        )
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if col == RUN_COLUMNS.index("Outcome") and rec.outcome in OUTCOME_COLORS:
                item.setForeground(QColor(OUTCOME_COLORS[rec.outcome]))
                bold = QFont(item.font())
                bold.setBold(True)
                item.setFont(bold)
            self.run_table.setItem(row, col, item)
        self.run_table.scrollToBottom()

    def _ready_for_next(self) -> None:
        """A spear was collected: clear its result so the screen is ready for the next."""
        self.last_analysis = self.last_mat = None  # also removes its outline from the live view
        self._show_decision("READY", MUTED, verdict=False)
        self._clear_measures()
        self.reason_label.setText("")
        self.warning_label.setText("")

    def _toggle_harvest(self, on: bool) -> None:
        def revert() -> None:
            self.harvest_enabled.blockSignals(True)
            self.harvest_enabled.setChecked(not on)
            self.harvest_enabled.blockSignals(False)
            self._update_detect_label()

        self._update_detect_label()
        if not self.link.connected:
            if on:
                QMessageBox.information(
                    self, "Arm enabled", "Connect the Arduino first (Setup tab)."
                )
                revert()
            return
        link, hs = self.link, self.settings.harvest
        start = {"SWING": hs.swing_wait_deg, "GRIP": hs.grip_start_deg, "BUNCH": hs.bunch_rest_deg}
        if on:
            self.log(
                "Arm enabled: a limp motor jumps to the start pose (swing "
                f"{start['SWING']}, gripper {start['GRIP']}, buncher {start['BUNCH']}); a "
                "powered one stays where it is.",
                "WARN",
            )

        def power_up():
            # HOLD, not ENABLE: ENABLE would power the arm at swing 0 / gripper open.
            for servo, angle in start.items():
                if link.servo_angles[servo] is None:
                    link.hold_servo(servo, angle)

        def done(_reply) -> None:
            self.log(
                "Arm enabled: motors in the start pose." if on else "Arm disabled: motors limp."
            )

        work = power_up if on else (lambda: link.enable_actuators(False))
        self._serial(work, done, "Arm enabled", on_fail=revert)

    def jog(self, servo: str, field: str) -> None:
        """Move one servo to one of its preset positions (Testing tab)."""
        self.move_to(servo, getattr(self.settings.harvest, field))

    def _arm_refusal(self, servo: str | None = None) -> str | None:
        """Why a manual arm action cannot run now, or None if it can."""
        if not self.link.connected:
            return "Connect the Arduino first (Setup tab)."
        if self.picking:
            return "The arm is busy (pick, bunch or move): wait for it, or press STOP ARM."
        if servo is not None and self.link.servo_angles[servo] is None:
            return (
                f"The {MOTOR_NAMES[servo].lower()} is limp: power it on first (Testing tab, "
                "Power on here) or tick Arm enabled."
            )
        return None

    def _refuse(self, what: str, why: str) -> None:
        """A refused action is said out loud (status bar and log), never silently dropped."""
        self.log(f"{what} refused: {why}", "WARN")

    def power_on(self, servo: str, angle: int) -> None:
        """Power one limp motor holding `angle`, leaving the others alone (Testing tab)."""
        why = self._arm_refusal()
        if why is None and self.link.servo_angles[servo] is not None:
            why = f"the {MOTOR_NAMES[servo].lower()} is already powered: use Go to move it."
        if why is not None:
            self._refuse("Power on", why)
            return
        self.log(f"Powering {servo} at {angle}: it jumps if that is not where it sits.", "WARN")
        self._serial(
            lambda: self.link.hold_servo(servo, angle),
            lambda _reply: self.log(f"{servo} powered, holding {angle}."),
            "Power on",
        )

    def all_motors_off(self) -> None:
        """Let every motor go limp, and untick Arm enabled (Testing tab)."""
        why = self._arm_refusal()
        if why is not None:
            self._refuse("All motors off", why)
            return
        self.harvest_enabled.blockSignals(True)
        self.harvest_enabled.setChecked(False)
        self.harvest_enabled.blockSignals(False)
        self._update_detect_label()
        self._serial(
            lambda: self.link.enable_actuators(False),
            lambda _reply: self.log("All motors off: limp."),
            "Motors off",
        )

    def nudge(self, servo: str, delta: int) -> None:
        """Move one servo `delta` degrees from its last reported angle (Testing tab)."""
        why = self._arm_refusal(servo)
        if why is not None:
            self._refuse("Nudge", why)
            return
        now = self.link.servo_angles[servo]
        target = max(0, min(SERVO_MAX_DEG, now + delta))
        if target == now:
            self.log(f"{MOTOR_NAMES[servo]} is already at {now}°: the limit.", "WARN")
            return
        self.move_to(servo, target)

    def move_to(self, servo: str, angle: int) -> None:
        """Move one servo to `angle` at its configured speed (Testing tab, routine Go)."""
        why = self._arm_refusal(servo)
        if why is not None:
            self._refuse(f"Move {MOTOR_NAMES[servo].lower()}", why)
            return
        rate = getattr(self.settings.harvest, SERVO_SETTINGS[servo][0])

        def finished(*_args) -> None:
            self.picking = False

        self.picking = True
        self.log(f"Arm test: {servo} -> {angle}")
        self._serial(
            lambda: self.link.move_servo(servo, angle, rate), finished, "Arm test", on_fail=finished
        )

    def _bunch_tooltip(self) -> str:
        hs = self.settings.harvest
        return (
            f"Releases the bunch: buncher from {hs.bunch_rest_deg}° to {hs.bunch_open_deg}° "
            f"in {hs.bunch_step_deg}° steps, holds {hs.bunch_hold_s:g} s, then steps back. "
            "Needs the buncher powered. STOP ARM (Esc) aborts it."
        )

    def bunch(self) -> None:
        """Run the bunch routine on the serial worker. `picking` is held throughout so
        nothing else moves the arm; STOP ARM aborts the remaining steps."""
        why = self._arm_refusal("BUNCH")
        if why is not None:
            self._refuse("BUNCH", why)
            return
        link, hs, stop = self.link, self.settings.harvest, self._arm_stop
        stop.clear()  # a STOP pressed before this bunch must not abort it

        def work():
            # Pauses wake early on STOP, so a stop during the hold takes effect at once.
            return run_bunch(link, hs, sleep=stop.wait, stopped=stop.is_set)

        def done(seconds) -> None:
            self.picking = False
            self.log(f"BUNCH finished in {seconds:.1f} s: buncher back at rest.")

        def failed() -> None:
            self.picking = False

        self.picking = True
        self.log(
            f"BUNCH: buncher {hs.bunch_rest_deg}° → {hs.bunch_open_deg}° in "
            f"{hs.bunch_step_deg}° steps, hold {hs.bunch_hold_s:g} s, then back."
        )
        self._serial(work, done, "BUNCH", on_fail=failed)

    def led_test(self) -> None:
        """Both LEDs through red, green, blue, then off (Testing tab → Tools)."""
        if not self.link.connected:
            self._refuse("LED test", "connect the Arduino first (Setup tab).")
            return
        if self.picking or self.busy or self._led_testing:
            self._refuse("LED test", "a detection, pick or LED test is running: wait for it.")
            return
        link, sleep = self.link, self._sleep

        def finished(*_args) -> None:
            self._led_testing = False

        def done(_result) -> None:
            finished()
            self.log("LED test finished: both LEDs off.")

        self._led_testing = True
        self.log("LED test: both LEDs red, green, blue, then off.")
        self._serial(lambda: run_led_test(link, sleep), done, "LED test", on_fail=finished)

    def connect_arduino_auto(self) -> None:
        """Connect without choosing a port: the saved one, else the first likely Uno."""
        if self.link.connected:
            self.log("Arduino is already connected.")
            return
        if self.demo_mode:
            self.connect_arduino(SIMULATED_PORT)
            return
        ports = [p for p in list_ports(include_simulated=False)]
        saved = [p for p in ports if p.device == self.settings.serial.port]
        likely = saved or [p for p in ports if p.likely_arduino]
        if not likely:
            QMessageBox.information(
                self,
                "Arduino",
                "No Arduino found. Check the USB cable, and that the Arduino IDE's serial "
                "monitor is closed. To pick a port by hand: Advanced → Arduino.",
            )
            return
        self.connect_arduino(likely[0].device)

    def _update_detect_label(self) -> None:
        on = self.harvest_enabled.isChecked()
        # "&&": a single "&" would be taken as a keyboard mnemonic and not shown.
        self.detect_button.setText("DETECT && PICK  (Space)" if on else "DETECT  (Space)")
        self._update_checklist()

    def stop_arm(self) -> None:
        """Halt the three motors where they are. Works while a pick is in progress."""
        self._arm_stop.set()  # also ends a pick or a bunch in a pause between its moves
        if not self.link.connected:
            return
        self.log("STOP sent to the arm.", "WARN")
        self._serial(self.link.stop, lambda _r: None, "Stop arm", quiet=True)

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

    def _settings_data(self) -> dict:
        """The settings as saved. Demo mode saves the rectangle it started with, not
        the one set on simulated frames."""
        data = settings_to_dict(self.settings)
        if self.demo_mode:
            data["mat"].update(self._kept_roi)
        return data

    def save_settings(self) -> None:
        save_json(SETTINGS_PATH, self._settings_data())
        self.log(f"Settings saved to {SETTINGS_PATH}")

    def reset_settings(self) -> None:
        """Advanced → Parameters → Reset to defaults. The camera and serial settings are
        kept (the link holds the serial object); every editor is pointed at the new
        settings, or its edits would go to an object nothing reads any more."""
        old = self.settings
        # The mat settings are kept: they hold the rectangle and the line nudge set on
        # the Setup tab, which a parameter reset must not lose.
        self.settings = AppSettings(camera=old.camera, serial=old.serial, mat=old.mat)
        self.params_panel.reload(self.settings)
        self._refresh_routine()
        self._refresh_presets()
        self.log("Parameters and pick routine reset to defaults (not saved).")

    # ---------------------------------------------------------------- pick routine
    def _routine_edited(self, field: str, value: float) -> None:
        """A routine box changed: the very next pick uses it, and it is saved shortly."""
        hs = self.settings.harvest  # looked up now: the settings may have been reset
        setattr(hs, field, type(getattr(hs, field))(value))
        self.params_panel.forms["Harvest (arm)"].reload(hs)
        self._refresh_routine_refs()
        self._refresh_presets()
        self._save_timer.start()  # restarts: saved once the edits stop

    def _harvest_form_edited(self) -> None:
        """The Parameters panel's Harvest form changed a value: show it here too."""
        self._refresh_routine()
        self._refresh_presets()

    def _refresh_routine(self) -> None:
        hs = self.settings.harvest
        for field, box in self.routine_boxes.items():
            box.blockSignals(True)
            box.setValue(getattr(hs, field))
            box.blockSignals(False)
        self._refresh_routine_refs()

    def _refresh_routine_refs(self) -> None:
        for label, field in self._routine_refs:
            label.setText(f"same as start-pose swing ({getattr(self.settings.harvest, field)}°)")

    def _refresh_presets(self) -> None:
        """Preset buttons show the angle they go to, following live edits."""
        hs = self.settings.harvest
        for _servo, _title, moves in JOG_MOVES:
            for field, text in moves:
                self.jog_buttons[field].setText(f"{text} {getattr(hs, field)}°")
        for button in (
            getattr(self, "bunch_button", None),
            getattr(self, "test_bunch_button", None),
        ):
            if button is not None:
                button.setToolTip(self._bunch_tooltip())

    def reset_routine(self) -> None:
        answer = QMessageBox.question(
            self,
            "Reset pick routine",
            "Put every pick angle, speed, settle time and bunch setting back to its "
            "default? This is saved straight away.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        hs, defaults = self.settings.harvest, HarvestSettings()
        for f in fields(HarvestSettings):  # in place: everything holding `hs` sees it
            setattr(hs, f.name, getattr(defaults, f.name))
        self.params_panel.forms["Harvest (arm)"].reload(hs)
        self._refresh_routine()
        self._refresh_presets()
        self._autosave()
        self.log("Pick routine reset to defaults and saved.")

    def _autosave(self) -> None:
        self._save_timer.stop()
        try:
            save_json(SETTINGS_PATH, self._settings_data())
        except (OSError, StorageError) as exc:
            self.log(f"Could not save the settings: {exc}", "ERROR")
            return
        self.log(f"Pick routine and mat settings saved to {SETTINGS_PATH}")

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

        ready = self.mat_fit is not None and self.mat_fit.valid
        state = StatusState.CALIBRATED if ready else StatusState.UNCALIBRATED

        def work():
            # Open and report status in one task, so the status report cannot land
            # after (and hide the reply to) the operator's first command.
            self.link.open(port)
            return self.link.send_status(state)

        def done(reply) -> None:
            self.log(f"Arduino connected on {port}")
            self._on_reply(reply)

        self.log(f"Connecting to Arduino on {port} (the Uno resets: ~2 s)…")
        self._serial(work, done, "Connect Arduino")

    def disconnect_arduino(self) -> None:
        self.harvest_enabled.blockSignals(True)  # the firmware disables on the next HELLO
        self.harvest_enabled.setChecked(False)
        self.harvest_enabled.blockSignals(False)
        self._update_detect_label()
        self.link.close()
        self.link.port = None
        self.log("Arduino disconnected.")
        self._refresh_link()

    def _on_reply(self, reply: Reply) -> None:
        level = "INFO" if reply.kind is ReplyKind.ACK else "WARN"
        self.log(f"Arduino reply: {self.link.last_rx}", level)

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
        if self.run is not None and self.run.active:
            self.run_timer_label.setText(format_elapsed(self.run.elapsed_s))
        g = self.grabber
        if g is not None and g.error and g.error != self._reported_error:
            self._reported_error = g.error
            self.log(g.error, "ERROR")
            self._update_status()
        if g is None:
            return
        frame = g.latest()
        if frame is None:
            return
        image = frame.image
        height, width = image.shape[:2]
        roi = self._roi(width, height)
        now = time.monotonic()
        if (roi is not None or self._mat_searched) and now - self._mat_fit_at >= MAT_REFIT_S:
            # A few milliseconds, twice a second: cheap enough for the GUI thread.
            self._mat_fit_at = now
            self.mat_fit = md.find_mat(image, roi, self.settings.calibration)
            self._update_mat_status()
        image = self._live_overlay(image, roi)
        self.live_view.set_image(image)
        self._update_steadiness(frame)
        if self.docks[0].isVisible():
            self.camera_panel.view.set_image(image)
        info = g.info
        if info is not None:
            name = getattr(g.source, "name", info.name)  # demo scene may have changed
            text = f"{name} · {info.width}x{info.height} · measured {g.fps_measured:.1f} fps"
            self.live_info.setText(text)
            self.camera_panel.info.setText(text)

    def _update_steadiness(self, frame) -> None:
        """Live meter under the camera: the same score the detect gate uses."""
        prev, self._steady_prev = self._steady_prev, (frame.index, frame.image)
        if prev is None or prev[0] == frame.index or prev[1].shape != frame.image.shape:
            return
        score = motion_score(prev[1], frame.image)
        steady = score < self.settings.detection.still_max_motion
        self.steady_label.setText(
            f"● Steady ({score:.1f})" if steady else f"● Moving ({score:.1f})"
        )
        self.steady_label.setStyleSheet(
            f"font-size: 16px; font-weight: 600; color: {GREEN if steady else AMBER};"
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

        self._update_mat_status()
        connected = self.link.connected
        self.limp_button.setEnabled(connected)
        for servo, _title, moves in JOG_MOVES:  # a motor can be moved once it is powered
            angle = self.link.servo_angles[servo] if connected else None
            self.angle_labels[servo].setText("now –" if angle is None else f"now {angle}°")
            self.power_buttons[servo].setEnabled(connected and angle is None)
            self.go_buttons[servo].setEnabled(angle is not None)
            for field, _text in moves:
                self.jog_buttons[field].setEnabled(angle is not None)
            for delta in NUDGE_STEPS:
                self.nudge_buttons[(servo, delta)].setEnabled(angle is not None)
        self.connect_arduino_button.setText(
            "Arduino connected ✓" if self.link.connected else "Connect Arduino"
        )
        self.connect_camera_button.setText(
            "Reconnect camera" if g is not None and not g.error else "Connect camera"
        )
        self.rotate_camera_button.setText(
            f"Rotate camera 90°  (now {self.settings.camera.rotate_deg}°)"
        )

    def _update_mat_status(self) -> None:
        """The Mat pill, the Setup tab's tick and the mat lines of the Setup tab."""
        fit = self.mat_fit if self._camera_running() else None
        total = len(mat.MARKERS_MM)
        if fit is None:
            self._pill(self.mat_pill, "Mat: not set", GREY)
            status, shade = "✗ not looked for yet: press Find mat", MUTED
        elif fit.valid:
            n = len(fit.marker_corners_px)
            self._pill(self.mat_pill, f"Mat: found {n}/{total}", GREEN)
            status = f"✓ mat found: {n}/{total} markers, {fit.px_per_mat_mm:.1f} px/mm"
            shade = GREEN
        else:
            self._pill(self.mat_pill, "Mat: not found", RED)
            status, shade = "✗ " + (fit.problems[0] if fit.problems else "mat not found"), RED
        self.mat_status.setText(status)
        self.mat_status.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {shade};")
        ms = self.settings.mat
        self.roi_label.setText(
            f"Rectangle: x {ms.roi_x0}-{ms.roi_x1}, y {ms.roi_y0}-{ms.roi_y1} of a "
            f"{ms.roi_image_width}x{ms.roi_image_height} picture. Only this part is analysed."
            if self._has_roi()
            else "Rectangle: none. A detection searches the whole picture."
        )
        self.tabs.setTabText(0, "1  Setup ✓" if fit is not None and fit.valid else "1  Setup")
        self._update_checklist()

    def _missing_for_run(self) -> list[str]:
        """What a full run still needs, in the operator's words (empty: ready)."""
        missing = []
        camera = self._camera_running()
        if not camera:
            missing.append("No camera: nothing can be judged")
        if not self._has_roi():
            missing.append("No mat rectangle: the background is not ignored")
        elif camera and not (self.mat_fit is not None and self.mat_fit.valid):
            missing.append("Mat not found in the live picture")
        if not self.link.connected:
            missing.append("Arduino not connected: LEDs and arm will not move")
        if not self.harvest_enabled.isChecked():
            missing.append("Arm not enabled: spears will be judged but not picked")
        return missing

    def _update_checklist(self) -> None:
        """The Run tab's line: green Ready, or amber with what is missing."""
        missing = self._missing_for_run()
        if missing:
            text, color = "⚠ " + " · ".join(missing), AMBER
        else:
            text, color = "✓ Ready: camera, mat, Arduino and arm all OK", GREEN
        self.ready_label.setText(text)
        self.ready_label.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {color};")

    def _live_overlay(self, image: np.ndarray, roi: md.Roi | None) -> np.ndarray:
        """The live picture with the mat drawn on it: everything outside the rectangle
        dimmed, the rectangle, the mat's outline, the 80 mm line and the pass line, and
        the last detection's spear and tip."""
        show_mat = self.camera_panel.show_calibration.isChecked()
        size = image.shape[1::-1]
        last = self.last_mat if self.camera_panel.show_detection.isChecked() else None
        if last is not None and (last.fit.image_width, last.fit.image_height) != size:
            last = None  # measured on another picture size
        fit = last.fit if last is not None else (self.mat_fit if show_mat else None)
        if fit is not None and (fit.image_width, fit.image_height) != size:
            fit = None
        out = image
        if show_mat and roi is not None:
            x0, y0, x1, y1 = roi
            out = cv2.convertScaleAbs(image, alpha=0.45)
            out[y0:y1, x0:x1] = image[y0:y1, x0:x1]
        if fit is None:
            if show_mat and roi is not None:
                cv2.rectangle(out, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), (0, 220, 255), 2)
            return out
        return md.draw_mat_overlay(
            out,
            fit,
            last,
            roi if show_mat else None,
            self.settings.decision.pass_line_mm,
            self.settings.mat.line_offset_mm,
        )

    @staticmethod
    def _pill(label: QLabel, text: str, color: str) -> None:
        label.setText(text)
        label.setStyleSheet(PILL.format(color))

    # ---------------------------------------------------------------- shutdown
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        running = self.run is not None and self.run.active
        moving = self.picking or self._arm_cycle
        if running or moving:
            what = " and ".join(
                w
                for w, on in (("a timed run is going", running), ("the arm is moving", moving))
                if on
            )
            answer = QMessageBox.question(
                self,
                "Close the app?",
                f"{what[0].upper()}{what[1:]}. Close anyway?\n\nThe run is saved. STOP is "
                "NOT sent to the arm: press STOP ARM (Esc) first if it must halt.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self._save_timer.isActive():  # a routine edit not saved yet
            self._autosave()
        self.timer.stop()
        self.heartbeat.stop()
        self.stop_run()  # a run left going is still saved as finished
        self.link.close()
        if self.grabber is not None:
            self.grabber.stop()
        self.pool.waitForDone(3000)
        super().closeEvent(event)


class _ArmFailed:
    """The swing out of the camera's view before measuring failed or was stopped."""

    def __init__(self, message: str) -> None:
        self.message = message


class _NotSteady:
    """Result of a detection that was refused because the image kept moving."""

    def __init__(self, waited_s: float) -> None:
        self.waited_s = waited_s


def _outcome(v, decision: Decision) -> str:
    """What happened to a spear the arm did not pick."""
    if not v.spear_found:
        return "no spear"
    if decision is Decision.ELIGIBLE:
        return "valid, not picked"
    return "unsure, not picked" if decision is Decision.UNKNOWN else "rejected"


def _colour_word(colour: ColorEstimate) -> str:
    """The colour in the operator's words: black, not black (yellow), unsure."""
    if colour.color is ColorClass.BLACK:
        return "black"
    if colour.color is ColorClass.NON_BLACK:
        return "not black" + (f" ({colour.name})" if colour.name else "")
    return "unsure"


def _colour_text(colour: ColorEstimate) -> str:
    """Two lines for the result panel: what the colour is, and what that means."""
    if colour.color is ColorClass.BLACK:
        return f"Colour: {_colour_word(colour)}\n✓ black"
    if colour.color is ColorClass.NON_BLACK:
        return f"Colour: {_colour_word(colour)}\n✗ only black is picked"
    nearest = f" (nearest: {colour.name})" if colour.name else ""
    return f"Colour: {_colour_word(colour)}{nearest}\n✗ could not tell if it is black"


def load_settings() -> AppSettings:
    if SETTINGS_PATH.exists():
        try:
            return settings_from_dict(AppSettings, load_json(SETTINGS_PATH))
        except StorageError as exc:
            print(f"WARNING: ignoring settings file: {exc}")
    return AppSettings()


def run_gui(
    demo_mode: bool = False, camera_index: int | None = None, rotate_deg: int | None = None
) -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ME-320 Sensing Lab")
    settings = load_settings()
    if camera_index is not None:
        settings.camera.index = camera_index
    if rotate_deg is not None:
        settings.camera.rotate_deg = rotate_deg
    window = MainWindow(settings, demo_mode)
    window.showMaximized()
    window.connect_camera(None if demo_mode else settings.camera.index)
    port = SIMULATED_PORT if demo_mode else settings.serial.port
    if port and port in {p.device for p in list_ports()}:
        window.connect_arduino(port)
    return app.exec()
