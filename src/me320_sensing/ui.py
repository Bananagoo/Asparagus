"""ME-320 Sensing Lab main window.

Layout: the live camera on the left; on the right the last result above three tabs
(Calibration, Testing, Run). Dockable *advanced panels* (View menu, Ctrl+D) show every
intermediate result of the algorithm, the parameters, the Arduino port and the log.
Camera reading runs on the FrameGrabber thread; calibration/detection work runs on a
QThreadPool so the UI never blocks.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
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

from me320_sensing import calibration as calib
from me320_sensing import demo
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
    LOG_DIR,
    SETTINGS_PATH,
    AppSettings,
    HarvestSettings,
)
from me320_sensing.detection import (
    SpearAnalysis,
    analyze_burst,
    capture_backdrop_reference,
    draw_detection_overlay,
)
from me320_sensing.harvest import (
    ROUTINE,
    alignment,
    clear_view,
    return_to_wait,
    run_bunch,
    run_led_test,
    run_pick,
    verdict,
)
from me320_sensing.models import Decision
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
from me320_sensing.ui_widgets import ImageView, SwatchDialog

DECISION_COLORS = {
    Decision.ELIGIBLE: "#2e7d32",
    Decision.REJECT: "#c62828",
    Decision.UNKNOWN: "#ef8f00",
}
RUN_COLUMNS = ["#", "Run time", "Height", "Colour", "Outcome", "Pick"]
PILL = "padding: 4px 10px; border-radius: 10px; color: white; background: {};"
GREEN, RED, AMBER, GREY, BLUE = "#2e7d32", "#c62828", "#ef8f00", "#757575", "#1565c0"
MUTED = "#8a8a8a"  # secondary text, readable on light and dark themes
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
        self.picking = False  # the arm may be moving: other arm actions are refused
        # True while a detection owns the arm: it swung out of view to measure, and must
        # end with a pick or a return to the wait pose.
        self._arm_cycle = False
        # Set by STOP ARM: a bunch checks it between moves, as a STOP that lands during a
        # pause stops nothing on the Arduino.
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
        # Routine edits are saved by themselves, once the operator stops changing them.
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

        # A calibration is never loaded from an earlier session: the camera, lighting
        # and board placement change, so every run starts by calibrating.
        self.log("Demo mode: all frames are SIMULATED." if demo_mode else "Real camera mode.")
        self._update_status()

    # ---------------------------------------------------------------- layout
    def _build_run_view(self) -> None:
        """Top bar (status + arm safety), live camera on the left, and on the right
        the last result above three tabs: Calibration, Testing, Run."""
        # ---- top bar: always visible
        self.camera_pill, self.cal_pill, self.arduino_pill = QLabel(), QLabel(), QLabel()
        top = QHBoxLayout()
        for p in (self.camera_pill, self.cal_pill, self.arduino_pill):
            top.addWidget(p)
        top.addStretch()
        self.harvest_enabled = QCheckBox("Arm enabled")
        self.harvest_enabled.setToolTip(
            "Powers the servos: a limp motor jumps to the start pose now (swing at its "
            "wait angle, gripper closed, buncher at rest); a motor already powered stays "
            "where it is. DETECT & PICK then swings out of view, measures, and picks "
            "valid spears. Always off when the app starts."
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
        self.decision_label = QLabel("–")
        self.decision_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {MUTED};")
        self.height_label = QLabel("Height: –")
        self.color_label = QLabel("Colour: –")
        for lbl in (self.height_label, self.color_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-size: 24px;")
        self.align_label = QLabel("")
        self.align_label.setToolTip(
            "Where the spear stands against the slot the gripper closes on. It does not "
            "change the height or colour verdict."
        )
        self.reason_label = QLabel("")
        self.warning_label = QLabel("")
        self.last_label = QLabel("")
        for lbl in (self.align_label, self.reason_label, self.warning_label, self.last_label):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
        self.reason_label.setStyleSheet("font-size: 15px;")
        self.warning_label.setStyleSheet(f"color: {AMBER};")
        self.last_label.setStyleSheet(f"font-size: 15px; color: {MUTED};")
        result = QFrame()
        result.setObjectName("result")
        result.setStyleSheet(
            "#result { border: 1px solid rgba(136, 136, 136, 0.4); border-radius: 10px; }"
        )
        result_layout = QVBoxLayout(result)
        measures = QHBoxLayout()
        measures.addWidget(self.height_label)
        measures.addWidget(self.color_label)
        result_layout.addWidget(self.decision_label)
        result_layout.addLayout(measures)
        for w in (self.align_label, self.reason_label, self.warning_label, self.last_label):
            result_layout.addWidget(w)

        # ---- right, bottom: tabs
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab { font-size: 16px; padding: 8px 22px; }")
        self.calibration_tab = self._build_calibration_tab()
        self.testing_tab = self._build_testing_tab()
        self.run_tab = self._build_run_tab()
        self.tabs.addTab(self.calibration_tab, "1  Calibration")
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

    def _build_calibration_tab(self) -> QWidget:
        connections = QGroupBox("Connections")
        self.connect_camera_button = QPushButton("Connect camera")
        self.connect_camera_button.clicked.connect(lambda: self.connect_camera(None))
        self.rotate_camera_button = QPushButton("Rotate camera 90°")
        self.rotate_camera_button.setToolTip(
            "Turns the camera picture a quarter turn clockwise. The calibration is "
            "cleared: it was made on the picture the other way up."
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

        setup = QGroupBox("Calibrate (every session: nothing is remembered)")
        grid = QGridLayout(setup)
        self.step_buttons = {
            "board": QPushButton("1. Calibrate board"),
            "swatch": QPushButton("2. Sample black swatch"),
            "backdrop": QPushButton("3. Remove board, capture backdrop"),
        }
        self.step_buttons["board"].clicked.connect(self.calibrate)
        self.step_buttons["swatch"].clicked.connect(self.select_swatch)
        self.step_buttons["backdrop"].clicked.connect(self.capture_backdrop)
        self.step_labels = {k: QLabel("–") for k in self.step_buttons}
        for r, key in enumerate(self.step_buttons):
            self.step_buttons[key].setMinimumHeight(44)
            self.step_labels[key].setStyleSheet("font-size: 15px;")
            self.step_labels[key].setWordWrap(True)
            grid.addWidget(self.step_buttons[key], r, 0)
            grid.addWidget(self.step_labels[key], r, 1)
        grid.setColumnStretch(1, 1)
        self.ack_button = QPushButton("Acknowledge: same camera, new index")
        self.ack_button.clicked.connect(self.acknowledge_camera_index)
        self.ack_button.hide()
        extra = QHBoxLayout()
        extra.addWidget(self.ack_button)
        if self.demo_mode:
            quick = QPushButton("Use demo calibration")
            quick.setToolTip("Runs all three steps on SIMULATED frames")
            quick.clicked.connect(self.use_demo_calibration)
            extra.addWidget(quick)
        extra.addStretch()
        grid.addLayout(extra, 3, 0, 1, 2)

        hint = QLabel(
            "Place the board so the yellow slot lines in the camera view sit where the "
            "spear will stand. Then go to Testing."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {MUTED};")
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(connections)
        layout.addWidget(setup)
        layout.addWidget(hint)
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
            button.setMinimumSize(130, 48)
        self.run_timer_label = QLabel("00:00.0")
        self.run_timer_label.setStyleSheet("font-family: Menlo; font-size: 40px; font-weight: 700;")
        run_row = QHBoxLayout()
        run_row.addWidget(self.start_run_button)
        run_row.addWidget(self.stop_run_button)
        run_row.addStretch()
        run_row.addWidget(self.run_timer_label)

        self.detect_button = QPushButton("DETECT  (Space)")
        self.detect_button.setMinimumHeight(72)
        self.detect_button.setToolTip(
            "With Arm enabled: swings the arm out of the camera's view, measures, lights "
            "the LEDs, then picks a valid spear or swings back to wait. Without it: "
            "measures and lights the LEDs only."
        )
        _paint(self.detect_button, BLUE, 24)
        # A lambda: clicked(bool) would otherwise arrive as allow_pick=False.
        self.detect_button.clicked.connect(lambda: self.detect(allow_pick=True))
        self.bunch_button = QPushButton("BUNCH")
        self.bunch_button.setMinimumSize(150, 72)
        self.bunch_button.setToolTip(self._bunch_tooltip())
        _paint(self.bunch_button, "#6a1b9a", 24)
        self.bunch_button.clicked.connect(self.bunch)
        action_row = QHBoxLayout()
        action_row.addWidget(self.detect_button, 1)
        action_row.addWidget(self.bunch_button)
        self.run_summary_label = QLabel("No run yet. Start run to time and save each spear.")
        self.run_summary_label.setWordWrap(True)
        self.run_summary_label.setStyleSheet(f"color: {MUTED};")
        self.run_table = QTableWidget(0, len(RUN_COLUMNS))
        self.run_table.setHorizontalHeaderLabels(RUN_COLUMNS)
        self.run_table.verticalHeader().hide()
        self.run_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.run_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.run_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.run_table.setStyleSheet("font-size: 15px;")
        self.run_table.setMinimumHeight(70)  # header and a row or two, always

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
        self.run_split.setSizes([70, 400])

        tab = QWidget()
        layout = QVBoxLayout(tab)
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
        scenes = list(demo.DEMO_SCENES) if self.demo_mode else None
        self.camera_panel = CameraPanel(scenes)
        self.camera_panel.show_detection.setChecked(True)  # the main view shows it too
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
        self.params_panel.forms["Harvest (arm)"].changed.connect(self._harvest_form_edited)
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
        self.debug_action = QAction("Advanced panels", self, checkable=True)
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
        for b in self.step_buttons.values():
            b.setEnabled(on)

    def _camera_running(self) -> bool:
        return self.grabber is not None and self.grabber.running

    def _require_camera(self) -> bool:
        if self._camera_running():
            return True
        self.log("No camera running: connect one first (Calibration tab).", "WARN")
        QMessageBox.information(
            self, "No camera", "Connect a camera first (Calibration tab → Connect camera)."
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

    def rotate_camera(self) -> None:
        """Turn every camera frame a further quarter turn clockwise (Calibration tab)."""
        if self.demo_mode or self.busy or self.picking:
            return
        camera = self.settings.camera
        camera.rotate_deg = (camera.rotate_deg + 90) % 360
        self.log(f"Camera picture rotated to {camera.rotate_deg}° clockwise.")
        if self.cal is not None:  # made on the picture the other way up
            self.cal = self.cal_image = None
            self.log("Calibration cleared: calibrate again on the rotated picture.", "WARN")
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
        if (cal.image_width, cal.image_height) != image.shape[1::-1]:
            QMessageBox.information(
                self,
                "Swatch",
                f"The saved calibration is for a {cal.image_width}x{cal.image_height} image; "
                f"the camera now gives {image.shape[1]}x{image.shape[0]}. "
                "Calibrate the board first.",
            )
            return
        if cal.spec.swatch_rect_mm is not None:  # printed black square: no box to drag
            sample, problems = calib.auto_select_swatch(cal, image, self.settings.calibration)
            accepted = True
        else:
            dialog = SwatchDialog(image, lambda roi: calib.select_swatch(cal, image, roi)[1], self)
            accepted = bool(dialog.exec()) and dialog.roi is not None
            sample, problems = (
                calib.select_swatch(cal, image, dialog.roi) if accepted else (None, [])
            )
        if accepted:
            if sample is None:
                self._fail("Swatch", "; ".join(problems))
                return
            self.cal = calib.with_swatch(cal, sample)
            s = sample.stats
            self.log(f"Swatch: L* {s.lab_median[0]:.1f}, C* {s.chroma_median:.1f}, {s.pixels} px")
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
        self._update_status()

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
        grabber, s, link = self.grabber, self.settings, self.link
        override = self.steady_override.isChecked()
        cal = self.cal or calib.BoardCalibration(False, ("not calibrated",), (), 0, 0)
        index = self._cal_camera_index()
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
                    clear_view(link, s.harvest)
                except Exception as exc:  # refused, stopped or timed out: do not measure
                    return _ArmFailed(f"{type(exc).__name__}: {exc}")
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
            a = analyze_burst(frames, cal, s.detection, s.color, s.decision, index)
            return frames, a, waited, (t_captured - t0) * 1000, (time.perf_counter() - t0) * 1000

        self._arm_cycle = move
        if move:
            self.picking = True  # from the first swing until the arm is back at wait
            self.log("Swinging the arm out of the camera's view to measure.")
        self.decision_label.setText("…")
        self._run(work, self._show_detection, "Detect", on_fail=self._end_arm_cycle)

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
        frames, a, waited, capture_ms, total_ms = result
        self.last_frames, self.last_analysis = frames, a
        d = a.decision
        v = verdict(a, self.settings.decision.threshold_mm)
        color = DECISION_COLORS[d.decision]
        self.decision_label.setText(str(d.decision))
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {color};")
        if a.height is not None:
            limit = self.settings.decision.threshold_mm
            mark = f"✓ over {limit:.0f} mm" if v.height_ok else f"✗ not over {limit:.0f} mm"
            self.height_label.setText(
                f"Height: {a.height.height_mm:.1f} ± {a.height.uncertainty_mm:.1f} mm   {mark}"
            )
            self.color_label.setText(
                f"Colour: {a.color.color}  ({a.color.confidence:.2f})   "
                + ("✓ black" if v.color_ok else "✗ not black")
            )
        else:
            self.height_label.setText("Height: –   no spear found")
            self.color_label.setText("Colour: –")
        for label, ok in ((self.height_label, v.height_ok), (self.color_label, v.color_ok)):
            shade = "#757575" if not v.spear_found else (GREEN if ok else RED)
            label.setStyleSheet(f"font-size: 24px; color: {shade};")
        text, aligned = alignment(a.slot_offset_mm, self.settings.detection.slot_tolerance_mm)
        self.align_label.setText(f"Position: {text}" if text else "")
        self.align_label.setStyleSheet(
            f"font-size: 18px; font-weight: 600; color: {GREEN if aligned else AMBER};"
        )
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
        if not act:
            return
        run = self.run if self.run is not None and self.run.active else None
        if self.link.connected:
            self._report_and_pick(a, v, run)
        else:
            self._record(run, a, v, _outcome(v))
            self._end_arm_cycle()

    def _show_not_steady(self, result: _NotSteady) -> None:
        """Nothing was judged: no LEDs, no pick, nothing recorded."""
        self.decision_label.setText("NOT STEADY")
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {AMBER};")
        self.height_label.setText("Height: –")
        self.color_label.setText("Colour: –")
        for label in (self.height_label, self.color_label):
            label.setStyleSheet("font-size: 24px;")
        self.align_label.setText("")
        self.reason_label.setText("")
        self.warning_label.setText(
            f"⚠ The image was still moving after {result.waited_s:.1f} s, so nothing was "
            "judged. Press detect again, or tick Override under the camera."
        )
        self.log(f"Not steady after {result.waited_s:.1f} s: detection refused.", "WARN")

    def _report_and_pick(self, a: SpearAnalysis, v, run: RunSession | None = None) -> None:
        """LEDs first, then, if this detection swung the arm out of view: the pick when
        both are green, else back to the wait pose."""
        d, link, hs = a.decision, self.link, self.settings.harvest
        cycle = self._arm_cycle and self.harvest_enabled.isChecked()
        self._arm_cycle = False
        pick = v.harvest and cycle
        h = a.height.height_mm if a.height else None
        if not pick:
            self._record(run, a, v, _outcome(v))

        def work():
            link.set_leds(v.top_led, v.bottom_led)
            seconds = None
            if pick:
                seconds = run_pick(link, hs)  # the recorded pick time: the pick alone
            elif cycle:
                return_to_wait(link, hs)
            link.send_result(h, d.color, d.decision, d.confidence)  # LCD report only
            return seconds

        def done(seconds) -> None:
            self.picking = False
            if seconds is not None:
                self.log(f"Pick finished in {seconds:.2f} s; arm back at the wait pose.")
                self._record(run, a, v, "harvested", seconds)
                self._ready_for_next()
            elif cycle:
                self.log("Not picked: arm back at the wait pose.")

        def failed() -> None:
            self.picking = False
            if pick:
                self._record(run, a, v, "pick failed")

        if pick:
            self.log("Both LEDs green: harvesting.")
        elif v.harvest:
            self.log("Valid spear, arm not moved (Testing detect, or the arm is not enabled).")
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
        link, hs = self.link, self.settings.harvest
        if not (link.connected and self.harvest_enabled.isChecked()):
            self.picking = False
            return

        def finished(*_args) -> None:
            self.picking = False

        self._serial(lambda: return_to_wait(link, hs), finished, "Return to wait", on_fail=finished)

    def _show_arm_failed(self, result: _ArmFailed) -> None:
        """The swing out of view failed or was stopped: nothing measured, nothing picked,
        and the arm is left where it is."""
        self._arm_cycle = False
        self.picking = False
        self.decision_label.setText("NOT JUDGED")
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {AMBER};")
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
        text = f"{h.height_mm:.1f} mm, {a.color.color}" if h is not None else "no spear"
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
        self._add_run_row(rec)
        self._update_run_summary()

    def _add_run_row(self, rec: SpearRecord) -> None:
        row = self.run_table.rowCount()
        self.run_table.insertRow(row)
        cells = (
            str(rec.number),
            format_elapsed(rec.t_s),
            "–" if rec.height_mm is None else f"{rec.height_mm:.1f} mm",
            rec.colour,
            rec.outcome,
            "–" if rec.pick_s is None else f"{rec.pick_s:.1f} s",
        )
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.run_table.setItem(row, col, item)
        self.run_table.scrollToBottom()

    def _ready_for_next(self) -> None:
        """A spear was collected: clear its result so the screen is ready for the next."""
        self.last_analysis = None  # also removes its outline from the live view
        self.decision_label.setText("READY")
        self.decision_label.setStyleSheet(f"font-size: 54px; font-weight: 700; color: {MUTED};")
        self.height_label.setText("Height: –")
        self.color_label.setText("Colour: –")
        for label in (self.height_label, self.color_label):
            label.setStyleSheet("font-size: 24px;")
        self.align_label.setText("")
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
                    self, "Harvesting", "Connect the Arduino first (Calibration tab)."
                )
                revert()
            return
        link, hs = self.link, self.settings.harvest
        start = {"SWING": hs.swing_wait_deg, "GRIP": hs.grip_start_deg, "BUNCH": hs.bunch_rest_deg}
        if on:
            self.log(
                "Enabling harvesting: a limp motor jumps to the start pose (swing "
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
                "Harvesting enabled: arm in the start pose."
                if on
                else "Harvesting disabled: servos limp."
            )

        work = power_up if on else (lambda: link.enable_actuators(False))
        self._serial(work, done, "Enable harvesting", on_fail=revert)

    def jog(self, servo: str, field: str) -> None:
        """Move one servo to one of its preset positions (Testing tab)."""
        self.move_to(servo, getattr(self.settings.harvest, field))

    def _arm_refusal(self, servo: str | None = None) -> str | None:
        """Why a manual arm action cannot run now, or None if it can."""
        if not self.link.connected:
            return "Connect the Arduino first (Calibration tab)."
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
        """Let every motor go limp, and switch harvesting off (Testing tab)."""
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
            lambda _reply: self.log("All motors off: servos limp."),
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
            self._refuse("LED test", "connect the Arduino first (Calibration tab).")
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

    def stop_arm(self) -> None:
        """Halt the servos where they are. Works while a pick is in progress."""
        self._arm_stop.set()  # also ends a bunch between its moves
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

    def save_settings(self) -> None:
        save_json(SETTINGS_PATH, settings_to_dict(self.settings))
        self.log(f"Settings saved to {SETTINGS_PATH}")

    def reset_settings(self) -> None:
        """Advanced → Parameters → Reset to defaults. The camera and serial settings are
        kept (the link holds the serial object); every editor is pointed at the new
        settings, or its edits would go to an object nothing reads any more."""
        old = self.settings
        self.settings = AppSettings(camera=old.camera, serial=old.serial)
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
            save_json(SETTINGS_PATH, settings_to_dict(self.settings))
        except (OSError, StorageError) as exc:
            self.log(f"Could not save the pick routine: {exc}", "ERROR")
            return
        self.log(f"Pick routine saved to {SETTINGS_PATH}")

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

        ready = self.cal is not None and not self.cal.missing_steps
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

        ready = cal is not None and cal.valid and not problems and not cal.missing_steps
        self.tabs.setTabText(0, "1  Calibration ✓" if ready else "1  Calibration")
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


_EMPTY_CAL = calib.BoardCalibration(False, ("not calibrated",), (), 0, 0)


class _ArmFailed:
    """The swing out of the camera's view before measuring failed or was stopped."""

    def __init__(self, message: str) -> None:
        self.message = message


class _NotSteady:
    """Result of a detection that was refused because the image kept moving."""

    def __init__(self, waited_s: float) -> None:
        self.waited_s = waited_s


def _outcome(v) -> str:
    """What happened to a spear the arm did not pick."""
    if not v.spear_found:
        return "no spear"
    return "valid, not picked" if v.harvest else "rejected"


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
