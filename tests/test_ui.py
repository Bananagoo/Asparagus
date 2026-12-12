"""GUI tests: offscreen Qt, SIMULATED frames of the calibration mat, no camera. Each
test runs in a temp directory so the real settings file and logs are never read or
written."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from me320_sensing import ui  # noqa: E402
from me320_sensing.camera import CameraError, FrameGrabber  # noqa: E402
from me320_sensing.config import AppSettings  # noqa: E402
from me320_sensing.models import Decision  # noqa: E402

APP = QApplication.instance() or QApplication([])


def wait(cond, timeout=15.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Modal dialogs would block a test: record them instead.
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[1:]))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[1:]))

    def question(*a):  # e.g. "close while a run is going?": recorded, answered Yes
        shown.append(a[1:])
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    return shown


def make_window(demo=True):
    w = ui.MainWindow(AppSettings(), demo_mode=demo)
    w.show()
    return w


def connected_demo_window():
    """Demo window showing the default scene: a black 82.5 mm spear on the mat."""
    w = make_window()
    w.connect_camera(None)
    assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
    return w


def show_scene(w, name):
    """Switch the SIMULATED camera's scene and wait until its frames are arriving."""
    start = w.grabber.latest().index if w.grabber.latest() is not None else 0
    w.camera_panel.scene.setCurrentText(name)
    assert w.grabber.source.name == f"SIMULATED: {name}"
    # The frame being read during the switch may still be the old scene: wait for two.
    assert wait(lambda: w.grabber.latest() is not None and w.grabber.latest().index >= start + 2)


def find_mat(w):
    """Press Find mat and wait until the mat is found and the rectangle is set."""
    w.find_mat_button.click()
    assert wait(lambda: not w.busy and w.mat_fit is not None and w.mat_fit.valid and w._has_roi())


def mat_window(scene=None):
    """Demo window with the mat found and the rectangle set around it."""
    w = connected_demo_window()
    if scene is not None:
        show_scene(w, scene)
    find_mat(w)
    return w


def detected(w):
    """Run a detection that may not move the arm and wait for its result."""
    w.detect(allow_pick=False)
    assert wait(lambda: not w.busy and w.last_analysis is not None)
    return w.last_analysis


def test_demo_full_workflow(tmp_path):
    w = connected_demo_window()
    try:
        assert "not set" in w.mat_pill.text()
        find_mat(w)
        assert wait(lambda: "found 6/6" in w.mat_pill.text())
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert w.last_analysis.decision.decision is Decision.ELIGIBLE
        assert w.decision_label.text() == "ELIGIBLE"
        assert (tmp_path / "logs" / "detections.csv").read_text().count("\n") == 2
        assert not (tmp_path / "calibration_data").exists()  # demo never autosaves
    finally:
        w.close()


def test_reanalyze_uses_new_parameters():
    w = mat_window()
    try:
        assert detected(w).decision.decision is Decision.ELIGIBLE
        w.settings.decision.pass_line_mm = 95.0  # as if edited in the Parameters panel
        w.reanalyze()
        assert wait(lambda: not w.busy and w.decision_label.text() == "REJECT")
    finally:
        w.close()


def test_detect_with_no_mat_in_the_picture_is_unknown():
    w = connected_demo_window()
    try:
        show_scene(w, "no-mat")
        a = detected(w)
        assert a.decision.decision is Decision.UNKNOWN
        assert "calibration mat not found" in w.reason_label.text()
        assert "Height: –" in w.height_label.text()
    finally:
        w.close()


def test_detect_without_a_rectangle_searches_the_whole_picture_and_warns_in_the_log():
    w = connected_demo_window()
    try:
        assert not w._has_roi()
        a = detected(w)
        assert a.decision.decision is Decision.ELIGIBLE  # still measured
        assert w.last_mat.roi is None
        log = w.log_panel.toPlainText()
        assert "No mat rectangle set" in log and "whole picture" in log
    finally:
        w.close()


def test_detect_without_camera_warns(isolated):
    w = make_window(demo=False)
    try:
        w.detect()
        assert w.last_analysis is None
        assert isolated and "No camera" in isolated[0][0]
        assert "not connected" in w.camera_pill.text()
    finally:
        w.close()


def test_camera_open_failure_is_reported(monkeypatch, isolated):
    class Broken:
        def __init__(self, _settings):
            pass

        def open(self):
            raise CameraError("Could not open camera index 3. Privacy & Security ...")

        def read(self):
            return None

        def close(self):
            pass

    monkeypatch.setattr(ui, "OpenCVCamera", Broken)
    w = make_window(demo=False)
    try:
        w.connect_camera(3)
        assert wait(lambda: not w.busy and isolated)
        assert "Privacy & Security" in isolated[0][1]
        assert w.grabber is None
        assert "not connected" in w.camera_pill.text()
    finally:
        w.close()


def test_camera_loss_shows_lost():
    class Dying:
        reads = 0

        def open(self):
            from me320_sensing.camera import CameraInfo

            return CameraInfo("dying", 64, 48, 30.0)

        def read(self):
            import numpy as np

            self.reads += 1
            time.sleep(0.005)
            return np.zeros((48, 64, 3), np.uint8) if self.reads < 5 else None

        def close(self):
            pass

    w = make_window(demo=False)
    try:
        w.grabber = FrameGrabber(Dying())
        w.grabber.start()
        assert wait(lambda: "LOST" in w.camera_pill.text(), 5.0)
    finally:
        w.close()


def test_debug_panels_toggle_and_close_releases_camera():
    w = connected_demo_window()
    grabber = w.grabber
    assert not w._debug_visible()  # minimal run view by default
    w.toggle_debug(True)
    assert all(d.isVisible() for d in w.docks)
    w.toggle_debug(False)
    assert not w._debug_visible()
    w.close()
    assert not grabber.running


def test_arduino_receives_result_and_never_harvest():
    from me320_sensing.serial_link import SIMULATED_PORT

    w = mat_window()
    try:
        w.connect_arduino(SIMULATED_PORT)
        assert wait(lambda: w.link.connected and "SIMULATED" in w.arduino_pill.text())
        w.detect()
        assert wait(lambda: w.link.lcd is not None and "ELIGIBLE" in w.link.lcd[1])
        assert w.last_analysis.decision.decision is Decision.ELIGIBLE
        assert w.link.last_tx.startswith("RESULT,")  # ELIGIBLE sent a report, not HARVEST
        assert wait(lambda: "ELIGIBLE" in w.lcd_label.text())  # label refreshes on GUI thread
    finally:
        w.close()


def test_the_arduino_dock_has_no_stale_actuator_test():
    """The arm is driven from the Testing and Run tabs: the old HARVEST test group is gone,
    the port, Ping, LCD test and Send status are still there."""
    from PySide6.QtWidgets import QCheckBox, QGroupBox, QPushButton

    w = make_window()
    try:
        panel = w.arduino_panel
        assert not hasattr(panel, "actuators_enabled") and not hasattr(panel, "harvest")
        assert not hasattr(w, "send_harvest_test")
        assert panel.findChildren(QGroupBox) == [] and panel.findChildren(QCheckBox) == []
        texts = {b.text() for b in panel.findChildren(QPushButton)}
        assert {"Refresh", "Connect", "Disconnect", "Ping", "LCD test", "Send status"} == texts
    finally:
        w.close()


def test_arduino_unplug_shows_lost():
    from me320_sensing.serial_link import SIMULATED_PORT

    w = make_window()
    try:
        w.connect_arduino(SIMULATED_PORT)
        assert wait(lambda: w.link.connected)
        w.link._ser.close()  # writes now fail, like an unplugged cable
        w._heartbeat()
        assert wait(lambda: "LOST" in w.arduino_pill.text(), 5.0)
    finally:
        w.close()


class _Dialog:
    """Stands in for the Adjust rectangle dialog: the operator drags `box` (x, y, w, h).
    Like the real one it only offers OK when the validation finds no problem."""

    def __init__(self, box):
        self.box, self.problems, self.roi = box, None, None

    def __call__(self, _image, validate, _parent):
        self.problems = validate(self.box)
        self.roi = None if self.problems else self.box
        return self

    def exec(self):
        return self.roi is not None


def test_adjust_rectangle_accepts_a_rectangle_that_holds_the_mat(monkeypatch):
    w = mat_window()
    try:
        dialog = _Dialog((100, 200, 540, 780))
        monkeypatch.setattr(ui, "RectangleDialog", dialog)
        w.adjust_roi_button.click()
        assert dialog.problems == []
        ms = w.settings.mat
        assert (ms.roi_x0, ms.roi_y0, ms.roi_x1, ms.roi_y1) == (100, 200, 640, 980)
        assert (ms.roi_image_width, ms.roi_image_height) == (720, 1280)
        assert "x 100-640, y 200-980" in w.roi_label.text()
        assert detected(w).decision.decision is Decision.ELIGIBLE
        assert w.last_mat.roi == (100, 200, 640, 980)
    finally:
        w.close()


def test_adjust_rectangle_refuses_a_rectangle_without_the_mat(monkeypatch):
    w = mat_window()
    try:
        before = w._roi(720, 1280)
        dialog = _Dialog((0, 1000, 720, 240))  # below the mat
        monkeypatch.setattr(ui, "RectangleDialog", dialog)
        w.adjust_roi_button.click()
        assert dialog.problems and "not found" in dialog.problems[0]
        assert w._roi(720, 1280) == before  # unchanged
    finally:
        w.close()


def test_the_rectangle_dialog_offers_ok_only_when_the_mat_is_inside():
    from PySide6.QtWidgets import QDialogButtonBox

    from me320_sensing import mat_detection as md
    from me320_sensing import mat_sim
    from me320_sensing.ui_widgets import RectangleDialog

    image = mat_sim.render_scene(None)

    def validate(box):
        x, y, w, h = box
        fit = md.find_mat(image, (x, y, x + w, y + h))
        return [] if fit.valid else list(fit.problems)

    dialog = RectangleDialog(image, validate)
    try:
        ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert not ok.isEnabled() and dialog.roi is None  # nothing dragged yet
        dialog.view.roi_selected.emit((0, 1000, 720, 240))
        assert not ok.isEnabled() and dialog.roi is None
        assert "Rejected" in dialog.status.text() and "not found" in dialog.status.text()
        dialog.view.roi_selected.emit((100, 200, 540, 780))
        assert ok.isEnabled() and dialog.roi == (100, 200, 540, 780)
        assert "calibration mat" in dialog.findChildren(type(dialog.status))[0].text()
    finally:
        dialog.close()


class _SidewaysCapture:
    """Stands in for cv2.VideoCapture: 1280x720 frames, brighter towards the right."""

    def isOpened(self):  # noqa: N802 - OpenCV API name
        return True

    def set(self, _prop, _value):
        return True

    def get(self, _prop):
        return 30.0

    def read(self):
        import numpy as np

        row = np.linspace(0, 255, 1280).astype(np.uint8)
        return True, np.dstack([np.tile(row, (720, 1))] * 3)

    def release(self):
        pass


def test_rotate_button_turns_the_live_picture_and_clears_the_rectangle(monkeypatch):
    from me320_sensing import camera

    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda _index, _backend: _SidewaysCapture())
    w = make_window(demo=False)
    try:
        assert w.rotate_camera_button.isEnabled()
        w.connect_camera(0)
        assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
        assert (w.grabber.info.width, w.grabber.info.height) == (1280, 720)
        w._set_roi((300, 100, 900, 600), 1280, 720)
        assert w._roi(1280, 720) == (300, 100, 900, 600)

        w.rotate_camera_button.click()
        assert w.settings.camera.rotate_deg == 90
        assert not w._has_roi()  # it was set on the unrotated picture
        assert "rectangle cleared" in w.log_panel.toPlainText()
        assert "Rectangle: none" in w.roi_label.text()
        assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
        assert (w.grabber.info.width, w.grabber.info.height) == (720, 1280)
        assert wait(lambda: w.grabber.latest() is not None)
        image = w.grabber.latest().image
        assert image.shape == (1280, 720, 3)
        assert image[0].mean() < 5 and image[-1].mean() > 250  # right edge is now the bottom
        assert wait(lambda: "now 90°" in w.rotate_camera_button.text())

        for expected in (180, 270, 0):  # a full turn comes back to the start
            w.rotate_camera_button.click()
            assert w.settings.camera.rotate_deg == expected
            assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
        assert (w.grabber.info.width, w.grabber.info.height) == (1280, 720)
    finally:
        w.close()


def test_rotate_button_is_off_for_the_simulated_camera():
    w = harvest_window()
    try:
        assert not w.rotate_camera_button.isEnabled()
        w.rotate_camera()  # even called directly: the simulated camera is upright
        assert w.settings.camera.rotate_deg == 0
        assert w._has_roi()
    finally:
        w.close()


# ------------------------------------------------ one-click detect and harvest


def harvest_window(scene=None):
    """Demo window, mat found, with the SIMULATED Arduino connected."""
    w = mat_window(scene)
    w.connect_arduino(ui.SIMULATED_PORT)
    # Connected AND the status refresh has run: the motor buttons are only enabled by it.
    assert wait(lambda: w.link.connected and w.limp_button.isEnabled())
    return w


def firmware_of(w):
    return w.link._ser.firmware


# The detect-and-pick cycle agreed on 2026-12-12: swing out of view, measure, then
# either this pick or straight back to the wait pose.
CLEAR_VIEW = [("SWING", 0)]
PICK = [
    ("SWING", 140),
    ("GRIP", 120),
    ("SWING", 163),
    ("GRIP", 170),
    ("SWING", 100),
    ("SWING", 150),
    ("SWING", 50),
    ("GRIP", 140),
    ("SWING", 140),
]
START_POSE = {"SWING": 140, "GRIP": 170, "BUNCH": 0}


def moves_of(w):
    return [m[:2] for m in firmware_of(w).moves]


def test_an_old_board_calibration_file_is_never_loaded_or_touched(tmp_path):
    saved = tmp_path / "calibration_data" / "board_calibration.json"
    saved.parent.mkdir()
    saved.write_text("{}")  # a stale file from an earlier session
    w = make_window(demo=False)
    try:
        assert w.mat_fit is None and "not set" in w.mat_pill.text()  # nothing at start-up
        assert saved.read_text() == "{}"
    finally:
        w.close()


def test_detect_lights_leds_and_shows_height_and_colour():
    w = harvest_window()
    try:
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("G", "G"))
        assert "82.5" in w.height_label.text() and "✓ taller than 80" in w.height_label.text()
        assert "Colour: black" in w.color_label.text()
        assert firmware_of(w).moves == []  # harvesting was not enabled
    finally:
        w.close()


def test_short_spear_lights_red_and_is_not_harvested():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        show_scene(w, "black-77.5")
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("R", "G"))
        assert wait(lambda: not w.picking)
        wait(lambda: False, 0.3)
        # Out of the view to measure, then straight back to wait: the gripper never moves.
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]
        assert firmware_of(w).servo == START_POSE
    finally:
        w.close()


def test_one_click_harvests_a_valid_spear_and_returns_to_the_wait_pose():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        assert firmware_of(w).servo == START_POSE  # start pose on enabling
        w.detect()
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        assert firmware_of(w).leds == ("G", "G")
        assert moves_of(w) == CLEAR_VIEW + PICK
        assert firmware_of(w).servo == {"SWING": 140, "GRIP": 140, "BUNCH": 0}
    finally:
        w.close()


def test_clicking_the_run_tab_detect_button_harvests_a_valid_spear():
    # Regression: clicked(bool) passed checked=False into detect(allow_pick=...).
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.tabs.setCurrentWidget(w.run_tab)
        w.detect_button.click()
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        assert moves_of(w) == CLEAR_VIEW + PICK
    finally:
        w.close()


def test_reanalysing_a_burst_never_moves_the_arm():
    w = harvest_window()
    try:
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.reanalyze()
        assert wait(lambda: not w.busy)
        wait(lambda: False, 0.3)
        assert firmware_of(w).moves == []
    finally:
        w.close()


def test_harvest_cannot_be_enabled_without_an_arduino(isolated):
    w = connected_demo_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: not w.harvest_enabled.isChecked())
        assert any("Arduino" in str(args) for args in isolated)
    finally:
        w.close()


def test_pick_timings_can_be_tuned_live_from_the_parameters_panel():
    w = make_window()
    try:
        form = w.params_panel.forms["Harvest (arm)"]
        form._editors["settle_after_close_s"].setValue(2.0)
        form._editors["swing_spear_deg"].setValue(96)
        assert w.settings.harvest.settle_after_close_s == 2.0
        assert w.settings.harvest.swing_spear_deg == 96
    finally:
        w.close()


def _run_files(tmp_path):
    return sorted((tmp_path / "logs" / "runs").glob("*/run.json"))


def test_a_run_times_and_saves_a_harvested_spear_and_resets_for_the_next(tmp_path):
    import json

    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.start_run()
        assert w.run.active and not w.start_run_button.isEnabled()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        rec = w.run.records[0]
        assert rec.outcome == "harvested" and rec.colour == "BLACK"
        assert 82 < rec.height_mm < 83 and rec.pick_s is not None
        # Screen is ready for the next spear; the collected one is in the table.
        assert w.decision_label.text() == "READY"
        assert w.last_analysis is None
        assert w.run_table.rowCount() == 1
        assert "harvested" in w.last_label.text()
        w.stop_run()
        assert not w.run.active and w.start_run_button.isEnabled()
        (path,) = _run_files(tmp_path)
        data = json.loads(path.read_text())
        assert data["finished"] is True and data["harvested"] == 1
        assert data["duration_s"] > 0
    finally:
        w.close()


def test_a_rejected_spear_is_recorded_and_stays_on_screen():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        show_scene(w, "black-77.5")
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1)
        assert w.run.records[0].outcome == "rejected"
        assert w.run.records[0].height_ok is False
        assert "✗ not taller than 80" in w.height_label.text()
    finally:
        w.close()


def test_detections_outside_a_run_are_not_saved_as_a_run(tmp_path):
    w = harvest_window()
    try:
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert w.run is None and _run_files(tmp_path) == []
        assert not w.stop_run_button.isEnabled()
    finally:
        w.close()


def test_the_run_timer_counts_while_running_and_freezes_on_stop():
    w = make_window()
    try:
        w.start_run()
        assert wait(lambda: w.run_timer_label.text() not in ("00:00.0", ""), 3.0)
        w.stop_run()
        frozen = w.run_timer_label.text()
        wait(lambda: False, 0.3)
        assert w.run_timer_label.text() == frozen
    finally:
        w.close()


# ------------------------------------------------------------ main screen layout


def test_main_screen_has_three_tabs_and_an_always_on_camera_view():
    w = connected_demo_window()
    try:
        names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
        assert len(names) == 3
        assert "Setup" in names[0] and "Testing" in names[1] and "Run" in names[2]
        assert not w._debug_visible()
        assert wait(lambda: w.live_view._image is not None, 3.0)  # no debug panels needed
    finally:
        w.close()


def test_setup_tab_shows_a_tick_once_the_mat_is_found():
    w = connected_demo_window()
    try:
        assert "✓" not in w.tabs.tabText(0)
        find_mat(w)
        assert wait(lambda: "✓" in w.tabs.tabText(0))
    finally:
        w.close()


def test_testing_tab_detect_never_moves_the_arm():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.test_button.click()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("G", "G"))
        wait(lambda: False, 0.3)
        assert firmware_of(w).moves == []
        assert "82.5" in w.height_label.text()
    finally:
        w.close()


def test_arm_test_buttons_need_the_arm_enabled_and_move_one_servo():
    w = harvest_window()
    try:
        assert not w.jog_buttons["swing_spear_deg"].isEnabled()
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        assert wait(lambda: w.jog_buttons["swing_spear_deg"].isEnabled())
        w.jog_buttons["swing_spear_deg"].click()
        assert wait(
            lambda: (
                firmware_of(w).servo == {"SWING": 163, "GRIP": 170, "BUNCH": 0} and not w.picking
            )
        )
        w.jog_buttons["grip_open_deg"].click()
        assert wait(
            lambda: (
                firmware_of(w).servo == {"SWING": 163, "GRIP": 120, "BUNCH": 0} and not w.picking
            )
        )
        w.jog_buttons["grip_closed_deg"].click()
        assert wait(
            lambda: (
                firmware_of(w).servo == {"SWING": 163, "GRIP": 170, "BUNCH": 0} and not w.picking
            )
        )
    finally:
        w.close()


def test_buncher_buttons_move_only_the_buncher_at_its_own_speed():
    w = harvest_window()
    try:
        assert not w.jog_buttons["bunch_open_deg"].isEnabled()
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: w.jog_buttons["bunch_open_deg"].isEnabled())
        w.settings.harvest.bunch_ms_per_deg = 7
        w.jog_buttons["bunch_open_deg"].click()
        assert wait(
            lambda: (
                firmware_of(w).servo == {"SWING": 140, "GRIP": 170, "BUNCH": 60} and not w.picking
            )
        )
        w.jog_buttons["bunch_rest_deg"].click()
        assert wait(lambda: firmware_of(w).servo["BUNCH"] == 0 and not w.picking)
        assert firmware_of(w).moves == [("BUNCH", 60, 7), ("BUNCH", 0, 7)]
    finally:
        w.close()


def test_each_motor_can_be_sent_to_a_typed_angle():
    w = harvest_window()
    try:
        assert set(w.angle_boxes) == set(w.go_buttons) == {"SWING", "GRIP", "BUNCH"}
        assert all(b.minimum() == 0 for b in w.angle_boxes.values())  # gripper too
        assert all(b.maximum() == 180 for b in w.angle_boxes.values())
        assert not w.go_buttons["BUNCH"].isEnabled()
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: w.go_buttons["BUNCH"].isEnabled())
        for servo, angle in (("SWING", 45), ("GRIP", 120), ("BUNCH", 135)):
            w.angle_boxes[servo].setValue(angle)
            w.go_buttons[servo].click()
            assert wait(lambda s=servo, a=angle: firmware_of(w).servo[s] == a and not w.picking)
        hs = w.settings.harvest
        assert firmware_of(w).moves == [
            ("SWING", 45, hs.swing_ms_per_deg),
            ("GRIP", 120, hs.grip_ms_per_deg),
            ("BUNCH", 135, hs.bunch_ms_per_deg),
        ]
    finally:
        w.close()


def test_nudge_buttons_move_a_motor_a_few_degrees_from_where_it_is():
    w = harvest_window()
    try:
        assert set(w.nudge_buttons) == {
            (s, d) for s in ("SWING", "GRIP", "BUNCH") for d in (-10, -5, -1, 1, 5, 10)
        }
        assert not w.nudge_buttons[("BUNCH", 1)].isEnabled()
        assert w.angle_labels["BUNCH"].text() == "now –"
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: w.nudge_buttons[("BUNCH", 1)].isEnabled())
        assert w.angle_labels["BUNCH"].text() == "now 0°"
        for delta in (5, 1, 1, -5, 10, 10, -10):
            w.nudge_buttons[("BUNCH", delta)].click()
            assert wait(lambda: not w.picking)
        assert firmware_of(w).servo == {"SWING": 140, "GRIP": 170, "BUNCH": 12}
        assert [m[:2] for m in firmware_of(w).moves] == [
            ("BUNCH", 5),
            ("BUNCH", 6),
            ("BUNCH", 7),
            ("BUNCH", 2),
            ("BUNCH", 12),
            ("BUNCH", 22),
            ("BUNCH", 12),
        ]
        assert wait(lambda: w.angle_labels["BUNCH"].text() == "now 12°")
    finally:
        w.close()


def test_nudges_start_from_a_preset_and_stop_at_the_limits():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: w.nudge_buttons[("SWING", 5)].isEnabled())
        w.jog_buttons["swing_spear_deg"].click()  # 163
        assert wait(lambda: firmware_of(w).servo["SWING"] == 163 and not w.picking)
        w.nudge_buttons[("SWING", -1)].click()
        assert wait(lambda: firmware_of(w).servo["SWING"] == 162 and not w.picking)
        w.nudge_buttons[("SWING", 10)].click()
        assert wait(lambda: firmware_of(w).servo["SWING"] == 172 and not w.picking)
        w.nudge_buttons[("SWING", 10)].click()  # clamped to 180
        assert wait(lambda: firmware_of(w).servo["SWING"] == 180 and not w.picking)
        sent = len(firmware_of(w).moves)
        w.nudge_buttons[("SWING", 5)].click()  # already at the top: nothing sent
        wait(lambda: False, 0.3)
        assert len(firmware_of(w).moves) == sent
        w.move_to("GRIP", 10)  # powered up closed at 170: bring it near the bottom first
        assert wait(lambda: firmware_of(w).servo["GRIP"] == 10 and not w.picking)
        for expected in (5, 0):  # the gripper can go below 10
            w.nudge_buttons[("GRIP", -5)].click()
            assert wait(lambda e=expected: firmware_of(w).servo["GRIP"] == e and not w.picking)
        sent = len(firmware_of(w).moves)
        w.nudge_buttons[("GRIP", -5)].click()  # already at 0: nothing sent
        wait(lambda: False, 0.3)
        assert len(firmware_of(w).moves) == sent
    finally:
        w.close()


def test_one_motor_can_be_powered_where_it_sits_without_enabling_the_arm():
    w = harvest_window()
    try:
        assert set(w.power_buttons) == {"SWING", "GRIP", "BUNCH"}
        assert wait(lambda: w.power_buttons["BUNCH"].isEnabled())  # after the status refresh
        assert not w.go_buttons["BUNCH"].isEnabled()
        w.angle_boxes["BUNCH"].setValue(40)
        w.power_buttons["BUNCH"].click()
        assert wait(lambda: firmware_of(w).servo == {"SWING": None, "GRIP": None, "BUNCH": 40})
        assert wait(lambda: w.go_buttons["BUNCH"].isEnabled())
        assert firmware_of(w).moves == []  # held where it is: nothing was told to move
        assert not w.harvest_enabled.isChecked()
        assert not w.power_buttons["BUNCH"].isEnabled()
        assert w.angle_labels["BUNCH"].text() == "now 40°"
        assert w.jog_buttons["bunch_open_deg"].isEnabled()
        assert w.power_buttons["SWING"].isEnabled()  # the others are still limp
        assert not w.go_buttons["SWING"].isEnabled()
        assert not w.jog_buttons["swing_spear_deg"].isEnabled()
        assert not w.nudge_buttons[("GRIP", 1)].isEnabled()
        w.nudge_buttons[("BUNCH", 1)].click()
        assert wait(lambda: firmware_of(w).servo["BUNCH"] == 41 and not w.picking)
        w.limp_button.click()
        assert wait(lambda: firmware_of(w).servo["BUNCH"] is None)
        assert wait(lambda: w.power_buttons["BUNCH"].isEnabled())
        assert w.angle_labels["BUNCH"].text() == "now –"
    finally:
        w.close()


def test_enabling_the_arm_leaves_a_powered_motor_where_it_is():
    w = harvest_window()
    try:
        w.angle_boxes["BUNCH"].setValue(40)
        w.power_buttons["BUNCH"].click()
        assert wait(lambda: firmware_of(w).servo["BUNCH"] == 40)
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).servo == {"SWING": 140, "GRIP": 170, "BUNCH": 40})
        assert firmware_of(w).moves == []  # held, not moved: BUNCH stays at 40
        assert wait(lambda: w.go_buttons["SWING"].isEnabled())
        assert not w.power_buttons["SWING"].isEnabled()
        w.limp_button.click()
        assert wait(lambda: firmware_of(w).servo["SWING"] is None)
        assert wait(lambda: not w.harvest_enabled.isChecked())
    finally:
        w.close()


def test_motors_cannot_be_powered_without_the_arduino():
    w = connected_demo_window()
    try:
        assert not w.power_buttons["BUNCH"].isEnabled()
        assert not w.limp_button.isEnabled()
    finally:
        w.close()


def test_a_typed_angle_is_sent_as_shown_even_though_the_box_keeps_the_focus():
    """On macOS a button click leaves the focus in the box. Typing 0 for the gripper
    used to leave "0°" on screen and send nothing (it had a floor of 10 then): the
    motor was not where the screen said."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = harvest_window()
    try:
        w.show()
        box, go = w.angle_boxes["GRIP"], w.go_buttons["GRIP"]
        w.power_buttons["GRIP"].click()
        assert wait(lambda: go.isEnabled())
        w.move_to("GRIP", 150)
        assert wait(lambda: firmware_of(w).servo["GRIP"] == 150 and not w.picking)
        for typed in ("0", "180", "7"):
            box.setFocus()
            box.selectAll()
            QTest.keyClicks(box, typed)
            QTest.mouseClick(go, Qt.MouseButton.LeftButton)
            assert wait(lambda t=typed: firmware_of(w).servo["GRIP"] == int(t) and not w.picking)
            assert box.text() == f"{typed}°"
        w.limp_button.click()
        assert wait(lambda: w.power_buttons["GRIP"].isEnabled())
        box.setFocus()
        box.selectAll()
        QTest.keyClicks(box, "3")
        QTest.mouseClick(w.power_buttons["GRIP"], Qt.MouseButton.LeftButton)
        assert wait(lambda: firmware_of(w).servo["GRIP"] == 3)
        assert box.text() == "3°"
    finally:
        w.close()


def test_typed_angle_does_nothing_while_the_arm_is_disabled():
    w = harvest_window()
    try:
        w.angle_boxes["BUNCH"].setValue(90)
        w.move_to("BUNCH", 90)  # even if called directly
        wait(lambda: False, 0.3)
        assert firmware_of(w).moves == []
    finally:
        w.close()


def test_arduino_can_be_connected_from_the_main_screen():
    w = make_window()
    try:
        w.connect_arduino_button.click()
        assert wait(lambda: w.link.connected)
        # The status label is updated on the GUI thread just after the link comes up.
        assert wait(lambda: "SIMULATED" in w.arduino_pill.text(), 3.0)
    finally:
        w.close()


def test_space_bar_cannot_press_whichever_button_has_focus():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    w = make_window()
    try:
        buttons = w.centralWidget().findChildren(QPushButton)
        assert len(buttons) > 8
        assert all(b.focusPolicy() == Qt.FocusPolicy.NoFocus for b in buttons)
    finally:
        w.close()


# ------------------------------------------------------------ steadiness gate


def _never_still(w, monkeypatch):
    monkeypatch.setattr(w.grabber, "wait_until_still", lambda *a, **k: (False, 1.0))


def test_an_unsteady_camera_blocks_judging_leds_and_picking(monkeypatch):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        _never_still(w, monkeypatch)
        w.start_run()
        w.detect()
        assert wait(lambda: not w.busy and w.decision_label.text() == "NOT STEADY")
        wait(lambda: False, 0.3)
        assert w.last_analysis is None
        assert wait(lambda: not w.picking)
        assert firmware_of(w).leds == ("OFF", "OFF")
        # Nothing judged, so nothing picked: out of the view and back to wait.
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]
        assert w.run.records == []
        assert "Override" in w.warning_label.text()
    finally:
        w.close()


def test_the_override_lets_an_unsteady_camera_judge_and_pick_with_a_warning(monkeypatch):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        _never_still(w, monkeypatch)
        w.steady_override.setChecked(True)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        assert w.run.records[0].outcome == "harvested"
        assert moves_of(w) == CLEAR_VIEW + PICK
    finally:
        w.close()


def test_steadiness_is_shown_live_and_the_override_starts_off():
    w = connected_demo_window()
    try:
        assert not w.steady_override.isChecked()
        assert wait(lambda: "Steady" in w.steady_label.text(), 3.0)
    finally:
        w.close()


# ------------------------------------------------ detect-and-pick cycle (2026-12-12)


def test_ticking_arm_enabled_holds_the_start_pose_without_moving():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).servo == START_POSE)
        assert firmware_of(w).moves == []  # HOLD only: no SERVO command
        assert wait(lambda: w.link.servo_angles == START_POSE)
        w.harvest_enabled.setChecked(False)  # unticking: every motor limp, as before
        assert wait(lambda: firmware_of(w).servo == dict.fromkeys(START_POSE))
    finally:
        w.close()


def test_the_start_pose_follows_its_settings():
    w = harvest_window()
    try:
        w.settings.harvest.swing_wait_deg = 135
        w.settings.harvest.grip_start_deg = 165
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).servo == {"SWING": 135, "GRIP": 165, "BUNCH": 0})
    finally:
        w.close()


def test_the_arm_swings_out_of_view_before_the_measurement(monkeypatch):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        seen = {}
        still = w.grabber.wait_until_still

        def measuring(*args, **kwargs):
            seen["moves at measure"] = moves_of(w)
            seen["picking at measure"] = w.picking
            return still(*args, **kwargs)

        monkeypatch.setattr(w.grabber, "wait_until_still", measuring)
        show = w._show_detection

        def shown(result, act=True):
            seen.setdefault("moves at result", moves_of(w))
            show(result, act)

        monkeypatch.setattr(w, "_show_detection", shown)
        w.detect()
        assert w.picking  # set before the swing, so nothing else can move the arm
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        assert seen["moves at measure"] == CLEAR_VIEW
        assert seen["picking at measure"] is True
        assert seen["moves at result"] == CLEAR_VIEW
    finally:
        w.close()


def test_testing_moves_and_a_second_detect_are_blocked_during_the_cycle(monkeypatch):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        show_scene(w, "black-77.5")
        w.detect()
        assert w.picking
        w.move_to("BUNCH", 90)  # Testing tab: refused while the arm may move
        w.jog("GRIP", "grip_open_deg")
        assert wait(lambda: not w.picking)
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]
    finally:
        w.close()


def test_pick_angles_can_be_changed_live_for_the_next_pick():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        form = w.params_panel.forms["Harvest (arm)"]
        form._editors["swing_shake_back_deg"].setValue(155)
        form._editors["swing_rest_deg"].setValue(3)
        w.detect()
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        expected = [("SWING", 3)] + PICK
        expected[6] = ("SWING", 155)
        assert moves_of(w) == expected
    finally:
        w.close()


@pytest.mark.parametrize("how", ["detect only", "space on testing tab", "arm not enabled"])
def test_detections_that_may_not_move_the_arm_send_no_servo_command(how):
    w = harvest_window()
    try:
        if how != "arm not enabled":
            w.harvest_enabled.setChecked(True)
            assert wait(lambda: firmware_of(w).servo == START_POSE)
        if how == "detect only":
            w.test_button.click()
        elif how == "space on testing tab":
            w.tabs.setCurrentIndex(1)
            w._space_pressed()
        else:
            w.tabs.setCurrentWidget(w.run_tab)
            w.detect_button.click()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("G", "G"))
        wait(lambda: False, 0.3)
        assert firmware_of(w).moves == []
        assert not w.picking
        if how == "arm not enabled":
            assert firmware_of(w).servo == dict.fromkeys(START_POSE)  # nothing powered
    finally:
        w.close()


def test_a_stop_during_the_swing_out_of_view_means_no_measurement_and_no_pick(
    monkeypatch, isolated
):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.start_run()
        fw = firmware_of(w)
        handle = fw.handle_line

        def stopped_part_way(line):
            # What the firmware says after STOP ARM lands mid-swing.
            out = handle(line)
            if line.startswith("SERVO,"):
                name = line.split(",")[2]
                fw.servo[name] = 70
                out = [f"INFO,servo:{name},70,STOPPED" if o.endswith(",DONE") else o for o in out]
            return out

        monkeypatch.setattr(fw, "handle_line", stopped_part_way)
        measured = []
        monkeypatch.setattr(w.grabber, "wait_until_still", lambda *a, **k: measured.append(1))
        w.detect()
        assert wait(lambda: not w.picking and not w.busy)
        wait(lambda: False, 0.3)
        assert measured == []  # never measured
        assert w.last_analysis is None
        assert fw.leds == ("OFF", "OFF")
        assert moves_of(w) == CLEAR_VIEW  # nothing after the stopped swing
        assert fw.servo["SWING"] == 70  # left where it stopped
        assert w.run.records == []
        assert any("stopped" in str(args) for args in isolated)  # reported
    finally:
        w.close()


def test_a_failed_pick_is_recorded_and_nothing_more_is_sent(monkeypatch, isolated):
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w.start_run()
        fw = firmware_of(w)
        handle = fw.handle_line

        def stop_the_close(line):
            out = handle(line)
            if line.startswith("SERVO,") and line.split(",")[2:4] == ["GRIP", "170"]:
                out = [o.replace(",170,DONE", ",150,STOPPED") for o in out]
            return out

        monkeypatch.setattr(fw, "handle_line", stop_the_close)
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        assert w.run.records[0].outcome == "pick failed"
        assert moves_of(w) == CLEAR_VIEW + PICK[:4]
    finally:
        w.close()


def test_testing_tab_presets_use_the_new_angles():
    hs = AppSettings().harvest
    presets = {
        servo: [(text, getattr(hs, field)) for field, text in moves]
        for servo, _title, moves in ui.JOG_MOVES
    }
    assert presets["SWING"] == [("Rest", 0), ("Wait", 140), ("At spear", 163), ("Release", 50)]
    assert presets["GRIP"] == [("Open", 120), ("Close", 170)]
    assert presets["BUNCH"] == [("Rest", 0), ("Release bunch", 60)]  # team, 2026-12-12


# ------------------------------------------------ pick-routine editor (2026-12-12)


def arm_on(w):
    """Tick Arm enabled and wait until the laptop side has caught up too: the
    firmware is powered a moment before the link and the buttons know it."""
    w.harvest_enabled.setChecked(True)
    assert wait(lambda: w.link.servo_angles == START_POSE and w.go_buttons["BUNCH"].isEnabled())


def test_reset_to_defaults_keeps_the_harvest_form_editing_the_live_settings():
    """Bug: Reset to defaults replaced self.settings, but the Harvest (arm) form kept
    editing the old object, so later edits silently stopped affecting picks."""
    w = make_window()
    try:
        w.reset_settings()
        form = w.params_panel.forms["Harvest (arm)"]
        form._editors["swing_spear_deg"].setValue(150)
        assert w.settings.harvest.swing_spear_deg == 150
    finally:
        w.close()


def test_reset_to_defaults_keeps_the_routine_editor_on_the_live_settings():
    w = make_window()
    try:
        w.routine_boxes["swing_spear_deg"].setValue(150)
        w.reset_settings()
        assert w.routine_boxes["swing_spear_deg"].value() == 163  # shows the reset value
        w.routine_boxes["swing_spear_deg"].setValue(155)
        assert w.settings.harvest.swing_spear_deg == 155
        assert w.params_panel.forms["Harvest (arm)"]._editors["swing_spear_deg"].value() == 155
    finally:
        w.close()


def test_parameters_panel_limits_angles_and_speeds():
    w = make_window()
    try:
        editors = w.params_panel.forms["Harvest (arm)"]._editors
        assert (editors["swing_spear_deg"].minimum(), editors["swing_spear_deg"].maximum()) == (
            0,
            180,
        )
        assert (editors["grip_ms_per_deg"].minimum(), editors["grip_ms_per_deg"].maximum()) == (
            0,
            99,
        )
    finally:
        w.close()


def test_routine_editor_has_one_row_per_move_and_one_box_per_setting():
    from me320_sensing.harvest import ROUTINE

    w = make_window()
    try:
        w.tabs.setCurrentWidget(w.run_tab)
        angle_fields = [m.field for m in ROUTINE]
        assert set(angle_fields) <= set(w.routine_boxes)
        assert len(w.routine_go_buttons) == len(ROUTINE) == 12
        # Start pose swing and step 9 are one setting: one box, the other row refers to it.
        assert angle_fields.count("swing_wait_deg") == 2
        ((ref, field),) = w._routine_refs
        assert field == "swing_wait_deg" and "140°" in ref.text()
        w.routine_boxes["swing_wait_deg"].setValue(135)
        assert "135°" in ref.text()
        for field in ("swing_ms_per_deg", "settle_after_close_s", "bunch_open_deg", "bunch_hold_s"):
            assert field in w.routine_boxes
        assert w.routine_area.isVisible()  # on the Run tab, not behind Advanced
    finally:
        w.close()


def test_routine_angles_refuse_values_outside_0_to_180():
    w = make_window()
    try:
        box = w.routine_boxes["swing_shake_back_deg"]
        assert (box.minimum(), box.maximum()) == (0, 180)
        box.setValue(250)
        assert box.value() == 180 and w.settings.harvest.swing_shake_back_deg == 180
        box.setValue(-5)
        assert box.value() == 0 and w.settings.harvest.swing_shake_back_deg == 0
    finally:
        w.close()


def test_a_routine_edit_applies_to_the_next_pick_and_is_saved(tmp_path):
    import json

    w = harvest_window()
    try:
        arm_on(w)
        w.routine_boxes["swing_shake_back_deg"].setValue(155)
        w.routine_boxes["swing_ms_per_deg"].setValue(6)
        # The Parameters form shows the same value.
        form = w.params_panel.forms["Harvest (arm)"]
        assert form._editors["swing_shake_back_deg"].value() == 155
        w.detect()
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        expected = CLEAR_VIEW + PICK
        expected[6] = ("SWING", 155)
        assert moves_of(w) == expected
        assert firmware_of(w).moves[6][2] == 6
        path = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: path.exists(), 3.0)
        saved = json.loads(path.read_text())["harvest"]
        assert saved["swing_shake_back_deg"] == 155 and saved["swing_ms_per_deg"] == 6
    finally:
        w.close()


def test_routine_go_moves_one_motor_now_and_is_refused_when_limp():
    from me320_sensing.harvest import ROUTINE

    w = harvest_window()
    try:
        row = [m.field for m in ROUTINE].index("swing_spear_deg")
        w.routine_go_buttons[row].click()  # limp: refused, with a message
        wait(lambda: False, 0.2)
        assert firmware_of(w).moves == []
        assert "limp" in w.statusBar().currentMessage()
        arm_on(w)
        w.routine_boxes["swing_spear_deg"].setValue(158)
        w.routine_go_buttons[row].click()
        assert wait(lambda: firmware_of(w).servo["SWING"] == 158 and not w.picking)
        assert moves_of(w) == [("SWING", 158)]
    finally:
        w.close()


@pytest.mark.parametrize("confirm", [True, False])
def test_reset_routine_asks_first(monkeypatch, tmp_path, confirm):
    import json

    asked = []

    def question(*args):
        asked.append(args[1:])
        return QMessageBox.StandardButton.Yes if confirm else QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", question)
    w = make_window()
    try:
        w.routine_boxes["grip_closed_deg"].setValue(160)
        w.routine_boxes["bunch_hold_s"].setValue(5.0)
        w.reset_routine_button.click()
        assert len(asked) == 1
        hs = w.settings.harvest
        if confirm:
            assert (hs.grip_closed_deg, hs.bunch_hold_s) == (170, 3.0)
            assert w.routine_boxes["grip_closed_deg"].value() == 170
            saved = json.loads((tmp_path / "calibration_data" / "settings.json").read_text())
            assert saved["harvest"]["grip_closed_deg"] == 170
        else:
            assert (hs.grip_closed_deg, hs.bunch_hold_s) == (160, 5.0)
    finally:
        w.close()


def test_run_tab_keeps_its_controls_when_the_routine_is_shown():
    w = make_window()
    try:
        w.tabs.setCurrentWidget(w.run_tab)
        wait(lambda: False, 0.1)
        for widget in (
            w.detect_button,
            w.bunch_button,
            w.run_timer_label,
            w.start_run_button,
            w.stop_run_button,
        ):
            assert widget.isVisible() and widget.height() >= widget.minimumSizeHint().height()
        assert w.run_table.isVisible() and w.run_table.height() >= 70  # header and a row
        assert not w.run_table.visibleRegion().isEmpty()
        w.routine_toggle.click()  # folds away
        assert not w.routine_area.isVisible()
    finally:
        w.close()


# ------------------------------------------------ bunch routine (team, 2026-12-12)


def _quick_bunch(w, pause=0.0, hold=0.0):
    w.settings.harvest.bunch_step_pause_s = pause
    w.settings.harvest.bunch_hold_s = hold


def test_bunch_button_steps_the_buncher_open_and_back():
    w = harvest_window()
    try:
        arm_on(w)
        _quick_bunch(w)
        w.bunch_button.click()
        assert w.picking
        assert wait(lambda: not w.picking)
        rate = w.settings.harvest.bunch_ms_per_deg
        up, down = [10, 20, 30, 40, 50, 60], [50, 40, 30, 20, 10, 0]
        assert firmware_of(w).moves == [("BUNCH", a, rate) for a in up + down]
        assert firmware_of(w).servo == {"SWING": 140, "GRIP": 170, "BUNCH": 0}
    finally:
        w.close()


def test_bunch_waits_the_configured_pauses(monkeypatch):
    from me320_sensing import harvest

    w = harvest_window()
    try:
        arm_on(w)
        pauses = []
        real = harvest.run_bunch
        monkeypatch.setattr(
            ui,
            "run_bunch",
            lambda link, hs, sleep, stopped: real(link, hs, pauses.append, None, stopped),
        )
        w.test_bunch_button.click()  # the Testing tab's button does the same
        assert wait(lambda: not w.picking)
        assert pauses == [0.2] * 6 + [3.0] + [0.2] * 6
    finally:
        w.close()


def test_bunch_is_refused_while_the_buncher_is_limp():
    w = harvest_window()
    try:
        w.bunch_button.click()
        wait(lambda: False, 0.2)
        assert firmware_of(w).moves == [] and not w.picking
        assert "BUNCH refused" in w.statusBar().currentMessage()
        assert "limp" in w.statusBar().currentMessage()
    finally:
        w.close()


def test_a_detect_and_a_manual_move_are_refused_while_bunching():
    w = harvest_window()
    try:
        arm_on(w)
        _quick_bunch(w, pause=0.05, hold=0.3)
        w.bunch()
        assert w.picking
        w.tabs.setCurrentWidget(w.run_tab)
        w.detect_button.click()
        assert "busy" in w.warning_label.text()  # on screen, not only in the log
        assert w.last_analysis is None and not w.busy
        w.move_to("SWING", 100)
        assert "busy" in w.statusBar().currentMessage()
        assert wait(lambda: not w.picking)
        assert {m[0] for m in firmware_of(w).moves} == {"BUNCH"}
    finally:
        w.close()


def test_stop_arm_aborts_the_bunch(isolated):
    w = harvest_window()
    try:
        arm_on(w)
        _quick_bunch(w, pause=0.1, hold=3.0)
        w.bunch()
        assert wait(lambda: len(firmware_of(w).moves) >= 2)
        w.stop_button.click()
        assert wait(lambda: not w.picking, 2.0)  # not after the 3 s hold
        sent = len(firmware_of(w).moves)
        wait(lambda: False, 0.4)
        assert len(firmware_of(w).moves) == sent < 12  # nothing more after the stop
        assert any("stopped" in str(args) for args in isolated)
        # A later bunch is not aborted by that old STOP.
        _quick_bunch(w)
        w.move_to("BUNCH", 0)
        assert wait(lambda: not w.picking)
        before = len(firmware_of(w).moves)
        w.bunch()
        assert wait(lambda: not w.picking)
        assert len(firmware_of(w).moves) == before + 12
    finally:
        w.close()


# ------------------------------------------------ Testing tab: directions and refusals


def test_nudges_say_which_way_each_motor_goes():
    from PySide6.QtWidgets import QLabel

    w = make_window()
    try:
        texts = {label.text() for label in w.testing_tab.findChildren(QLabel)}
        for servo in ("SWING", "GRIP", "BUNCH"):
            assert {ui.DIRECTIONS[servo]["down"], ui.DIRECTIONS[servo]["up"]} <= texts
        assert w.nudge_buttons[("GRIP", 5)].toolTip().startswith("Close the gripper by 5°")
        assert w.nudge_buttons[("GRIP", -10)].toolTip().startswith("Open the gripper by 10°")
        assert "towards the spear" in w.nudge_buttons[("SWING", 1)].toolTip()
        assert "releasing the bunch" in w.nudge_buttons[("BUNCH", 10)].toolTip()
    finally:
        w.close()


def test_preset_buttons_show_their_angle_and_follow_edits():
    w = make_window()
    try:
        texts = [w.jog_buttons[f].text() for _s, _t, moves in ui.JOG_MOVES for f, _ in moves]
        assert texts == [
            "Rest 0°",
            "Wait 140°",
            "At spear 163°",
            "Release 50°",
            "Open 120°",
            "Close 170°",
            "Rest 0°",
            "Release bunch 60°",
        ]
        w.routine_boxes["swing_spear_deg"].setValue(160)
        assert w.jog_buttons["swing_spear_deg"].text() == "At spear 160°"
        w.params_panel.forms["Harvest (arm)"]._editors["grip_open_deg"].setValue(115)
        assert w.jog_buttons["grip_open_deg"].text() == "Open 115°"
        assert w.routine_boxes["grip_open_deg"].value() == 115
    finally:
        w.close()


def test_testing_tab_buttons_are_not_truncated():
    from PySide6.QtWidgets import QPushButton

    w = make_window()
    try:
        w.tabs.setCurrentWidget(w.testing_tab)
        wait(lambda: False, 0.1)
        for button in w.testing_tab.findChildren(QPushButton):
            if button.isVisible():
                assert button.width() >= button.fontMetrics().horizontalAdvance(button.text())
    finally:
        w.close()


def test_a_testing_move_while_the_arm_is_busy_says_so(monkeypatch):
    w = harvest_window()
    try:
        arm_on(w)
        w.picking = True  # as during a pick
        w.nudge_buttons[("SWING", 5)].click()
        assert "busy" in w.statusBar().currentMessage()
        assert "busy" in w.log_panel.toPlainText().splitlines()[-1]
        w.picking = False
        wait(lambda: False, 0.2)
        assert firmware_of(w).moves == []
    finally:
        w.close()


def test_a_manual_nudge_works_during_a_timed_run():
    w = harvest_window()
    try:
        arm_on(w)
        w.start_run()
        w.tabs.setCurrentWidget(w.testing_tab)
        w.nudge_buttons[("GRIP", -5)].click()
        assert wait(lambda: firmware_of(w).servo["GRIP"] == 165 and not w.picking)
        assert w.run.active and w.stop_run_button.isEnabled()
    finally:
        w.close()


# ------------------------------------------------ LEDs


def _leds_sent(monkeypatch, w):
    fw = firmware_of(w)
    sent = []
    handle = fw.handle_line

    def recording(line):
        if line.startswith("LEDS,"):
            sent.append(line.split(",", 2)[2])
        return handle(line)

    monkeypatch.setattr(fw, "handle_line", recording)
    return sent


def test_led_test_cycles_red_green_blue_then_off(monkeypatch):
    w = harvest_window()
    try:
        sent = _leds_sent(monkeypatch, w)
        pauses = []
        w._sleep = pauses.append
        w.led_test_button.click()
        assert wait(lambda: not w._led_testing)
        assert sent == ["R,R", "G,G", "B,B", "OFF,OFF"]
        assert pauses == [0.6, 0.6, 0.6]
    finally:
        w.close()


def test_led_test_is_refused_without_the_arduino_or_while_the_arm_is_busy():
    w = make_window()
    try:
        w.led_test()
        assert "LED test refused" in w.statusBar().currentMessage()
    finally:
        w.close()
    w = harvest_window()
    try:
        w.picking = True
        w.led_test()
        assert "LED test refused" in w.statusBar().currentMessage()
        assert not w._led_testing
    finally:
        w.picking = False
        w.close()


def test_leds_go_off_while_a_new_spear_is_measured(monkeypatch):
    w = harvest_window()
    try:
        w.test_button.click()
        assert wait(lambda: not w.busy and firmware_of(w).leds == ("G", "G"))
        sent = _leds_sent(monkeypatch, w)
        seen = []
        still = w.grabber.wait_until_still

        def measuring(*args, **kwargs):
            seen.append(firmware_of(w).leds)
            return still(*args, **kwargs)

        monkeypatch.setattr(w.grabber, "wait_until_still", measuring)
        w.test_button.click()
        assert wait(lambda: not w.busy and sent == ["OFF,OFF", "G,G"])
        assert seen == [("OFF", "OFF")]  # the old verdict was not showing while measuring
    finally:
        w.close()


# ------------------------------------------------ top bar and Run tab


def test_escape_sends_stop():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = harvest_window()
    try:
        assert "all three motors" in w.stop_button.toolTip()
        w.activateWindow()
        wait(lambda: False, 0.1)
        QTest.keyClick(w, Qt.Key.Key_Escape)
        assert wait(lambda: w.link.last_tx.startswith("STOP,"), 3.0)
    finally:
        w.close()


def test_detect_button_says_whether_it_picks():
    w = harvest_window()
    try:
        assert w.detect_button.text() == "DETECT  (Space)"
        assert "out of the camera's view" in w.detect_button.toolTip()
        w.harvest_enabled.setChecked(True)
        assert w.detect_button.text().replace("&&", "&") == "DETECT & PICK  (Space)"
    finally:
        w.close()


# ------------------------------------------------ calibration mat (2026-12-12)


def test_the_scene_picker_lists_the_mat_scenes_and_starts_on_a_pickable_spear():
    from me320_sensing import mat_sim

    w = connected_demo_window()
    try:
        names = [w.camera_panel.scene.itemText(i) for i in range(w.camera_panel.scene.count())]
        assert names == list(mat_sim.DEMO_SCENES)
        for name in ("black-80", "black-77.5", "yellow-90", "pink-90", "empty-mat", "no-mat"):
            assert name in names
        assert w.camera_panel.scene.currentText() == "black-82.5"
        assert w.grabber.info.simulated and "SIMULATED" in w.camera_pill.text()
        assert (w.grabber.info.width, w.grabber.info.height) == (720, 1280)
    finally:
        w.close()


def test_demo_frames_are_stamped_and_differ_a_little_from_frame_to_frame():
    import numpy as np

    from me320_sensing import mat_sim

    a, b = mat_sim.demo_frame("black-82.5", 0), mat_sim.demo_frame("black-82.5", 1)
    assert a.shape == (1280, 720, 3) and a.dtype == np.uint8
    diff = np.abs(a[:1200].astype(int) - b[:1200].astype(int))
    assert 0 < diff.mean() < 4  # sensor noise, not a different picture
    plain = mat_sim.render_scene(82.5, "black", seed=0)
    assert np.array_equal(a[:1200], plain[:1200])  # the picture itself is untouched
    band = a[1245:1275]
    assert (band.max(axis=2) < 10).mean() > 0.5  # the stamp's black band...
    assert (band[..., 2] > 200).any()  # ...with bright writing on it
    assert np.array_equal(a[1240:], b[1240:])  # the stamp carries no noise


def test_find_mat_sets_the_rectangle_around_the_mat_and_reports_it():
    w = connected_demo_window()
    try:
        assert "not looked for" in w.mat_status.text()
        assert "Rectangle: none" in w.roi_label.text()
        find_mat(w)
        assert wait(lambda: w.mat_status.text() == "✓ mat found: 6/6 markers, 5.6 px/mm")
        ms = w.settings.mat
        roi = (ms.roi_x0, ms.roi_y0, ms.roi_x1, ms.roi_y1)
        outline = w.mat_fit.outline_px
        assert roi[0] < outline[:, 0].min() and outline[:, 0].max() < roi[2]
        assert roi[1] < outline[:, 1].min() and outline[:, 1].max() < roi[3]
        assert roi[2] - roi[0] < 0.8 * 720  # around the mat, not the whole picture
        assert (ms.roi_image_width, ms.roi_image_height) == (720, 1280)
        assert "Mat found: 6/6 markers" in w.log_panel.toPlainText()
    finally:
        w.close()


def test_find_mat_says_why_when_there_is_no_mat():
    w = connected_demo_window()
    try:
        show_scene(w, "no-mat")
        w.find_mat_button.click()
        assert wait(lambda: not w.busy and w.mat_fit is not None)
        assert not w.mat_fit.valid and not w._has_roi()
        assert w.mat_status.text().startswith("✗ calibration mat not found: 0 of its 6 markers")
        assert w.mat_pill.text() == "Mat: not found"
        assert "✓" not in w.tabs.tabText(0)
        assert "Mat not found" in w.log_panel.toPlainText()
    finally:
        w.close()


def test_the_mat_pill_follows_the_live_picture():
    w = connected_demo_window()
    try:
        assert w.mat_pill.text() == "Mat: not set"
        find_mat(w)
        assert wait(lambda: w.mat_pill.text() == "Mat: found 6/6")
        show_scene(w, "no-mat")  # the mat is taken away: noticed without pressing anything
        assert wait(lambda: w.mat_pill.text() == "Mat: not found", 5.0)
        assert "✓" not in w.tabs.tabText(0)
        show_scene(w, "black-80")
        assert wait(lambda: w.mat_pill.text() == "Mat: found 6/6", 5.0)
        w.disconnect_camera()
        assert w.mat_pill.text() == "Mat: not set"
    finally:
        w.close()


def test_reset_rectangle_forgets_it():
    w = mat_window()
    try:
        w.reset_roi_button.click()
        assert not w._has_roi() and w._roi(720, 1280) is None
        assert "Rectangle: none" in w.roi_label.text()
        assert w.mat_pill.text() == "Mat: not set"
        assert detected(w).decision.decision is Decision.ELIGIBLE  # whole picture
        assert w.last_mat.roi is None
    finally:
        w.close()


def _photo(tmp_path, name="mat.png", size=None, **scene):
    """A SIMULATED picture saved to disk, to load as a real camera picture would be."""
    import cv2

    from me320_sensing import mat_sim

    frame = mat_sim.render_scene(scene.pop("height_mm", 82.5), scene.pop("colour", "black"))
    if size is not None:
        frame = cv2.resize(frame, size)
    path = tmp_path / name
    cv2.imwrite(str(path), frame)
    return str(path)


def _photo_window(path, settings=None):
    w = ui.MainWindow(settings or AppSettings(), demo_mode=False)
    w.show()
    w.load_image(path)
    assert wait(lambda: w.grabber is not None and w.grabber.latest() is not None)
    return w


def test_the_rectangle_survives_a_restart_with_the_same_picture_size(tmp_path):
    import json

    path = _photo(tmp_path)
    w = _photo_window(path)
    try:
        find_mat(w)
        roi = w._roi(720, 1280)
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)  # saved by itself
        data = json.loads(saved.read_text())["mat"]
        assert (data["roi_x0"], data["roi_y0"], data["roi_x1"], data["roi_y1"]) == roi
        assert (data["roi_image_width"], data["roi_image_height"]) == (720, 1280)
    finally:
        w.close()
    w = _photo_window(path, ui.load_settings())  # the next session
    try:
        assert w._roi(720, 1280) == roi
        assert wait(lambda: w.mat_pill.text() == "Mat: found 6/6", 5.0)  # without Find mat
        assert detected(w).decision.decision is Decision.ELIGIBLE
        assert w.last_mat.roi == roi
    finally:
        w.close()


def test_the_rectangle_is_dropped_when_the_picture_size_changes(tmp_path):
    w = _photo_window(_photo(tmp_path))
    try:
        find_mat(w)
        w.load_image(_photo(tmp_path, "small.png", size=(540, 960)))
        assert not w._has_roi()
        assert "Mat rectangle dropped" in w.log_panel.toPlainText()
        assert w.mat_pill.text() == "Mat: not set"
    finally:
        w.close()


def test_a_loaded_picture_is_measured_on_the_mat(tmp_path):
    w = _photo_window(_photo(tmp_path, height_mm=90.0, colour="green"))
    try:
        find_mat(w)
        a = detected(w)
        assert a.decision.decision is Decision.REJECT
        assert 89 < a.height.height_mm < 91
        assert "not black (green)" in w.color_label.text()
    finally:
        w.close()


def test_a_simulated_rectangle_is_not_saved_over_the_real_one(tmp_path):
    import json

    real = AppSettings()
    ms = real.mat
    ms.roi_x0, ms.roi_y0, ms.roi_x1, ms.roi_y1 = 10, 20, 300, 400
    ms.roi_image_width, ms.roi_image_height = 720, 1280  # as set on the real camera
    w = ui.MainWindow(real, demo_mode=True)
    w.show()
    try:
        assert not w._has_roi()  # the real rectangle is not used on simulated frames
        w.connect_camera(None)
        assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
        find_mat(w)
        w.line_nudge_box.setValue(1.0)  # this one is a real setting: saved
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)
        data = json.loads(saved.read_text())["mat"]
        assert data["line_offset_mm"] == 1.0
        assert (data["roi_x0"], data["roi_y0"], data["roi_x1"], data["roi_y1"]) == (
            10,
            20,
            300,
            400,
        )
    finally:
        w.close()


def _decoy_frame():
    """The default scene with a second copy of mat marker 20 below the mat."""
    import numpy as np

    from me320_sensing import mat_detection as md
    from me320_sensing import mat_sim

    frame = mat_sim.render_scene(82.5, "black")
    quad = md.find_mat(frame).marker_corners_px[20]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int) - 6
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 6
    patch = frame[y0:y1, x0:x1].copy()
    frame[1000 : 1000 + patch.shape[0], 420 : 420 + patch.shape[1]] = patch
    return frame


def test_a_detection_ignores_a_decoy_outside_the_rectangle():
    w = mat_window()
    try:
        decoy = _decoy_frame()
        start = w.grabber.latest().index
        w.grabber.source.set_generator(lambda _i: decoy.copy(), "SIMULATED: decoy")
        assert wait(lambda: w.grabber.latest().index >= start + 2)
        a = detected(w)
        assert a.decision.decision is Decision.ELIGIBLE and 82 < a.height.height_mm < 83
        w.reset_roi_button.click()  # without the rectangle the decoy spoils the fit
        w.last_analysis = None
        a = detected(w)
        assert a.decision.decision is Decision.UNKNOWN
        assert "seen more than once" in w.reason_label.text()
    finally:
        w.close()


def test_the_line_nudge_changes_the_reported_height_and_is_saved(tmp_path):
    import json

    w = mat_window()
    try:
        box = w.line_nudge_box
        assert (box.minimum(), box.maximum(), box.singleStep()) == (-5.0, 5.0, 0.25)
        before = detected(w).height.height_mm
        box.setValue(2.5)  # the line 2.5 mat mm lower: 2.5 / 1.25 = 2 spear mm taller
        assert w.settings.mat.line_offset_mm == 2.5
        w.last_analysis = None
        after = detected(w).height.height_mm
        assert after - before == pytest.approx(2.0, abs=0.1)
        assert "84.5" in w.height_label.text()
        box.setValue(-3.75)  # 3 spear mm shorter than at first: 79.5, under the line
        w.last_analysis = None
        assert detected(w).decision.decision is Decision.REJECT
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)
        assert json.loads(saved.read_text())["mat"]["line_offset_mm"] == -3.75
        box.setValue(9.0)
        assert box.value() == 5.0 and w.settings.mat.line_offset_mm == 5.0  # clamped
    finally:
        w.close()


def test_mat_magnification_is_zero_or_a_real_value_and_is_used(tmp_path):
    import json

    w = mat_window()
    try:
        box = w.magnification_box
        assert box.value() == 0.0 and (box.minimum(), box.maximum()) == (0.0, 2.2)
        box.stepUp()  # from "measured" straight to the smallest real value
        assert box.value() == 0.9 and w.settings.mat.mat_magnification == 0.9
        box.setValue(0.4)  # nothing between 0 and 0.9
        assert box.value() == 0.0 and w.settings.mat.mat_magnification == 0.0
        box.setValue(1.25)
        assert w.settings.mat.mat_magnification == 1.25
        detected(w)
        assert w.last_mat.magnification == 1.25  # the fixed value, not the measured one
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)
        assert json.loads(saved.read_text())["mat"]["mat_magnification"] == 1.25
    finally:
        w.close()


def test_resetting_the_parameters_keeps_the_mat_settings():
    w = mat_window()
    try:
        w.line_nudge_box.setValue(1.5)
        roi = w._roi(720, 1280)
        w.reset_settings()
        assert w.settings.mat.line_offset_mm == 1.5 and w._roi(720, 1280) == roi
        w.line_nudge_box.setValue(2.0)  # the box still edits the live settings
        assert w.settings.mat.line_offset_mm == 2.0
    finally:
        w.close()


@pytest.mark.parametrize("scene", ["no-mat", "empty-mat", "black-82.5"])
@pytest.mark.parametrize("rectangle", [True, False])
def test_the_live_overlay_and_the_algorithm_panel_cope_with_every_scene(scene, rectangle):
    w = mat_window() if rectangle else connected_demo_window()
    try:
        w.toggle_debug(True)
        assert w.camera_panel.show_calibration.text() == "Mat overlay"
        assert w.camera_panel.show_calibration.isChecked()
        show_scene(w, scene)
        if not rectangle:
            w.find_mat_button.click()  # may fail: the live view then says so
            assert wait(lambda: not w.busy and w.mat_fit is not None)
        a = detected(w)
        seen = w.grabber.latest().index
        assert wait(lambda: w.grabber.latest().index > seen + 3)  # several redraws
        assert w.live_view._image is not None and w.camera_panel.view._image is not None
        panel = w.algorithm_panel
        text = panel.summary.toPlainText()
        assert panel.overlay._image is not None
        if scene == "no-mat":
            assert a.decision.decision is Decision.UNKNOWN
            assert "mat        NOT FOUND" in text
            assert panel.frames.rowCount() == 0 and panel.rectified._image is None
        elif scene == "empty-mat":
            assert a.decision.decision is Decision.UNKNOWN and a.height is None
            assert "mat        6/6 markers" in text
            assert panel.frames.rowCount() == 5
            assert panel.frames.item(0, 0).text().startswith("no: ")
            assert panel.rectified._image is not None and panel.mask._image is not None
        else:
            assert "height     82." in text and "magnif.    1.25" in text
            assert "boxes L*   black" in text
            assert panel.frames.rowCount() == 5 and panel.frames.item(0, 0).text() == "yes"
            assert float(panel.frames.item(0, 4).text()) == pytest.approx(1.25, abs=0.03)
            assert panel.rectified._image is not None and panel.mask._image is not None
        for box in (w.camera_panel.show_calibration, w.camera_panel.show_detection):
            box.setChecked(not box.isChecked())  # every combination of the two overlays
            seen = w.grabber.latest().index
            assert wait(lambda s=seen: w.grabber.latest().index > s + 2)
            assert w.live_view._image is not None
    finally:
        w.close()


def test_the_live_view_dims_everything_outside_the_rectangle():
    import numpy as np

    w = mat_window("empty-mat")
    try:
        frame = w.grabber.latest().image
        before = frame.copy()
        x0, y0, x1, y1 = w._roi(720, 1280)
        shown = w._live_overlay(frame, w._roi(720, 1280))
        assert shown is not frame and np.array_equal(frame, before)  # the frame is untouched
        outside = np.ones(frame.shape[:2], bool)
        outside[y0 - 2 : y1 + 2, x0 - 2 : x1 + 2] = False
        outside[:80] = False  # the banner area is not judged
        assert shown[outside].mean() < 0.6 * frame[outside].mean()
        inside = (slice(y0 + 40, y0 + 60), slice(x0 + 40, x0 + 60))  # mat paper: untouched
        assert np.array_equal(shown[inside], frame[inside])
        w.camera_panel.show_calibration.setChecked(False)
        assert w._live_overlay(frame, w._roi(720, 1280)) is frame  # nothing drawn
    finally:
        w.close()


def test_setup_tab_explains_the_mat_and_nothing_is_cut_off():
    from PySide6.QtWidgets import QLabel, QPushButton

    w = make_window()
    try:
        w.tabs.setCurrentWidget(w.setup_tab)
        wait(lambda: False, 0.1)
        labels = " ".join(label.text() for label in w.setup_tab.findChildren(QLabel))
        assert "80 mm line nudge" in labels
        assert "Mat magnification (0 = measure from each spear)" in labels
        assert "80 mm spear touches the line" in labels and "REJECT" in labels
        assert "red height LED" in labels and "taller than 81.25 mm" in labels
        buttons = {b.text() for b in w.setup_tab.findChildren(QPushButton)}
        assert {"Find mat", "Adjust rectangle…", "Reset rectangle"} <= buttons
        assert not any("board" in b.lower() or "swatch" in b.lower() for b in buttons)
        for button in w.setup_tab.findChildren(QPushButton):
            assert button.isVisible()
            assert button.width() >= button.fontMetrics().horizontalAdvance(button.text())
    finally:
        w.close()


# ------------------------------------------------ the pass rule on screen and on the arm


@pytest.mark.parametrize(
    ("scene", "decision", "leds", "picked", "height_text"),
    [
        ("black-82.5", Decision.ELIGIBLE, ("G", "G"), True, "✓ taller than 80 mm"),
        ("black-100", Decision.ELIGIBLE, ("G", "G"), True, "✓ taller than 80 mm"),
        ("black-80", Decision.REJECT, ("R", "G"), False, "✗ not taller than 80 mm"),
        ("black-77.5", Decision.REJECT, ("R", "G"), False, "✗ not taller than 80 mm"),
        ("black-60", Decision.REJECT, ("R", "G"), False, "✗ not taller than 80 mm"),
    ],
)
def test_black_spears_are_picked_only_above_the_pass_line(
    scene, decision, leds, picked, height_text
):
    w = harvest_window(scene)
    try:
        arm_on(w)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        rec = w.run.records[0]
        assert firmware_of(w).leds == leds
        assert rec.height_ok is (leds[0] == "G") and rec.color_ok is True
        assert rec.height_mm == pytest.approx(float(scene.split("-")[1]), abs=0.5)
        if picked:
            assert rec.outcome == "harvested"
            assert moves_of(w) == CLEAR_VIEW + PICK
        else:
            assert w.last_analysis.decision.decision is decision
            assert rec.outcome == "rejected"
            assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]  # the gripper never moves
            assert w.decision_label.text() == "REJECT"
            assert height_text in w.height_label.text()
            assert f"{rec.height_mm:.1f}" in w.height_label.text()  # the measured value
            assert w.reason_label.text().startswith("Not picked: not taller than 80 mm")
            assert "Not picked: not taller than 80 mm" in w.log_panel.toPlainText()
    finally:
        w.close()


@pytest.mark.parametrize("colour", ["yellow", "white", "green", "blue", "pink"])
def test_a_spear_of_any_other_colour_is_never_picked(colour):
    w = harvest_window(f"{colour}-90")
    try:
        arm_on(w)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        assert firmware_of(w).leds == ("G", "R")  # tall enough, but not black
        assert w.last_analysis.decision.decision is Decision.REJECT
        assert w.run.records[0].outcome == "rejected"
        assert w.run.records[0].colour == "NON_BLACK"
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]
        assert f"Colour: not black ({colour})" in w.color_label.text()
        assert "✓ taller than 80 mm" in w.height_label.text()
        assert w.reason_label.text() == f"Not picked: not black ({colour})"
    finally:
        w.close()


def test_an_unknown_colour_is_not_picked_and_the_arm_returns_to_wait():
    w = harvest_window("black-90-box-hidden")  # the mat's black box is covered
    try:
        arm_on(w)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        assert w.last_analysis.decision.decision is Decision.UNKNOWN
        assert w.decision_label.text() == "UNKNOWN"
        assert firmware_of(w).leds == ("G", "R")  # the colour LED is green for black only
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]  # back to wait, no pick
        assert firmware_of(w).servo == START_POSE
        assert w.run.records[0].outcome == "unsure, not picked"
        assert w.reason_label.text() == "Not picked: colour uncertain"
        assert "Colour: unsure" in w.color_label.text()
        assert "black box" in w.warning_label.text()  # why the colour could not be told
        assert "Not picked: colour uncertain" in w.log_panel.toPlainText()
    finally:
        w.close()


def test_an_uncertain_height_is_not_picked_even_with_both_leds_green():
    w = harvest_window()
    try:
        arm_on(w)
        w.settings.decision.max_mat_uncertainty_mm = 0.05  # stricter than any measurement
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        assert w.last_analysis.decision.decision is Decision.UNKNOWN
        assert firmware_of(w).leds == ("G", "G")  # the LEDs show the best estimate
        assert moves_of(w) == CLEAR_VIEW + [("SWING", 140)]
        assert w.run.records[0].outcome == "unsure, not picked"
        assert "too uncertain to tell 80 from 82.5" in w.reason_label.text()
        assert w.reason_label.text().startswith("Not picked: ")
    finally:
        w.close()


def test_the_result_panel_has_no_slot_position_line():
    w = mat_window()
    try:
        detected(w)
        assert not hasattr(w, "align_label")
        shown = " ".join(
            label.text()
            for label in (w.height_label, w.color_label, w.reason_label, w.warning_label)
        )
        assert "Position" not in shown and "slot" not in shown
    finally:
        w.close()


# ------------------------------------------------ STOP ARM during a pause


def test_stop_arm_in_a_pause_of_the_pick_sends_no_later_move(isolated):
    w = harvest_window()
    try:
        arm_on(w)
        w.settings.harvest.settle_after_close_s = 5.0  # the pause after the jaws close
        w.start_run()
        w.detect()
        assert wait(lambda: moves_of(w) == CLEAR_VIEW + PICK[:4])  # closed: now pausing
        w.stop_button.click()
        assert wait(lambda: not w.picking, 3.0)  # at once, not after the 5 s pause
        wait(lambda: False, 0.4)
        assert moves_of(w) == CLEAR_VIEW + PICK[:4]  # nothing after the stop
        assert w.run.records[0].outcome == "pick failed"
        assert any("stopped by the operator" in str(args) for args in isolated)
        # A later cycle is not ended by that old STOP.
        w.settings.harvest.settle_after_close_s = 0.0
        w.detect()
        assert wait(lambda: len(firmware_of(w).moves) == 15 and not w.picking)
        assert moves_of(w)[5:] == CLEAR_VIEW + PICK
    finally:
        w.close()


def test_stop_arm_in_the_pause_after_the_swing_out_of_view_ends_the_cycle(isolated):
    w = harvest_window()
    try:
        arm_on(w)
        w.settings.harvest.settle_after_swing_s = 5.0
        w.start_run()
        w.detect()
        assert wait(lambda: moves_of(w) == CLEAR_VIEW)
        w.stop_button.click()
        assert wait(lambda: not w.picking and not w.busy, 3.0)
        wait(lambda: False, 0.4)
        assert moves_of(w) == CLEAR_VIEW  # no pick, and no swing back either
        assert w.last_analysis is None and w.run.records == []
        assert w.decision_label.text() == "NOT JUDGED"
        assert any("stopped by the operator" in str(args) for args in isolated)
    finally:
        w.close()


def test_stop_arm_before_the_swing_back_keeps_the_arm_where_it_is(monkeypatch, isolated):
    w = harvest_window("black-77.5")  # rejected: the cycle ends with a swing back to wait
    try:
        arm_on(w)
        still = w.grabber.wait_until_still

        def stop_while_measuring(*args, **kwargs):
            w._arm_stop.set()  # as STOP ARM does, while the spear is being measured
            return still(*args, **kwargs)

        monkeypatch.setattr(w.grabber, "wait_until_still", stop_while_measuring)
        w.detect()
        assert wait(lambda: not w.picking and not w.busy)
        wait(lambda: False, 0.3)
        assert moves_of(w) == CLEAR_VIEW
        assert any("stopped by the operator" in str(args) for args in isolated)
    finally:
        w.close()


# ------------------------------------------------ clean-up before the robot (2026-12-12)


def _routine_rows_visible(w):
    """Routine rows whose Go button is wholly inside the editor's visible area."""
    viewport = w.routine_area.viewport()
    return sum(
        1
        for go in w.routine_go_buttons
        if go.mapTo(viewport, go.rect().bottomLeft()).y() <= viewport.height()
    )


def test_the_result_panel_is_compact_and_the_run_tab_shows_the_routine():
    w = make_window()
    try:
        assert w.size().toTuple() == (1280, 820)
        w.tabs.setCurrentWidget(w.run_tab)
        wait(lambda: False, 0.2)
        panel = w.decision_label.parentWidget()
        assert panel.height() <= 90  # idle: the word and one line of measures
        assert _routine_rows_visible(w) >= 7
        table = w.run_table
        assert table.viewport().height() >= 2 * table.verticalHeader().defaultSectionSize()
        assert not table.visibleRegion().isEmpty()
    finally:
        w.close()


def test_a_verdict_is_large_and_an_idle_word_is_small():
    w = mat_window()
    try:
        assert f"font-size: {ui.IDLE_PX}px" in w.decision_label.styleSheet()
        detected(w)
        assert w.decision_label.text() == "ELIGIBLE"
        assert f"font-size: {ui.DECISION_PX}px" in w.decision_label.styleSheet()
        assert ui.DECISION_PX >= 40 > ui.IDLE_PX
    finally:
        w.close()


def test_the_run_table_uses_operator_words_and_coloured_outcomes(tmp_path):
    import csv

    w = harvest_window()
    try:
        arm_on(w)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        show_scene(w, "yellow-90")
        w.detect()
        assert wait(lambda: len(w.run.records) == 2 and not w.picking)
        colour_col, outcome_col = ui.RUN_COLUMNS.index("Colour"), ui.RUN_COLUMNS.index("Outcome")
        t = w.run_table
        assert t.item(0, colour_col).text() == "black"
        assert t.item(1, colour_col).text() == "not black (yellow)"
        assert t.item(0, outcome_col).foreground().color().name() == ui.GREEN.lower()
        assert t.item(1, outcome_col).text() == "rejected"
        assert t.item(1, outcome_col).foreground().color().name() == ui.GREY.lower()
        assert w.last_label.text() == "Last: 90.0 mm, not black (yellow): rejected"
        assert "NON_BLACK" not in w.last_label.text()
        # The run files keep the raw classes.
        assert [r.colour for r in w.run.records] == ["BLACK", "NON_BLACK"]
        w.stop_run()
        (spears,) = (tmp_path / "logs" / "runs").glob("*/spears.csv")
        rows = list(csv.DictReader(spears.open()))
        assert [r["colour"] for r in rows] == ["BLACK", "NON_BLACK"]
    finally:
        w.close()


def test_an_unsure_outcome_is_amber():
    from me320_sensing.runs import SpearRecord

    w = make_window()
    try:
        rec = SpearRecord(
            1, 1.0, "", 82.0, 0.5, "UNKNOWN", 0.0, True, False, "unsure, not picked", None
        )
        w._add_run_row(rec, "unsure")
        item = w.run_table.item(0, ui.RUN_COLUMNS.index("Outcome"))
        assert item.foreground().color().name() == ui.AMBER.lower()
        assert w.run_table.item(0, ui.RUN_COLUMNS.index("Colour")).text() == "unsure"
    finally:
        w.close()


def test_save_and_reanalyse_controls_are_not_tripled():
    from PySide6.QtWidgets import QPushButton

    w = make_window()
    try:
        everywhere = [b.text() for b in w.findChildren(QPushButton)]
        assert everywhere.count("Save snapshot") == 1  # the Testing tab's Tools
        assert everywhere.count("Save last burst") == 1
        assert everywhere.count("Re-analyse last burst") == 2  # Testing tab and Parameters
        assert not any(
            "snapshot" in b.text().lower() for b in w.camera_panel.findChildren(QPushButton)
        )
        menu = [a.text() for a in w.menuBar().actions()[0].menu().actions()]
        assert "Save snapshot" in menu and "Save last burst" in menu
    finally:
        w.close()


def test_the_parameters_panel_shows_only_what_the_mat_pipeline_uses():
    from PySide6.QtWidgets import QGroupBox

    w = make_window()
    try:
        titles = [b.title() for b in w.params_panel.findChildren(QGroupBox)]
        assert titles == [
            "Detection",
            "Colour",
            "Decision",
            "Mat",
            "Arm (advanced: use the Run tab's Pick routine editor)",
        ]
        assert not any("board" in t.lower() or "harvest" in t.lower() for t in titles)
        mat_editors = w.params_panel.forms["Mat"]._editors
        assert not set(ui.ROI_FIELDS) & set(mat_editors)  # the rectangle: Setup tab only
        assert "roi_margin_mm" in mat_editors  # how much room Find mat leaves around the mat
        assert {"spear_diameter_mm", "line_offset_mm", "mat_magnification"} <= set(mat_editors)
        decision = w.params_panel.forms["Decision"]._editors
        assert "threshold_mm" not in decision and "max_uncertainty_mm" not in decision
        assert "pass_line_mm" in decision
        # Hidden, not deleted.
        assert w.settings.decision.threshold_mm == 80.0
    finally:
        w.close()


def test_the_hidden_old_board_settings_are_really_unused_by_the_mat_pipeline():
    """If the mat pipeline starts reading one of these, it must be shown again."""
    import inspect

    from me320_sensing import color, decision, mat_detection, ui_debug

    readers = "\n".join(
        (
            inspect.getsource(mat_detection),
            inspect.getsource(ui),
            inspect.getsource(color.spear_color_stats),
            inspect.getsource(color.classify_burst),
            inspect.getsource(decision.decide_on_mat),
        )
    )
    for names in ui_debug.OLD_BOARD_ONLY.values():
        for name in names:
            assert f".{name}" not in readers, name


def test_the_mat_form_edits_the_live_settings_and_the_setup_tab_follows(tmp_path):
    import json

    w = make_window(demo=False)
    try:
        form = w.params_panel.forms["Mat"]
        form._editors["line_offset_mm"].setValue(1.5)
        assert w.settings.mat.line_offset_mm == 1.5
        assert w.line_nudge_box.value() == 1.5  # the Setup tab shows it
        form._editors["spear_diameter_mm"].setValue(9.5)
        assert w.settings.mat.spear_diameter_mm == 9.5
        w.magnification_box.setValue(1.25)  # and the other way round
        assert form._editors["mat_magnification"].value() == 1.25
        form._editors["mat_magnification"].setValue(0.5)  # neither 0 nor a real value
        assert w.settings.mat.mat_magnification == 0.0
        assert form._editors["mat_magnification"].value() == 0.0
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)
        assert json.loads(saved.read_text())["mat"]["spear_diameter_mm"] == 9.5
        w.reset_settings()
        form._editors["line_offset_mm"].setValue(-1.0)  # still the live settings
        assert w.settings.mat.line_offset_mm == -1.0
    finally:
        w.close()


def test_the_run_tab_lists_what_is_missing_and_says_ready_when_nothing_is():
    w = make_window()
    try:
        text = w.ready_label.text()
        assert text.startswith("⚠")
        for missing in (
            "No camera",
            "No mat rectangle: the background is not ignored",
            "Arduino not connected: LEDs and arm will not move",
            "Arm not enabled: spears will be judged but not picked",
        ):
            assert missing in text
        assert ui.AMBER in w.ready_label.styleSheet()
    finally:
        w.close()
    w = harvest_window()
    try:
        assert w.ready_label.text() == "⚠ Arm not enabled: spears will be judged but not picked"
        arm_on(w)
        assert wait(lambda: w.ready_label.text().startswith("✓ Ready"))
        assert ui.GREEN in w.ready_label.styleSheet()
        w.tabs.setCurrentWidget(w.run_tab)
        wait(lambda: False, 0.1)
        assert w.ready_label.isVisible()
    finally:
        w.close()


def test_a_run_can_start_with_things_missing_and_says_what():
    w = make_window()
    try:
        w.start_run()
        assert w.run.active
        assert "No camera" in w.ready_label.text()
        log = w.log_panel.toPlainText()
        assert "Run started with something missing" in log
        assert "Arduino not connected: LEDs and arm will not move" in log
        w.stop_run()
    finally:
        w.close()


def test_help_shows_the_shortcuts_and_the_workflow():
    w = make_window()
    try:
        menus = [a.text() for a in w.menuBar().actions()]
        assert menus[-1] == "&Help"
        items = [a.text() for a in w.menuBar().actions()[-1].menu().actions()]
        assert items == ["Shortcuts and workflow"]
        w.help_action.trigger()
        assert w.help_dialog is not None and w.help_dialog.isVisible()
        text = ui.HELP_HTML
        for words in ("Space", "Esc", "STOP ARM", "Ctrl+D", "Advanced panels", "Find mat"):
            assert words in text
        assert "80 mm" in text and "Arm enabled" in text and "Run tab" in text
        assert text.count("<li>") == 6
    finally:
        w.close()


def test_closing_during_a_run_asks_first_and_saves_the_run(monkeypatch, tmp_path):
    import json

    answers = []

    def question(*args):
        answers.append(args[1:])
        return (
            QMessageBox.StandardButton.No if len(answers) == 1 else QMessageBox.StandardButton.Yes
        )

    monkeypatch.setattr(QMessageBox, "question", question)
    w = make_window()
    try:
        w.start_run()
        assert w.close() is False  # No: the window stays and the run goes on
        assert w.isVisible() and w.run.active
        assert "timed run" in answers[0][1] and "STOP is NOT sent" in answers[0][1]
        assert w.close() is True
        assert not w.run.active
        (path,) = _run_files(tmp_path)
        assert json.loads(path.read_text())["finished"] is True
    finally:
        w.close()


def test_closing_while_the_arm_moves_asks_and_sends_no_stop(isolated):
    w = harvest_window()
    try:
        w.picking = True  # as during a pick
        sent = []
        w.link.stop = lambda: sent.append("STOP")
        assert w.close() is True  # the fixture answers Yes
        assert any("arm is moving" in shown[1] for shown in isolated if len(shown) > 1)
        assert sent == []
    finally:
        w.picking = False
        w.close()


def test_closing_when_idle_does_not_ask(isolated):
    w = make_window()
    w.close()
    assert isolated == []


# ------------------------------------------------ Find mat fallback, zero on a spear


def _burst(shift_px=0, **scene):
    import numpy as np

    from me320_sensing import mat_sim

    clean = mat_sim.render_clean(height_mm=82.5, colour="black", **scene)
    frames = [mat_sim.add_noise(clean, 2.0, seed) for seed in range(3)]
    return [np.roll(f, shift_px, axis=1) for f in frames]


def _whole_picture_fit(frames):
    from me320_sensing import mat_detection as md

    fit = md.find_mat(frames[0], None, AppSettings().calibration)
    assert fit.valid
    return fit


def test_a_burst_with_unreadable_markers_falls_back_on_the_find_mat_fit():
    reference = _whole_picture_fit(_burst())
    hidden = _burst(hide_markers=(20, 21, 22, 23))  # two markers left: no fit of its own
    alone = ui.analyze_on_mat(hidden, AppSettings(), None, None)
    assert not alone.fit.valid and alone.analysis.height is None
    helped = ui.analyze_on_mat(hidden, AppSettings(), None, reference)
    assert helped.analysis.height.height_mm == pytest.approx(82.5, abs=0.3)
    assert helped.analysis.decision.decision is Decision.ELIGIBLE


def test_the_find_mat_fit_is_not_used_when_the_mat_has_moved_since():
    reference = _whole_picture_fit(_burst())
    moved = _burst(shift_px=8, hide_markers=(20, 21, 22, 23))
    m = ui.analyze_on_mat(moved, AppSettings(), None, reference)
    assert m.analysis.height is None
    assert m.analysis.decision.decision is Decision.UNKNOWN
    assert "press Find mat again" in " ".join(m.analysis.decision.reasons)


def test_a_nudged_camera_does_not_matter_while_the_markers_are_readable():
    reference = _whole_picture_fit(_burst())
    m = ui.analyze_on_mat(_burst(shift_px=8), AppSettings(), None, reference)
    assert m.fit.valid
    assert m.analysis.height.height_mm == pytest.approx(82.5, abs=0.3)
    assert m.analysis.decision.decision is Decision.ELIGIBLE


def test_find_mat_keeps_its_fit_for_the_fallback_until_the_rectangle_is_reset():
    w = connected_demo_window()
    try:
        assert w.reference_fit is None
        find_mat(w)
        assert w.reference_fit is not None and w.reference_fit.valid
        assert w.reference_fit.roi is None  # found in the whole picture
        w.reset_roi_button.click()
        assert w.reference_fit is None
    finally:
        w.close()


def test_zero_on_a_known_spear_sets_the_line_nudge_and_saves_it(tmp_path):
    import json

    w = mat_window("black-80")
    try:
        w.line_nudge_box.setValue(2.5)  # the 80 mm spear now reads about 82 mm
        assert detected(w).height.height_mm == pytest.approx(82.0, abs=0.2)
        assert w.known_height_box.value() == 80.0
        sent = len(w.link.sent) if hasattr(w.link, "sent") else None
        w.zero_button.click()
        assert wait(lambda: not w.busy and "Zeroed on a 80 mm spear" in w.log_panel.toPlainText())
        assert w.settings.mat.line_offset_mm == pytest.approx(0.0, abs=0.2)
        assert w.line_nudge_box.value() == w.settings.mat.line_offset_mm
        if sent is not None:
            assert len(w.link.sent) == sent  # no LEDs, no arm
        w.last_analysis = None
        again = detected(w)
        assert again.height.height_mm == pytest.approx(80.0, abs=0.15)
        assert again.decision.decision is Decision.REJECT
        saved = tmp_path / "calibration_data" / "settings.json"
        assert wait(lambda: saved.exists(), 3.0)
        assert json.loads(saved.read_text())["mat"]["line_offset_mm"] == w.line_nudge_box.value()
    finally:
        w.close()


def test_zero_changes_nothing_when_no_spear_can_be_measured():
    w = mat_window("empty-mat")
    try:
        w.line_nudge_box.setValue(1.0)
        w.zero_button.click()
        assert wait(lambda: not w.busy and "Zero not done" in w.log_panel.toPlainText())
        assert w.settings.mat.line_offset_mm == 1.0
    finally:
        w.close()


def test_zero_refuses_an_offset_larger_than_the_nudge_allows():
    w = mat_window("black-100")
    try:
        w.zero_button.click()  # a 100 mm spear declared to be 80 mm: 25 mat mm off
        assert wait(lambda: not w.busy and "Zero not done" in w.log_panel.toPlainText())
        assert "outside -5 to 5 mm" in w.log_panel.toPlainText()
        assert w.settings.mat.line_offset_mm == 0.0
    finally:
        w.close()
