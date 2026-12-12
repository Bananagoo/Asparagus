"""GUI tests: offscreen Qt, SIMULATED frames, no camera. Each test runs in a temp
directory so the real calibration file and logs are never read or written."""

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
    return shown


def make_window(demo=True):
    w = ui.MainWindow(AppSettings(), demo_mode=demo)
    w.show()
    return w


def connected_demo_window():
    w = make_window()
    w.connect_camera(None)
    assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
    return w


def test_demo_full_workflow(tmp_path):
    w = connected_demo_window()
    try:
        w.calibrate()
        assert wait(lambda: not w.busy) and w.cal.valid
        w.capture_backdrop()
        assert wait(lambda: not w.busy) and w.cal.backdrop_reference is not None
        w.use_demo_calibration()  # adds the swatch (the dialog needs a mouse)
        assert wait(lambda: not w.busy) and w.cal.missing_steps == []
        assert "READY" in w.cal_pill.text()
        wait(lambda: False, 0.2)
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert w.last_analysis.decision.decision is Decision.ELIGIBLE
        assert w.decision_label.text() == "ELIGIBLE"
        assert (tmp_path / "logs" / "detections.csv").read_text().count("\n") == 2
        assert not (tmp_path / "calibration_data").exists()  # demo never autosaves
    finally:
        w.close()


def test_reanalyze_uses_new_parameters():
    w = connected_demo_window()
    try:
        w.use_demo_calibration()
        assert wait(lambda: not w.busy)
        wait(lambda: False, 0.2)
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert w.last_analysis.decision.decision is Decision.ELIGIBLE
        w.settings.decision.threshold_mm = 95.0  # as if edited in the Parameters panel
        w.reanalyze()
        assert wait(lambda: not w.busy and w.decision_label.text() == "REJECT")
    finally:
        w.close()


def test_detect_without_calibration_is_unknown():
    w = connected_demo_window()
    try:
        w.camera_panel.scene.setCurrentText("dark-healthy-long")
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert w.last_analysis.decision.decision is Decision.UNKNOWN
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

    w = connected_demo_window()
    try:
        w.connect_arduino(SIMULATED_PORT)
        assert wait(lambda: w.link.connected and "SIMULATED" in w.arduino_pill.text())
        assert not w.arduino_panel.actuators_enabled.isChecked()  # OFF by default
        assert not w.arduino_panel.harvest.isEnabled()
        w.use_demo_calibration()
        assert wait(lambda: not w.busy)
        wait(lambda: False, 0.2)
        w.detect()
        assert wait(lambda: w.link.lcd is not None and "ELIGIBLE" in w.link.lcd[1])
        assert w.last_analysis.decision.decision is Decision.ELIGIBLE
        assert w.link.last_tx.startswith("RESULT,")  # ELIGIBLE sent a report, not HARVEST
        assert wait(lambda: "ELIGIBLE" in w.lcd_label.text())  # label refreshes on GUI thread
    finally:
        w.close()


def test_harvest_test_button_is_refused_by_firmware():
    from me320_sensing.serial_link import SIMULATED_PORT

    w = connected_demo_window()
    try:
        w.connect_arduino(SIMULATED_PORT)
        assert wait(lambda: w.link.connected)
        w.arduino_panel.actuators_enabled.setChecked(True)
        assert w.arduino_panel.harvest.isEnabled()
        w.send_harvest_test()
        assert wait(lambda: w.link.last_rx.endswith("ACTUATORS_DISABLED"))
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


def test_v2_board_swatch_is_sampled_without_a_drag_dialog(monkeypatch):
    """On the v2 sheet the black square is printed at a known place: no box to drag."""
    from me320_sensing import calibration as calib
    from test_calibration_v2 import camera_view

    view = camera_view()
    w = make_window(demo=False)
    try:
        w.cal, w.cal_image = calib.calibrate_board(view, simulated=True), view
        assert w.cal.valid and w.cal.board == "v2"

        def no_dialog(*_args, **_kwargs):
            raise AssertionError("the drag dialog must not open for a v2 board")

        monkeypatch.setattr(ui, "SwatchDialog", no_dialog)
        w.select_swatch()
        assert w.cal.swatch is not None
        assert w.cal.swatch.stats.lab_median[0] < 15
    finally:
        w.close()


def test_swatch_step_refuses_a_calibration_from_a_different_image_size(monkeypatch, isolated):
    """Seen 2026-11-26: an old saved 1280x720 calibration was applied to the rotated
    720x1280 view, so the swatch dialog enforced the wrong board's rules."""
    import numpy as np

    from me320_sensing import calibration as calib

    w = make_window(demo=False)
    try:
        w.cal = calib.BoardCalibration(True, (), (), 1280, 720, homography=np.eye(3))
        w.cal_image = np.full((1280, 720, 3), 200, np.uint8)

        def no_dialog(*_args, **_kwargs):
            raise AssertionError("the swatch dialog must not open on a stale calibration")

        monkeypatch.setattr(ui, "SwatchDialog", no_dialog)
        w.select_swatch()
        assert w.cal.swatch is None
        assert any("Calibrate the board" in str(args) for args in isolated)
    finally:
        w.close()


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


def test_rotate_button_turns_the_live_picture_and_clears_the_calibration(monkeypatch):
    import numpy as np

    from me320_sensing import calibration as calib
    from me320_sensing import camera

    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda _index, _backend: _SidewaysCapture())
    w = make_window(demo=False)
    try:
        assert w.rotate_camera_button.isEnabled()
        w.connect_camera(0)
        assert wait(lambda: w.grabber is not None and w.grabber.running and not w.busy)
        assert (w.grabber.info.width, w.grabber.info.height) == (1280, 720)
        w.cal = calib.BoardCalibration(True, (), (), 1280, 720, homography=np.eye(3))
        w.cal_image = np.zeros((720, 1280, 3), np.uint8)

        w.rotate_camera_button.click()
        assert w.settings.camera.rotate_deg == 90
        assert w.cal is None and w.cal_image is None  # made on the unrotated picture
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
        w.rotate_camera()  # even called directly: the demo calibration assumes upright
        assert w.settings.camera.rotate_deg == 0
        assert w.cal is not None
    finally:
        w.close()


# ------------------------------------------------ one-click detect and harvest


def harvest_window():
    """Demo window, calibrated, with the SIMULATED Arduino connected."""
    w = connected_demo_window()
    w.use_demo_calibration()
    assert wait(lambda: not w.busy and w.cal is not None and w.cal.missing_steps == [])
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


def test_calibration_is_never_loaded_or_saved_automatically(tmp_path):
    saved = tmp_path / "calibration_data" / "board_calibration.json"
    saved.parent.mkdir()
    saved.write_text("{}")  # a stale file from an earlier session
    w = make_window(demo=False)
    try:
        assert w.cal is None  # not loaded at start-up
        assert saved.read_text() == "{}"
    finally:
        w.close()


def test_detect_lights_leds_and_shows_height_and_colour():
    w = harvest_window()
    try:
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
        w.detect()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("G", "G"))
        assert "92" in w.height_label.text() and "over 80" in w.height_label.text()
        assert "BLACK" in w.color_label.text()
        assert firmware_of(w).moves == []  # harvesting was not enabled
    finally:
        w.close()


def test_short_spear_lights_red_and_is_not_harvested():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w._set_demo_scene("black-short")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
        w.detect_button.click()
        assert wait(lambda: len(firmware_of(w).moves) == 10 and not w.picking)
        assert moves_of(w) == CLEAR_VIEW + PICK
    finally:
        w.close()


def test_reanalysing_a_burst_never_moves_the_arm():
    w = harvest_window()
    try:
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
        w.start_run()
        assert w.run.active and not w.start_run_button.isEnabled()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1 and not w.picking)
        rec = w.run.records[0]
        assert rec.outcome == "harvested" and rec.colour == "BLACK"
        assert 85 < rec.height_mm < 100 and rec.pick_s is not None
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
        w._set_demo_scene("black-short")
        wait(lambda: False, 0.2)
        w.start_run()
        w.detect()
        assert wait(lambda: len(w.run.records) == 1)
        assert w.run.records[0].outcome == "rejected"
        assert w.run.records[0].height_ok is False
        assert "not over 80" in w.height_label.text()
    finally:
        w.close()


def test_detections_outside_a_run_are_not_saved_as_a_run(tmp_path):
    w = harvest_window()
    try:
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        assert "Calibration" in names[0] and "Testing" in names[1] and "Run" in names[2]
        assert not w._debug_visible()
        assert wait(lambda: w.live_view._image is not None, 3.0)  # no debug panels needed
    finally:
        w.close()


def test_calibration_tab_shows_a_tick_once_all_steps_are_done():
    w = connected_demo_window()
    try:
        assert "✓" not in w.tabs.tabText(0)
        w.use_demo_calibration()
        assert wait(lambda: not w.busy and "✓" in w.tabs.tabText(0))
    finally:
        w.close()


def test_testing_tab_detect_never_moves_the_arm():
    w = harvest_window()
    try:
        w.harvest_enabled.setChecked(True)
        assert wait(lambda: firmware_of(w).enabled)
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
        w.test_button.click()
        assert wait(lambda: not w.busy and w.last_analysis is not None)
        assert wait(lambda: firmware_of(w).leds == ("G", "G"))
        wait(lambda: False, 0.3)
        assert firmware_of(w).moves == []
        assert "92" in w.height_label.text()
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("black-short")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
        w._set_demo_scene("dark-healthy-long")
        wait(lambda: False, 0.2)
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
