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
