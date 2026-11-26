"""Camera and grabber tests. No physical camera is touched: real-camera code is
exercised with a monkeypatched cv2.VideoCapture."""

import time

import cv2
import numpy as np
import pytest

from me320_sensing import camera
from me320_sensing.camera import (
    CameraError,
    FrameGrabber,
    GeneratedSource,
    OpenCVCamera,
    image_source,
    load_image,
    motion_score,
)
from me320_sensing.config import CameraSettings


def solid(value: int, i: int = 0) -> np.ndarray:
    return np.full((90, 160, 3), value, np.uint8)


class FlakySource:
    """Delivers `good` frames, then None forever (camera unplugged)."""

    def __init__(self, good: int) -> None:
        self.good, self.reads, self.closed = good, 0, False

    def open(self) -> camera.CameraInfo:
        return camera.CameraInfo("flaky", 160, 90, 30.0, simulated=True)

    def read(self) -> np.ndarray | None:
        self.reads += 1
        time.sleep(0.002)
        return solid(100) if self.reads <= self.good else None

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def grabber():
    g = FrameGrabber(GeneratedSource(lambda i: solid(i % 256), "test", fps=200))
    g.start()
    yield g
    g.stop()


def test_burst_returns_fresh_increasing_frames(grabber):
    time.sleep(0.05)
    t0 = time.monotonic()
    frames = grabber.burst(5)
    assert len(frames) == 5
    assert all(f.timestamp >= t0 for f in frames)
    idx = [f.index for f in frames]
    assert idx == sorted(set(idx))


def test_latest_and_fps(grabber):
    time.sleep(0.2)
    assert grabber.latest() is not None
    assert grabber.fps_measured > 50


def test_burst_size_validated(grabber):
    with pytest.raises(ValueError):
        grabber.burst(0)


def test_camera_loss_is_reported_and_source_closed():
    src = FlakySource(good=3)
    g = FrameGrabber(src)
    g.start()
    with pytest.raises(CameraError, match="stopped delivering"):
        g.burst(50, timeout_s=3.0)
    assert g.error is not None and not g.running
    g.stop()
    assert src.closed


def test_stop_is_prompt_and_closes_source():
    src = FlakySource(good=10**9)
    g = FrameGrabber(src)
    g.start()
    t0 = time.monotonic()
    g.stop()
    assert time.monotonic() - t0 < 1.0
    assert src.closed
    with pytest.raises(CameraError, match="not running"):
        g.burst(1, timeout_s=0.2)


def test_open_failure_raises_camera_error():
    class Broken(FlakySource):
        def open(self):
            raise OSError("device busy")

    with pytest.raises(CameraError, match="device busy"):
        FrameGrabber(Broken(0)).start()


def test_motion_score():
    a = np.zeros((90, 160, 3), np.uint8)
    b = a.copy()
    b[:, 80:] = 200
    assert motion_score(a, a) == 0.0
    assert motion_score(a, b) > 50


def test_wait_until_still_detects_settling():
    # Alternating frames for the first 10 frames ("wobble"), then constant.
    g = FrameGrabber(GeneratedSource(lambda i: solid(0 if i < 10 and i % 2 else 200), "w", 200))
    g.start()
    try:
        still, waited = g.wait_until_still(max_motion=2.0, timeout_s=1.0)
        assert still and waited < 1.0
    finally:
        g.stop()


def test_wait_until_still_times_out_when_always_moving():
    # Every frame differs from every other (even if some are skipped), so never still.
    g = FrameGrabber(GeneratedSource(lambda i: solid((i * 37) % 256), "m", 200))
    g.start()
    try:
        still, waited = g.wait_until_still(max_motion=2.0, timeout_s=0.2)
        assert not still and waited >= 0.2
    finally:
        g.stop()


def test_load_image_round_trip(tmp_path):
    img = np.zeros((20, 30, 3), np.uint8)
    img[5:10, 5:10] = (10, 20, 30)
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), img)
    np.testing.assert_array_equal(load_image(path), img)
    info = FrameGrabber(image_source(img, "frame.png")).source.open()
    assert not info.simulated and (info.width, info.height) == (30, 20)


def test_load_image_errors(tmp_path):
    with pytest.raises(CameraError, match="not found"):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    with pytest.raises(CameraError, match="Not a readable image"):
        load_image(bad)


# ---------------------------------------------- OpenCVCamera with a fake driver


class FakeCapture:
    def __init__(self, opened=True, frame_shape=(720, 1280, 3), frames=True):
        self.opened, self.frame_shape, self.frames = opened, frame_shape, frames
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self):  # noqa: N802 - OpenCV API name
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        if not self.frames:
            return False, None
        return True, np.zeros(self.frame_shape, np.uint8)

    def release(self):
        self.released = True


def _patch_capture(monkeypatch, fake):
    calls = []

    def factory(index, backend):
        calls.append((index, backend))
        return fake

    monkeypatch.setattr(camera.cv2, "VideoCapture", factory)
    monkeypatch.setattr(camera.time, "sleep", lambda _s: None)
    return calls


def test_opencv_camera_reports_actual_resolution(monkeypatch):
    fake = FakeCapture()
    calls = _patch_capture(monkeypatch, fake)
    cam = OpenCVCamera(CameraSettings(index=1))
    info = cam.open()
    assert (info.width, info.height) == (1280, 720)
    assert info.warnings == ()
    assert calls[0][0] == 1
    assert fake.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    cam.close()
    assert fake.released


def test_opencv_camera_warns_on_resolution_mismatch(monkeypatch):
    _patch_capture(monkeypatch, FakeCapture(frame_shape=(480, 640, 3)))
    info = OpenCVCamera(CameraSettings()).open()
    assert (info.width, info.height) == (640, 480)
    assert "640x480" in info.warnings[0]


def test_opencv_camera_not_opened_gives_permission_hint(monkeypatch):
    fake = FakeCapture(opened=False)
    _patch_capture(monkeypatch, fake)
    with pytest.raises(CameraError, match="Privacy & Security"):
        OpenCVCamera(CameraSettings(index=3)).open()
    assert fake.released


def test_opencv_camera_no_frames_gives_permission_hint(monkeypatch):
    fake = FakeCapture(frames=False)
    _patch_capture(monkeypatch, fake)
    with pytest.raises(CameraError, match="delivered no frames"):
        OpenCVCamera(CameraSettings()).open()
    assert fake.released


def test_probe_camera_saves_frame(monkeypatch, tmp_path, capsys):
    from me320_sensing import main

    fake = lambda _settings: GeneratedSource(lambda i: solid(77), "fake", fps=200)  # noqa: E731
    monkeypatch.setattr(camera, "OpenCVCamera", fake)
    out = tmp_path / "sub" / "shot.png"
    assert main.probe_camera(0, seconds=0.05, save=str(out)) == 0
    assert load_image(out)[0, 0].tolist() == [77, 77, 77]
    assert "Saved frame" in capsys.readouterr().out


def test_probe_camera_reports_open_error(monkeypatch, capsys):
    from me320_sensing import main

    def broken(_settings):
        raise CameraError("no camera")

    monkeypatch.setattr(camera.FrameGrabber, "start", lambda self: broken(None))
    assert main.probe_camera(0, seconds=0) == 1
    assert "ERROR: no camera" in capsys.readouterr().out


# ---------------------------------------------- rotation (camera mounted on its side)


class GradientCapture(FakeCapture):
    """Frames whose brightness rises left to right, so a rotation is visible."""

    def read(self):
        h, w, _ = self.frame_shape
        row = np.linspace(0, 255, w).astype(np.uint8)
        return True, np.dstack([np.tile(row, (h, 1))] * 3)


def test_rotation_defaults_to_none(monkeypatch):
    _patch_capture(monkeypatch, GradientCapture())
    cam = OpenCVCamera(CameraSettings())
    assert cam.open().width == 1280
    assert cam.read().shape == (720, 1280, 3)


def test_rotating_270_turns_image_right_into_image_up(monkeypatch):
    """The robot's camera shows world-up as image-right; 270 clockwise puts it upright."""
    _patch_capture(monkeypatch, GradientCapture())
    cam = OpenCVCamera(CameraSettings(rotate_deg=270))
    info = cam.open()
    assert (info.width, info.height) == (720, 1280)  # reported size is the rotated one
    assert info.warnings == ()  # 1280x720 was delivered, as requested
    frame = cam.read()
    assert frame.shape == (1280, 720, 3)
    assert frame[0].mean() > 250 and frame[-1].mean() < 5  # bright (right) edge is now on top


@pytest.mark.parametrize("bad", [45, -90, 360])
def test_unsupported_rotation_is_rejected(monkeypatch, bad):
    _patch_capture(monkeypatch, GradientCapture())
    with pytest.raises(CameraError, match="rotate_deg"):
        OpenCVCamera(CameraSettings(rotate_deg=bad)).open()


def test_wait_until_still_can_require_a_run_of_still_frames():
    # Two identical frames, then a jump, repeating: a single still pair exists, but
    # never three in a row. After frame 40 the image is constant.
    def frame(i):
        return solid(200 if i >= 40 else (0 if (i // 2) % 2 else 120))

    g = FrameGrabber(GeneratedSource(frame, "runs", 200))
    g.start()
    try:
        still, waited = g.wait_until_still(max_motion=2.0, timeout_s=2.0, still_frames=3)
        assert still
        assert g.latest().index >= 42  # could not have passed during the wobble
    finally:
        g.stop()
