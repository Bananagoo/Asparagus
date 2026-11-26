"""Frame sources and a background frame grabber.

Latency design: the camera stays open and a background thread keeps reading frames
(opening a webcam and letting auto-exposure settle costs seconds). A detection
request then collects the next N *fresh* frames, captured after the request, which
takes ~N/30 s at 30 fps. Nothing here depends on Qt so it can be unit-tested.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from me320_sensing.config import CameraSettings

PERMISSION_HINT = (
    "On macOS, allow camera access for the app that launched Python (Terminal, iTerm, "
    "VS Code...) in System Settings > Privacy & Security > Camera, then restart that app. "
    "Also close other apps using the camera (Zoom, FaceTime, Photo Booth) and try another "
    "camera index: the built-in camera is often 0, so a USB C270 is often 1."
)


class CameraError(RuntimeError):
    """Camera could not be opened, delivered no frames, or was lost."""


@dataclass(frozen=True)
class CameraInfo:
    name: str
    width: int
    height: int
    fps_reported: float  # what the driver claims; may be 0 or wrong
    open_seconds: float = 0.0
    warnings: tuple[str, ...] = ()
    simulated: bool = False
    # Driver-reported values only. AVFoundation often ignores or does not report
    # exposure/white-balance for UVC webcams; V1 never claims to have locked them.
    controls: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR uint8
    timestamp: float  # time.monotonic() when read
    index: int  # running count since the grabber started


class FrameSource(Protocol):
    def open(self) -> CameraInfo: ...
    def read(self) -> np.ndarray | None: ...  # None = no frame (error / unplugged)
    def close(self) -> None: ...


# --------------------------------------------------------------- sources


_ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class OpenCVCamera:
    """A USB webcam through OpenCV (AVFoundation backend on macOS)."""

    FIRST_FRAME_ATTEMPTS = 30

    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self._cap: cv2.VideoCapture | None = None

    def _rotated(self, frame: np.ndarray) -> np.ndarray:
        code = _ROTATIONS[self.settings.rotate_deg]
        return frame if code is None else cv2.rotate(frame, code)

    def open(self) -> CameraInfo:
        s = self.settings
        if s.rotate_deg not in _ROTATIONS:
            raise CameraError(f"rotate_deg must be 0, 90, 180 or 270, not {s.rotate_deg!r}")
        t0 = time.monotonic()
        use_avf = s.use_avfoundation and sys.platform == "darwin"
        backend = cv2.CAP_AVFOUNDATION if use_avf else cv2.CAP_ANY
        cap = cv2.VideoCapture(s.index, backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"Could not open camera index {s.index}. {PERMISSION_HINT}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        frame = None
        for _ in range(self.FIRST_FRAME_ATTEMPTS):  # AVFoundation may return a few empties
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        else:
            cap.release()
            raise CameraError(
                f"Camera index {s.index} opened but delivered no frames "
                f"(permission denied or device busy?). {PERMISSION_HINT}"
            )
        self._cap = cap
        h, w = frame.shape[:2]
        warnings = []
        if (w, h) != (s.width, s.height):
            warnings.append(f"requested {s.width}x{s.height}, camera delivers {w}x{h}")
        h, w = self._rotated(frame).shape[:2]  # report the size callers will receive
        name = f"camera {s.index} ({'AVFoundation' if use_avf else 'auto backend'})"
        if s.rotate_deg:
            name += f", rotated {s.rotate_deg}"
        controls = tuple(
            (label, float(cap.get(prop)))
            for label, prop in (
                ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
                ("exposure", cv2.CAP_PROP_EXPOSURE),
                ("gain", cv2.CAP_PROP_GAIN),
                ("auto_white_balance", cv2.CAP_PROP_AUTO_WB),
            )
        )
        return CameraInfo(
            name=name,
            width=w,
            height=h,
            fps_reported=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            open_seconds=time.monotonic() - t0,
            warnings=tuple(warnings),
            controls=controls,
        )

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        return self._rotated(frame) if ok and frame is not None else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class GeneratedSource:
    """Frames from a function of the frame index (demo scenes, imported images).

    Sleeps to mimic a camera's frame rate so the grabber thread doesn't spin.
    """

    def __init__(
        self,
        make_frame: Callable[[int], np.ndarray],
        name: str,
        fps: float = 30.0,
        simulated: bool = True,
    ) -> None:
        self._make_frame = make_frame
        self._name = name
        self._period = 1.0 / fps
        self._fps = fps
        self._simulated = simulated
        self._i = 0
        self._next_t = 0.0

    @property
    def name(self) -> str:
        return self._name

    def set_generator(self, make_frame: Callable[[int], np.ndarray], name: str) -> None:
        """Switch scene/image while running (e.g. demo scene picker)."""
        self._make_frame, self._name = make_frame, name

    def open(self) -> CameraInfo:
        first = self._make_frame(0)
        h, w = first.shape[:2]
        self._next_t = time.monotonic()
        return CameraInfo(self._name, w, h, self._fps, simulated=self._simulated)

    def read(self) -> np.ndarray | None:
        delay = self._next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_t = max(self._next_t + self._period, time.monotonic())
        frame = self._make_frame(self._i)
        self._i += 1
        return frame

    def close(self) -> None:
        pass


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file as BGR uint8 for offline analysis."""
    p = Path(path)
    if not p.is_file():
        raise CameraError(f"Image not found: {p}")
    image = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if image is None:
        raise CameraError(f"Not a readable image: {p}")
    return image


def image_source(image: np.ndarray, name: str) -> GeneratedSource:
    """A source that repeats one real image (no added noise, not simulated)."""
    return GeneratedSource(lambda _i: image.copy(), name, fps=10.0, simulated=False)


# --------------------------------------------------------------- grabber


def motion_score(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute grey-level difference (0-255) between two downscaled frames."""

    def small(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)

    return float(np.mean(np.abs(small(a) - small(b))))


@dataclass
class _GrabberState:
    latest: Frame | None = None
    count: int = 0
    error: str | None = None
    running: bool = False
    fps_measured: float = 0.0
    frame_times: list[float] = field(default_factory=list)


class FrameGrabber:
    """Reads frames continuously on a daemon thread; thread-safe access to them."""

    MAX_CONSECUTIVE_MISSES = 15  # ~0.5 s of failed reads at 30 fps => camera lost

    def __init__(self, source: FrameSource) -> None:
        self.source = source
        self.info: CameraInfo | None = None
        self._state = _GrabberState()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # lifecycle ---------------------------------------------------------
    def start(self) -> CameraInfo:
        try:
            self.info = self.source.open()
        except CameraError:
            raise
        except Exception as exc:  # driver errors surface as CameraError for the UI
            raise CameraError(f"Camera open failed: {exc}") from exc
        self._stop.clear()
        self._state = _GrabberState(running=True)
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)
        self._thread.start()
        return self.info

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            self._thread = None
        with self._cond:
            self._state.running = False
            self._cond.notify_all()

    def _run(self) -> None:
        misses = 0
        try:
            while not self._stop.is_set():
                try:
                    image = self.source.read()
                except Exception as exc:  # treat driver exceptions like a missed frame
                    image = None
                    last_exc: Exception | None = exc
                else:
                    last_exc = None
                if image is None:
                    misses += 1
                    if misses >= self.MAX_CONSECUTIVE_MISSES:
                        detail = f": {last_exc}" if last_exc else ""
                        self._fail(f"Camera stopped delivering frames (unplugged?){detail}")
                        return
                    time.sleep(0.02)
                    continue
                misses = 0
                self._publish(image)
        finally:
            self.source.close()  # closed by the thread that reads, avoiding a race

    def _publish(self, image: np.ndarray) -> None:
        now = time.monotonic()
        with self._cond:
            st = self._state
            st.latest = Frame(image, now, st.count)
            st.count += 1
            st.frame_times.append(now)
            del st.frame_times[:-31]
            if len(st.frame_times) >= 2:
                span = st.frame_times[-1] - st.frame_times[0]
                st.fps_measured = (len(st.frame_times) - 1) / span if span > 0 else 0.0
            self._cond.notify_all()

    def _fail(self, message: str) -> None:
        with self._cond:
            self._state.error = message
            self._state.running = False
            self._cond.notify_all()

    # access ------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._state.running

    @property
    def error(self) -> str | None:
        return self._state.error

    @property
    def fps_measured(self) -> float:
        return self._state.fps_measured

    def latest(self) -> Frame | None:
        with self._cond:
            return self._state.latest

    def burst(self, n: int, timeout_s: float = 2.0) -> list[Frame]:
        """Collect the next `n` frames captured *after* this call. Frames can be
        skipped if the caller is slow, but none are older than the request."""
        if n < 1:
            raise ValueError("burst size must be >= 1")
        frames: list[Frame] = []
        deadline = time.monotonic() + timeout_s
        with self._cond:
            seen = self._state.count
            while len(frames) < n:
                remaining = deadline - time.monotonic()
                got = self._cond.wait_for(
                    lambda s=seen: self._state.count > s or not self._state.running, remaining
                )
                if self._state.error:
                    raise CameraError(self._state.error)
                if not self._state.running:
                    raise CameraError("Camera is not running")
                if not got:
                    raise CameraError(f"Timed out after {timeout_s:.1f} s waiting for frames")
                assert self._state.latest is not None
                frames.append(self._state.latest)
                seen = self._state.count
        return frames

    def wait_until_still(
        self, max_motion: float = 2.0, timeout_s: float = 1.0, still_frames: int = 1
    ) -> tuple[bool, float]:
        """Wait until `still_frames` consecutive fresh frames each differ from the one
        before by < max_motion grey levels.

        Returns (became_still, seconds_waited). Not becoming still is reported,
        not raised: the caller decides whether to warn or proceed.
        """
        t0 = time.monotonic()
        previous = self.burst(1, timeout_s=timeout_s)[0]
        run = 0
        while (waited := time.monotonic() - t0) < timeout_s:
            current = self.burst(1, timeout_s=timeout_s)[0]
            run = run + 1 if motion_score(previous.image, current.image) < max_motion else 0
            if run >= max(1, still_frames):
                return True, time.monotonic() - t0
            previous = current
        return False, waited
