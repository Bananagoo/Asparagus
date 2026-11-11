"""Deterministic SIMULATED frames: the calibration board and side-view spears.

Scenes are painted in board/sheet millimetre coordinates (see calibration.py) and
projected into a 1280x720 "camera" image with a known homography, so tests can
compare what the vision code measures against ground truth.

Idealisations (why demo results are NOT evidence of real accuracy): no lens
distortion, spears exactly in the board plane, simple flat-shaded cylinder, mild
Gaussian noise. Every frame is stamped "SIMULATED".
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from me320_sensing.calibration import spear_height_to_sheet_y
from me320_sensing.config import (
    ARUCO_MARKER_SIZE_MM,
    ARUCO_MARKERS_MM,
    SHEET_CUT_Y_MM,
    SHEET_WIDTH_MM,
    SPEAR_DIAMETER_MM,
    SPEAR_ZERO_Y_MM,
)

FRAME_SIZE = (1280, 720)  # width, height (C270 720p)

# Where the sheet corners (x, y mm) land in the simulated camera image: about
# 2.6 px/mm with a slight tilt and perspective, so the homography is non-trivial.
_SHEET_CORNERS_MM = np.float32([[0, 0], [210, 0], [210, 265], [0, 265]])
_SHEET_CORNERS_PX = np.float32([[372, 18], [918, 30], [910, 712], [366, 700]])
SIM_HOMOGRAPHY = cv2.getPerspectiveTransform(_SHEET_CORNERS_MM, _SHEET_CORNERS_PX)

# Painting canvas in sheet mm (covers more than the sheet so the backdrop shows).
_PX_PER_MM = 6.0
_CANVAS_X0, _CANVAS_Y0 = -150.0, -20.0
_CANVAS_W_MM, _CANVAS_H_MM = 510.0, 330.0

# Black PLA swatch the team will glue above the 100 mm line (simulated position).
SIM_SWATCH_MM = (92.0, 82.0, 118.0, 104.0)  # x0, y0, x1, y1

BGR = tuple[int, int, int]
PAPER: BGR = (238, 238, 236)
BACKDROP: BGR = (205, 210, 212)  # light matte backdrop
TABLE: BGR = (95, 115, 135)
BLACK_PLA: BGR = (28, 27, 30)
CONNECTOR: BGR = (120, 200, 230)  # pale spaghetti visible in a gap at the joint


@dataclass(frozen=True)
class DemoScene:
    name: str
    description: str
    board: bool = False  # True: calibration board; False: spear on backdrop
    height_mm: float = 0.0  # ground-truth removable-spear height
    color: BGR = BLACK_PLA
    x_mm: float = 105.0  # spear centre, sheet x (spears land at different x)
    brightness: float = 1.0  # global lighting gain
    noise_sigma: float = 2.0
    glare: float = 0.35  # strength of the specular stripe on the cylinder
    blur_px: int = 0
    # Fixed base: same 10 mm column below the junction; same colour unless given.
    base_color: BGR | None = None
    neck_mm: float = 0.0  # visible connector gap at the joint (0 = flush, invisible)
    base_offset_mm: float = 0.0  # base column taller than 37 mm by this (joint moves up)
    empty: bool = False  # backdrop only (lighting reference)
    # Board faults for tests: ID painted at each of the 4 marker positions
    # (None = marker absent), and the printed marker size.
    marker_ids: tuple[int | None, ...] = (0, 1, 2, 3)
    marker_size_mm: float = ARUCO_MARKER_SIZE_MM


DEMO_SCENES: dict[str, DemoScene] = {
    s.name: s
    for s in (
        DemoScene("board", "Calibration board with black PLA swatch", board=True),
        DemoScene("backdrop", "Empty backdrop (lighting reference)", empty=True),
        DemoScene(
            "dark-healthy-long",
            "Black, 92.5 mm, visible joint (expect ELIGIBLE)",
            height_mm=92.5,
            neck_mm=0.8,
        ),
        DemoScene(
            "black-short",
            "Black, 77.5 mm, flush joint -> 37 mm datum (expect REJECT)",
            height_mm=77.5,
            x_mm=60.0,
        ),
        DemoScene(
            "nonblack-long",
            "Green, 92.5 mm, visible joint (expect REJECT)",
            height_mm=92.5,
            color=(60, 150, 40),
            x_mm=150.0,
            neck_mm=0.8,
        ),
        DemoScene(
            "uncertain",
            "Black, 81 mm, dim, blurred, strong glare (expect UNKNOWN or REJECT)",
            height_mm=81.0,
            x_mm=125.0,
            brightness=0.55,
            noise_sigma=6.0,
            glare=0.9,
            blur_px=7,
        ),
        DemoScene(
            "boundary-80",
            "Black, exactly 80.0 mm, visible joint (must not be ELIGIBLE)",
            height_mm=80.0,
            neck_mm=0.8,
        ),
        DemoScene(
            "boundary-82.5",
            "Black, 82.5 mm, visible joint",
            height_mm=82.5,
            x_mm=80.0,
            neck_mm=0.8,
        ),
    )
}


def _canvas_px(x_mm: float, y_mm: float) -> tuple[int, int]:
    return (
        round((x_mm - _CANVAS_X0) * _PX_PER_MM),
        round((y_mm - _CANVAS_Y0) * _PX_PER_MM),
    )


def _fill_rect(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float, c: BGR) -> None:
    p0, p1 = _canvas_px(x0, y0), _canvas_px(x1, y1)
    cv2.rectangle(canvas, p0, (p1[0] - 1, p1[1] - 1), c, thickness=-1)


def _paint_board(canvas: np.ndarray, scene: DemoScene) -> None:
    _fill_rect(canvas, 0, 0, SHEET_WIDTH_MM, SHEET_CUT_Y_MM, PAPER)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = round(scene.marker_size_mm * _PX_PER_MM)
    for marker_id, (x, y) in zip(scene.marker_ids, ARUCO_MARKERS_MM.values(), strict=True):
        if marker_id is None:
            continue
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
        px, py = _canvas_px(x, y)
        canvas[py : py + side, px : px + side] = marker[:, :, None]
    for h_mm, color, thick in (
        (0, (55, 41, 31), 1.1),
        (80, (183, 103, 23), 1.1),
        (100, (117, 139, 19), 0.8),
    ):
        y = spear_height_to_sheet_y(h_mm)
        _fill_rect(canvas, 53, y - thick / 2, 157, y + thick / 2, color)
    _fill_rect(canvas, *SIM_SWATCH_MM, BLACK_PLA)


def _paint_spear(canvas: np.ndarray, scene: DemoScene) -> None:
    r = SPEAR_DIAMETER_MM / 2
    x0, x1 = scene.x_mm - r, scene.x_mm + r
    joint_y = SPEAR_ZERO_Y_MM - scene.base_offset_mm
    tip_y = joint_y - scene.height_mm
    left, right = _canvas_px(x0, tip_y)[0], _canvas_px(x1, tip_y)[0]
    # Shade the cylinder: darker toward the edges, specular stripe left of centre.
    u = (np.arange(left, right) + 0.5 - (left + right) / 2) / ((right - left) / 2)  # -1..1
    shade = 0.75 + 0.25 * np.sqrt(np.clip(1 - u**2, 0, 1))
    glare = scene.glare * np.exp(-(((u + 0.35) / 0.15) ** 2))

    def column(color: BGR, y0: float, y1: float) -> None:
        cols = np.array(color, np.float32)[None, :] * shade[:, None] + 255 * glare[:, None]
        top, bottom = _canvas_px(x0, y0)[1], _canvas_px(x0, y1)[1]
        canvas[top:bottom, left:right] = np.clip(cols, 0, 255).astype(np.uint8)[None, :, :]

    column(scene.base_color or scene.color, joint_y, SHEET_CUT_Y_MM)  # fixed base
    column(scene.color, tip_y, joint_y)  # removable spear
    if scene.neck_mm > 0:  # gap at the joint: backdrop either side of a thin connector
        g = scene.neck_mm / 2
        _fill_rect(canvas, x0, joint_y - g, x1, joint_y + g, BACKDROP)
        _fill_rect(
            canvas,
            scene.x_mm - 1,
            joint_y - g,
            scene.x_mm + 1,
            joint_y + g,
            CONNECTOR,
        )


@lru_cache(maxsize=16)
def _render_clean(scene: DemoScene) -> np.ndarray:
    w_px, h_px = round(_CANVAS_W_MM * _PX_PER_MM), round(_CANVAS_H_MM * _PX_PER_MM)
    canvas = np.empty((h_px, w_px, 3), np.uint8)
    canvas[:] = BACKDROP
    _fill_rect(canvas, _CANVAS_X0, SHEET_CUT_Y_MM, _CANVAS_X0 + _CANVAS_W_MM, 400, TABLE)
    if scene.board:
        _paint_board(canvas, scene)
    elif not scene.empty:
        _paint_spear(canvas, scene)
    # canvas px -> sheet mm -> camera px
    canvas_to_mm = np.array(
        [[1 / _PX_PER_MM, 0, _CANVAS_X0], [0, 1 / _PX_PER_MM, _CANVAS_Y0], [0, 0, 1]]
    )
    image = cv2.warpPerspective(
        canvas,
        SIM_HOMOGRAPHY @ canvas_to_mm,
        FRAME_SIZE,
        flags=cv2.INTER_AREA,
        borderValue=BACKDROP,
    )
    if scene.blur_px:
        k = scene.blur_px | 1
        image = cv2.GaussianBlur(image, (k, k), 0)
    if scene.brightness != 1.0:
        image = cv2.convertScaleAbs(image, alpha=scene.brightness)
    image.setflags(write=False)
    return image


def render(scene: DemoScene | str, frame_index: int = 0) -> np.ndarray:
    """One deterministic SIMULATED BGR frame (noise depends on scene + index)."""
    if isinstance(scene, str):
        scene = DEMO_SCENES[scene]
    clean = _render_clean(scene)
    seed = zlib.crc32(f"{scene.name}:{frame_index}".encode())
    noise = np.random.default_rng(seed).normal(0.0, scene.noise_sigma, clean.shape)
    image = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.putText(image, "SIMULATED", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    return image


def sheet_mm_to_sim_px(points_mm: np.ndarray) -> np.ndarray:
    """Ground truth: project sheet-mm points (N, 2) into simulated camera pixels."""
    pts = np.asarray(points_mm, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, SIM_HOMOGRAPHY).reshape(-1, 2)


def demo_calibration():
    """A complete SIMULATED calibration: board, swatch ROI and backdrop reference,
    produced by the same code paths the operator uses on real frames."""
    from dataclasses import replace

    from me320_sensing.calibration import calibrate_board, select_swatch, with_swatch
    from me320_sensing.detection import capture_backdrop_reference

    board = render("board")
    cal = calibrate_board(board, camera_name="SIMULATED", simulated=True)
    x0, y0, x1, y1 = SIM_SWATCH_MM
    (u0, v0), (u1, v1) = sheet_mm_to_sim_px([[x0 + 3, y0 + 3], [x1 - 3, y1 - 3]])
    swatch, problems = select_swatch(
        cal, board, (round(u0), round(v0), round(u1 - u0), round(v1 - v0))
    )
    if swatch is None:
        raise RuntimeError(f"demo swatch rejected: {problems}")
    ref, problems = capture_backdrop_reference([render("backdrop", i) for i in range(3)], cal)
    if ref is None:
        raise RuntimeError(f"demo backdrop reference rejected: {problems}")
    return replace(with_swatch(cal, swatch), backdrop_reference=ref)
