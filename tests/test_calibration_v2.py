"""Calibrating against board v2, seen roughly as the mounted camera sees it. SIMULATED."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from me320_sensing import board_v2  # noqa: E402
from me320_sensing.boards import V1, V2, board_for_ids  # noqa: E402
from me320_sensing.calibration import (  # noqa: E402
    BoardCalibration,
    auto_select_swatch,
    calibrate_board,
    draw_calibration_overlay,
    image_to_sheet,
    rectify_board,
    sheet_to_image,
)

RENDER_SCALE = 8.0
W, H = 1280, 720


def mounted_camera_homography() -> np.ndarray:
    """Sheet mm -> image px for a camera rolled 90 degrees with mild perspective.

    World-up is image-right, as on the robot. Scale ~7.5 px/mm low on the board,
    ~6.5 px/mm high up (the camera is not square to the board).
    """
    cx = board_v2.SLOT_CENTER_X_MM
    sheet = np.array(
        [
            [cx - 45, board_v2.height_to_y(50)],
            [cx + 45, board_v2.height_to_y(50)],
            [cx + 45, board_v2.height_to_y(170)],
            [cx - 45, board_v2.height_to_y(170)],
        ],
        np.float32,
    )
    image = np.array([[60, 20], [60, 700], [900, 650], [900, 70]], np.float32)
    return cv2.getPerspectiveTransform(sheet, image).astype(np.float64)


def camera_view(hide_ids=()) -> np.ndarray:
    sheet = board_v2.render_board(RENDER_SCALE)
    for marker_id in hide_ids:  # a hand or clamp over the marker
        x, y = (round(v * RENDER_SCALE) for v in board_v2.MARKERS_MM[marker_id])
        size = round(board_v2.MARKER_SIZE_MM * RENDER_SCALE)
        cv2.rectangle(sheet, (x - 8, y - 8), (x + size + 8, y + size + 8), (200, 200, 200), -1)
    to_px = mounted_camera_homography() @ np.diag([1 / RENDER_SCALE, 1 / RENDER_SCALE, 1])
    view = cv2.warpPerspective(sheet, to_px, (W, H), borderValue=(120, 120, 120))
    view = (view * 0.85).astype(np.uint8)  # real paper is not clipped white
    return cv2.GaussianBlur(view, (0, 0), 1.2)


@pytest.fixture(scope="module")
def view() -> np.ndarray:
    return camera_view()


@pytest.fixture(scope="module")
def cal(view) -> BoardCalibration:
    return calibrate_board(view, camera_index=0, simulated=True)


def test_board_is_recognised_from_its_marker_ids():
    assert board_for_ids([10, 11, 12]) is V2
    assert board_for_ids([0, 1, 2, 3]) is V1
    assert board_for_ids([]) is V1


def test_full_view_calibrates_as_v2(cal):
    assert cal.valid, cal.problems
    assert cal.board == "v2" and cal.spec is V2
    assert sorted(cal.marker_corners_px) == [10, 11, 12, 13, 14, 15]
    assert cal.warnings == ()
    assert cal.reprojection_rms_px < 0.5
    assert 6.0 < cal.px_per_mm_at_spear < 8.0
    assert cal.paper_stats is not None and cal.paper_stats.lab_median[0] > 80


@pytest.mark.parametrize("height_mm", [60.0, 80.0, 82.5, 100.0])
def test_heights_in_the_slot_map_to_the_right_pixels(cal, height_mm):
    point = [[board_v2.SLOT_CENTER_X_MM, board_v2.height_to_y(height_mm)]]
    expected = sheet_to_image(mounted_camera_homography(), point)
    got = sheet_to_image(cal.homography, point)
    assert np.linalg.norm(got - expected) < 1.0  # px; about 0.15 mm at this scale
    back = image_to_sheet(cal.homography, expected)[0]
    assert V2.y_to_height(back[1]) == pytest.approx(height_mm, abs=0.2)


def test_up_in_the_world_is_right_in_the_image(cal):
    cx = board_v2.SLOT_CENTER_X_MM
    low, high = sheet_to_image(
        cal.homography, [[cx, board_v2.height_to_y(60)], [cx, board_v2.height_to_y(100)]]
    )
    assert high[0] - low[0] > 200 and abs(high[1] - low[1]) < 40


def test_one_hidden_row_still_calibrates_with_a_warning():
    partial = calibrate_board(camera_view(hide_ids=(10, 11)))
    assert partial.valid, partial.problems
    assert sorted(partial.marker_corners_px) == [12, 13, 14, 15]
    assert any("only 4 of 6 markers visible" in w for w in partial.warnings)
    point = [[board_v2.SLOT_CENTER_X_MM, board_v2.height_to_y(60.0)]]  # outside the markers
    error = sheet_to_image(partial.homography, point) - sheet_to_image(
        mounted_camera_homography(), point
    )
    assert np.linalg.norm(error) < 3.0


def test_too_few_markers_is_rejected():
    bad = calibrate_board(camera_view(hide_ids=(10, 11, 12)))
    assert not bad.valid and bad.board == "v2" and bad.homography is None
    assert any("only 3 of 6 markers visible" in p for p in bad.problems)


def test_markers_on_one_side_only_are_rejected():
    bad = calibrate_board(camera_view(hide_ids=(11, 13, 15)))
    assert not bad.valid
    assert any("on the right of the slot" in p for p in bad.problems)


def test_black_square_is_sampled_automatically(cal, view):
    sample, problems = auto_select_swatch(cal, view)
    assert sample is not None, problems
    assert sample.stats.lab_median[0] < 15  # printed black in the simulation
    x0, y0, x1, y1 = board_v2.SWATCH_RECT_MM
    for px, py in sample.roi_mm:  # the sampled box lies inside the printed square
        assert x0 < px < x1 and y0 < py < y1


def test_v1_calibration_cannot_auto_select_a_swatch():
    v1_like = BoardCalibration(True, (), (), W, H, homography=np.eye(3), board="v1")
    sample, problems = auto_select_swatch(v1_like, np.zeros((H, W, 3), np.uint8))
    assert sample is None and "drag a box" in problems[0]


def test_save_and_load_keep_the_board(cal):
    loaded = BoardCalibration.from_dict(cal.to_dict())
    assert loaded.board == "v2" and loaded.valid
    assert cal.to_dict()["board"]["spear_zero_y_mm"] == board_v2.ZERO_Y_MM


def test_files_saved_before_v2_load_as_v1(cal):
    data = cal.to_dict()
    del data["board"]["name"]
    assert BoardCalibration.from_dict(data).board == "v1"


def test_unknown_board_name_is_not_trusted(cal):
    data = cal.to_dict()
    data["board"]["name"] = "v9"
    loaded = BoardCalibration.from_dict(data)
    assert not loaded.valid and any("unknown board" in p for p in loaded.problems)


def test_overlay_and_rectified_view_draw_for_v2(cal, view):
    overlay = draw_calibration_overlay(view, cal)
    assert overlay.shape == view.shape and not np.array_equal(overlay, view)
    flat = rectify_board(view, cal, px_per_mm=3.0)
    assert flat.shape[:2] == (round(board_v2.CUT_Y_MM * 3), round(board_v2.SHEET_WIDTH_MM * 3))


def barrel(image: np.ndarray, k: float) -> np.ndarray:
    """Radial lens distortion, which a homography cannot absorb."""
    h, w = image.shape[:2]
    yy, xx = np.indices((h, w), np.float32)
    x, y = (xx - w / 2) / w, (yy - h / 2) / w
    f = 1 + k * (x * x + y * y)
    return cv2.remap(
        image, x * f * w + w / 2, y * f * w + h / 2, cv2.INTER_LINEAR, borderValue=(120, 120, 120)
    )


def test_fit_quality_is_judged_in_millimetres_at_close_range():
    """Seen on the robot 2026-11-26: RMS 2.9 px at 7.2 px/mm is 0.4 mm, good enough.

    The pixel limits were set for the v1 board at ~2.5 px/mm, where 1.5 px is 0.6 mm.
    """
    cal = calibrate_board(barrel(camera_view(), 0.8))
    assert cal.reprojection_rms_px > 2.5  # would fail the old pixel-only limit
    assert cal.reprojection_rms_mm < 0.6
    assert cal.valid, cal.problems


def test_a_badly_fitting_board_is_still_rejected():
    cal = calibrate_board(barrel(camera_view(), 3.0))
    assert not cal.valid
    assert any("reprojection RMS" in p and "mm" in p for p in cal.problems)
