"""Measuring spears with board v2 as the mounted camera sees them. SIMULATED frames:
the spear is drawn in the board plane, so these check the code, not real accuracy."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from me320_sensing import board_v2  # noqa: E402
from me320_sensing.calibration import auto_select_swatch, calibrate_board, with_swatch  # noqa: E402
from me320_sensing.detection import analyze_burst, capture_backdrop_reference  # noqa: E402
from me320_sensing.models import ColorClass, Decision  # noqa: E402
from test_calibration_v2 import RENDER_SCALE, H, W, mounted_camera_homography  # noqa: E402

BLACK = (22, 22, 22)
GREEN = (60, 150, 60)
PAPER = (217, 217, 217)


def scene(
    spear_height_mm: float | None = None,
    color=BLACK,
    offset_mm: float = 0.0,
    board: bool = True,
    noise_seed: int = 0,
) -> np.ndarray:
    """Camera frame: the board (or a plain backdrop) with an optional 9 mm spear."""
    s = RENDER_SCALE
    if board:
        sheet = (board_v2.render_board(s) * 0.85).astype(np.uint8)
    else:
        size = (round(board_v2.SHEET_HEIGHT_MM * s), round(board_v2.SHEET_WIDTH_MM * s), 3)
        sheet = np.full(size, PAPER, np.uint8)
    if spear_height_mm is not None:
        cx = (board_v2.SLOT_CENTER_X_MM + offset_mm) * s
        half = board_v2.SPEAR_WIDTH_MM / 2 * s
        tip = board_v2.height_to_y(spear_height_mm) * s
        shoulder = tip + 6 * s  # pointed tip, 6 mm long
        bottom = board_v2.height_to_y(-30) * s  # well below anything the camera sees
        outline = np.array(
            [[cx, tip], [cx + half, shoulder], [cx + half, bottom], [cx - half, bottom],
             [cx - half, shoulder]]
        )  # fmt: skip
        cv2.fillPoly(sheet, [np.round(outline * 16).astype(np.int32)], color, cv2.LINE_AA, 4)
    to_px = mounted_camera_homography() @ np.diag([1 / s, 1 / s, 1])
    view = cv2.warpPerspective(sheet, to_px, (W, H), borderValue=(120, 120, 120))
    view = cv2.GaussianBlur(view, (0, 0), 1.2).astype(np.float32)
    view += np.random.default_rng(noise_seed).normal(0, 1.5, view.shape)
    return np.clip(view, 0, 255).astype(np.uint8)


def burst(**kwargs) -> list[np.ndarray]:
    return [scene(noise_seed=i, **kwargs) for i in range(5)]


@pytest.fixture(scope="module")
def cal():
    board = scene()
    c = calibrate_board(board, simulated=True)
    assert c.valid, c.problems
    swatch, problems = auto_select_swatch(c, board)
    assert swatch is not None, problems
    reference, problems = capture_backdrop_reference([board], with_swatch(c, swatch))
    assert reference is not None, problems
    return replace(with_swatch(c, swatch), backdrop_reference=reference)


def test_backdrop_reference_is_allowed_with_the_board_still_in_view(cal):
    assert cal.backdrop_reference.lab_median[0] > 70


@pytest.mark.parametrize("true_height", [60.0, 77.5, 80.0, 82.5, 92.5, 100.0])
def test_tip_height_is_measured_from_the_table_datum(cal, true_height):
    result = analyze_burst(burst(spear_height_mm=true_height), cal)
    assert result.height is not None, result.decision.reasons
    assert result.height.height_mm == pytest.approx(true_height, abs=0.5)
    assert result.base_source == "37 mm datum"


def test_long_black_spear_is_eligible(cal):
    result = analyze_burst(burst(spear_height_mm=92.5), cal)
    assert result.color.color is ColorClass.BLACK
    assert result.decision.decision is Decision.ELIGIBLE, result.decision.reasons


@pytest.mark.parametrize("true_height", [77.5, 80.0])
def test_short_black_spear_is_never_eligible(cal, true_height):
    result = analyze_burst(burst(spear_height_mm=true_height), cal)
    assert result.color.color is ColorClass.BLACK
    assert result.decision.decision is Decision.REJECT


def test_long_green_spear_is_not_black(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, color=GREEN), cal)
    assert result.color.color is ColorClass.NON_BLACK
    assert result.decision.decision is Decision.REJECT


def test_no_spear_reports_none_found(cal):
    result = analyze_burst(burst(), cal)
    assert result.height is None
    assert result.decision.decision is Decision.UNKNOWN
    assert "no spear" in result.decision.reasons[0]


def test_printed_black_square_is_not_mistaken_for_a_spear(cal):
    assert analyze_burst(burst(), cal).height is None  # the square is in the search column


def test_works_with_the_board_removed(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, board=False), cal)
    assert result.height.height_mm == pytest.approx(92.5, abs=0.5)
    assert result.color.color is ColorClass.BLACK


def test_spear_off_the_slot_centre_is_measured_but_flagged(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, offset_mm=3.5), cal)
    assert result.height.height_mm == pytest.approx(92.5, abs=0.5)
    assert result.x_mm == pytest.approx(board_v2.SLOT_CENTER_X_MM + 3.5, abs=0.5)
    assert any("right of the slot centre" in w for w in result.height.warnings)


def test_spear_in_the_slot_is_not_flagged(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, offset_mm=1.0), cal)
    assert not any("slot centre" in w for w in result.height.warnings)


# ---- the slot is a guide for picking, not a condition for measuring


def test_spear_far_from_the_slot_is_still_measured_and_its_offset_reported(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, offset_mm=25.0, board=False), cal)
    assert result.height is not None, result.decision.reasons
    assert result.height.height_mm == pytest.approx(92.5, abs=0.7)
    assert result.color.color is ColorClass.BLACK
    assert result.slot_offset_mm == pytest.approx(25.0, abs=0.7)
    assert result.decision.decision is Decision.ELIGIBLE, result.decision.reasons


def test_spear_left_of_the_slot_is_measured_too(cal):
    result = analyze_burst(burst(spear_height_mm=77.5, offset_mm=-30.0, board=False), cal)
    assert result.height.height_mm == pytest.approx(77.5, abs=0.7)
    assert result.slot_offset_mm == pytest.approx(-30.0, abs=0.7)


def test_spear_between_slot_and_markers_is_measured_with_the_board_in_view(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, offset_mm=10.0), cal)
    assert result.height.height_mm == pytest.approx(92.5, abs=0.7)
    assert result.slot_offset_mm == pytest.approx(10.0, abs=0.7)


def test_spear_in_front_of_a_marker_is_measured_when_its_tip_is_clear_of_it(cal):
    # Offset 24 mm puts the spear over the right-hand markers; a tip at 80 mm lies in
    # the white gap between the bottom marker (58-74 mm) and the middle one (85-101).
    result = analyze_burst(burst(spear_height_mm=80.0, offset_mm=24.0), cal)
    assert result.height.height_mm == pytest.approx(80.0, abs=0.7)
    assert not any("marker" in w for w in result.height.warnings)


def test_black_tip_hidden_against_a_black_marker_is_flagged(cal):
    result = analyze_burst(burst(spear_height_mm=92.5, offset_mm=24.0), cal)
    assert result.height is not None
    assert any("marker" in w for w in result.height.warnings)


def test_aligned_spear_reports_a_small_offset(cal):
    result = analyze_burst(burst(spear_height_mm=92.5), cal)
    assert abs(result.slot_offset_mm) < 0.5
