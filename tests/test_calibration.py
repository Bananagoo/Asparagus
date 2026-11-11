import numpy as np
import pytest

from me320_sensing import config
from me320_sensing.calibration import (
    REFERENCE_LINES_Y_MM,
    marker_corners_mm,
    sheet_y_to_spear_height,
    sheet_y_to_table_z,
    spear_height_to_sheet_y,
    table_z_to_sheet_y,
)


def test_spec_line_positions():
    assert spear_height_to_sheet_y(0.0) == config.SPEAR_ZERO_Y_MM == 228.0
    assert spear_height_to_sheet_y(80.0) == config.THRESHOLD_Y_MM == 148.0
    assert spear_height_to_sheet_y(100.0) == config.MAX_REFERENCE_Y_MM == 128.0


def test_zero_is_table_plus_37():
    assert sheet_y_to_table_z(config.SPEAR_ZERO_Y_MM) == config.SPEAR_BASE_ABOVE_TABLE_MM == 37.0
    assert sheet_y_to_table_z(config.SHEET_CUT_Y_MM) == 0.0
    assert sheet_y_to_table_z(config.THRESHOLD_Y_MM) == 117.0
    assert sheet_y_to_table_z(config.MAX_REFERENCE_Y_MM) == 137.0


@pytest.mark.parametrize("v", [0.0, 37.0, 77.5, 80.0, 82.5, 100.0])
def test_conversions_round_trip(v):
    assert table_z_to_sheet_y(sheet_y_to_table_z(v)) == v
    assert sheet_y_to_spear_height(spear_height_to_sheet_y(v)) == v


def test_reference_lines():
    assert sorted(REFERENCE_LINES_Y_MM.values()) == [128.0, 148.0, 228.0]


def test_marker_corners_match_pdf():
    # Values verified by rasterising the PDF and decoding it with OpenCV ArUco.
    np.testing.assert_allclose(marker_corners_mm(0), [[18, 29], [42, 29], [42, 53], [18, 53]])
    np.testing.assert_allclose(
        marker_corners_mm(3), [[168, 219], [192, 219], [192, 243], [168, 243]]
    )


def test_marker_corners_are_clockwise_squares_inside_sheet():
    for marker_id in config.ARUCO_MARKERS_MM:
        c = marker_corners_mm(marker_id)
        sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
        np.testing.assert_allclose(sides, config.ARUCO_MARKER_SIZE_MM)
        assert (c[:, 0] >= 0).all() and (c[:, 0] <= config.SHEET_WIDTH_MM).all()
        # Markers must stay on the board that remains after cutting.
        assert (c[:, 1] >= 0).all() and (c[:, 1] < config.SHEET_CUT_Y_MM).all()


def test_unknown_marker_id_raises():
    with pytest.raises(KeyError):
        marker_corners_mm(7)
