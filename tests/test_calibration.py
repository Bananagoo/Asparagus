import json
from dataclasses import replace

import numpy as np
import pytest

from me320_sensing import config
from me320_sensing.calibration import (
    REFERENCE_LINES_Y_MM,
    calibrate_board,
    draw_calibration_overlay,
    fit_board_homography,
    image_to_sheet,
    load_calibration,
    marker_corners_mm,
    rectify_board,
    save_calibration,
    select_swatch,
    sheet_to_image,
    sheet_y_to_spear_height,
    sheet_y_to_table_z,
    spear_height_to_sheet_y,
    table_z_to_sheet_y,
    with_swatch,
)
from me320_sensing.demo import (
    DEMO_SCENES,
    SIM_HOMOGRAPHY,
    SIM_SWATCH_MM,
    render,
    sheet_mm_to_sim_px,
)
from me320_sensing.storage import StorageError

# ============================================================ pure geometry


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


# ============================================================ board calibration


@pytest.fixture(scope="module")
def board_image():
    return render("board")


@pytest.fixture(scope="module")
def good_cal(board_image):
    return calibrate_board(board_image, camera_index=0, simulated=True)


def board_variant(**changes) -> np.ndarray:
    return render(replace(DEMO_SCENES["board"], **changes))


def test_simulated_board_calibrates(good_cal):
    assert good_cal.valid, good_cal.problems
    assert sorted(good_cal.marker_corners_px) == [0, 1, 2, 3]
    assert good_cal.reprojection_rms_px < 0.6
    assert good_cal.reprojection_rms_mm < 0.25
    assert 2.4 < good_cal.px_per_mm_at_spear < 2.8  # demo is ~2.6 px/mm
    assert good_cal.paper_stats.lab_median[0] > 85  # white paper
    assert not good_cal.ready_for_detection  # swatch not selected yet


@pytest.mark.parametrize("label", list(REFERENCE_LINES_Y_MM))
def test_reference_lines_land_on_ground_truth(good_cal, label):
    y = REFERENCE_LINES_Y_MM[label]
    pts = [[40, y], [105, y], [170, y]]
    np.testing.assert_allclose(
        sheet_to_image(good_cal.homography, pts), sheet_mm_to_sim_px(pts), atol=0.5
    )


def test_image_to_sheet_inverts(good_cal):
    pts = np.array([[105.0, 148.0], [60.0, 228.0], [150.0, 128.0]])
    back = image_to_sheet(good_cal.homography, sheet_to_image(good_cal.homography, pts))
    np.testing.assert_allclose(back, pts, atol=1e-9)


def test_missing_marker_rejected():
    cal = calibrate_board(board_variant(marker_ids=(0, 1, 2, None)))
    assert not cal.valid
    assert cal.homography is None
    assert any("missing marker ID(s) [3]" in p for p in cal.problems)


def test_blank_image_rejected():
    cal = calibrate_board(np.full((720, 1280, 3), 200, np.uint8))
    assert not cal.valid
    assert any("[0, 1, 2, 3]" in p for p in cal.problems)


def test_wrong_marker_ids_rejected():
    cal = calibrate_board(board_variant(marker_ids=(7, 1, 2, 3)))
    assert not cal.valid
    assert any("missing marker ID(s) [0]" in p for p in cal.problems)
    assert any("[7]" in w for w in cal.warnings)


def test_duplicate_marker_ids_rejected():
    cal = calibrate_board(board_variant(marker_ids=(0, 1, 1, 3)))
    assert not cal.valid
    assert any("seen more than once" in p for p in cal.problems)


def test_wrong_marker_size_rejected_by_reprojection():
    # Board regenerated with 30 mm markers at the same top-left positions: the
    # 16 corners no longer fit one homography with the 24 mm model.
    cal = calibrate_board(board_variant(marker_size_mm=30.0))
    assert not cal.valid
    assert any("reprojection" in p for p in cal.problems)


def test_uniform_print_scale_is_not_detectable():
    """Documents a real limitation: a board printed at 94% ('fit to page') is a
    perfectly consistent smaller board, so the fit is flawless yet every mm is
    6% wrong. Only a ruler check of the 50 mm bar catches this."""
    corners = {i: sheet_mm_to_sim_px(marker_corners_mm(i) * 0.94) for i in config.ARUCO_MARKERS_MM}
    homography, residuals = fit_board_homography(corners)
    assert residuals.max() < 1e-3  # a perfect fit (float rounding only)
    measured = image_to_sheet(homography, sheet_mm_to_sim_px([[105.0, 148.0 * 0.94]]))[0]
    assert measured[1] == pytest.approx(148.0)  # but the true point was at 139.1 mm


def test_markers_too_small_rejected(board_image):
    import cv2

    tiny = cv2.resize(board_image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    cal = calibrate_board(tiny)
    assert not cal.valid


def test_compatibility_checks(good_cal):
    assert good_cal.compatibility_problems(1280, 720, 0) == []
    assert "640x480" in good_cal.compatibility_problems(640, 480, 0)[0]
    assert "camera 0" in good_cal.compatibility_problems(1280, 720, 1)[0]


def test_overlay_and_rectified_view(board_image, good_cal):
    before = board_image.copy()
    out = draw_calibration_overlay(board_image, good_cal)
    assert out.shape == board_image.shape and not np.array_equal(out, board_image)
    np.testing.assert_array_equal(board_image, before)  # input untouched
    view = rectify_board(board_image, good_cal, px_per_mm=3.0)
    assert view.shape == (round(265 * 3), round(210 * 3), 3)
    # Centre of marker 0's top-left black border cell is dark in the rectified view.
    assert view[round(31 * 3), round(20 * 3)].max() < 80


# ============================================================ black-PLA swatch


def roi_from_mm(x0, y0, x1, y1):
    (u0, v0), (u1, v1) = sheet_mm_to_sim_px([[x0, y0], [x1, y1]])
    return (round(u0), round(v0), round(u1 - u0), round(v1 - v0))


def test_valid_swatch_selection(board_image, good_cal):
    x0, y0, x1, y1 = SIM_SWATCH_MM
    sample, problems = select_swatch(
        good_cal, board_image, roi_from_mm(x0 + 3, y0 + 3, x1 - 3, y1 - 3)
    )
    assert problems == []
    assert sample.stats.lab_median[0] < 20  # dark
    assert sample.stats.saturated_fraction == 0.0
    assert with_swatch(good_cal, sample).ready_for_detection


@pytest.mark.parametrize(
    ("roi_mm", "message"),
    [
        ((95, 135, 115, 145), "above the 100 mm reference line"),  # between 80 and 100 lines
        ((20, 31, 40, 50), "overlaps marker 0"),
        ((150, 60, 170, 75), "too bright for black PLA"),  # blank paper
        ((88, 78, 110, 100), "not uniform"),  # half swatch, half paper
    ],
)
def test_invalid_swatch_selections(board_image, good_cal, roi_mm, message):
    sample, problems = select_swatch(good_cal, board_image, roi_from_mm(*roi_mm))
    assert sample is None
    assert any(message in p for p in problems), problems


@pytest.mark.parametrize(
    ("roi", "message"),
    [
        ((1270, 10, 40, 40), "outside the image"),
        ((-5, 10, 40, 40), "outside the image"),
        ((600, 250, 8, 8), "too small"),
        ((600, 250, 0, 10), "empty"),
    ],
)
def test_swatch_roi_bounds(board_image, good_cal, roi, message):
    sample, problems = select_swatch(good_cal, board_image, roi)
    assert sample is None and message in problems[0]


def test_swatch_with_glare_rejected(board_image, good_cal):
    img = board_image.copy()
    x, y, w, h = roi_from_mm(95, 85, 115, 101)
    img[y : y + h // 3, x : x + w] = 255  # specular highlight across a third of it
    sample, problems = select_swatch(good_cal, img, (x, y, w, h))
    assert sample is None
    assert any("glare" in p for p in problems)


def test_swatch_requires_valid_calibration(board_image):
    bad = calibrate_board(board_variant(marker_ids=(0, 1, 2, None)))
    sample, problems = select_swatch(bad, board_image, (600, 250, 40, 40))
    assert sample is None and "calibrate the board" in problems[0]


# ============================================================ save / load


def test_save_load_round_trip(tmp_path, board_image, good_cal):
    sample, _ = select_swatch(good_cal, board_image, roi_from_mm(95, 85, 115, 101))
    cal = with_swatch(good_cal, sample)
    path = save_calibration(cal, tmp_path / "cal" / "board_calibration.json")
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert data["lens_intrinsics"] is None
    assert data["simulated"] is True
    assert len(data["limitations"]) == 3

    loaded = load_calibration(path)
    assert loaded.valid and loaded.ready_for_detection
    np.testing.assert_allclose(loaded.homography, cal.homography)
    assert loaded.swatch == cal.swatch
    assert loaded.paper_stats == cal.paper_stats
    assert (loaded.image_width, loaded.image_height, loaded.camera_index) == (1280, 720, 0)
    for i in cal.marker_corners_px:
        np.testing.assert_allclose(loaded.marker_corners_px[i], cal.marker_corners_px[i])


def test_load_rejects_wrong_schema(tmp_path, good_cal):
    path = save_calibration(good_cal, tmp_path / "c.json")
    data = json.loads(path.read_text())
    data["schema_version"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(StorageError, match="schema"):
        load_calibration(path)


def test_load_downgrades_tampered_file(tmp_path, good_cal):
    path = save_calibration(good_cal, tmp_path / "c.json")
    data = json.loads(path.read_text())
    data["homography_mm_to_px"] = [[1, 0], [0, 1]]  # malformed
    path.write_text(json.dumps(data))
    loaded = load_calibration(path)
    assert not loaded.valid and loaded.homography is None


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"schema_version": 1}'])
def test_load_rejects_corrupt_files(tmp_path, content):
    path = tmp_path / "c.json"
    path.write_text(content)
    with pytest.raises(StorageError):
        load_calibration(path)


def test_load_missing_file(tmp_path):
    with pytest.raises(StorageError, match="not found"):
        load_calibration(tmp_path / "nope.json")


def test_sim_homography_is_the_ground_truth(good_cal):
    # Sanity: the fitted H matches the renderer's H up to scale.
    fitted = good_cal.homography / good_cal.homography[2, 2]
    truth = SIM_HOMOGRAPHY / SIM_HOMOGRAPHY[2, 2]
    np.testing.assert_allclose(fitted, truth, rtol=0.02, atol=0.02)


def test_calibrate_image_cli(tmp_path, board_image, capsys):
    import cv2

    from me320_sensing.main import main

    good = tmp_path / "board.png"
    cv2.imwrite(str(good), board_image)
    assert main(["--calibrate-image", str(good)]) == 0
    assert "CALIBRATION VALID" in capsys.readouterr().out
    assert (tmp_path / "board_calibration.png").is_file()
    assert (tmp_path / "board_rectified.png").is_file()

    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((720, 1280, 3), 200, np.uint8))
    assert main(["--calibrate-image", str(blank)]) == 2
    assert "CALIBRATION INVALID" in capsys.readouterr().out
