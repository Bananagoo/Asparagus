"""Board v2 layout and drawing: offline, offscreen Qt, no camera."""

import os
import shutil
import subprocess

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from me320_sensing import board_v2 as b  # noqa: E402

# Window of the sheet the mounted camera saw on 2026-11-26, as spear heights (mm) and
# width (mm). Deliberately a little smaller than measured (45-235 mm, ~100 mm wide).
VIEW_MIN_HEIGHT_MM = 48.0
VIEW_MAX_HEIGHT_MM = 225.0
VIEW_WIDTH_MM = 95.0


def test_heights_are_referenced_to_the_table():
    assert b.CUT_Y_MM - b.ZERO_Y_MM == 37.0
    assert b.height_to_y(0) == b.ZERO_Y_MM
    assert b.height_to_y(80) == b.ZERO_Y_MM - 80
    assert b.y_to_height(b.height_to_y(82.5)) == pytest.approx(82.5)


def test_six_markers_with_ids_distinct_from_v1():
    assert sorted(b.MARKERS_MM) == [10, 11, 12, 13, 14, 15]


def test_markers_flank_the_slot_symmetrically():
    slot_left = b.SLOT_CENTER_X_MM - b.SLOT_WIDTH_MM / 2
    slot_right = b.SLOT_CENTER_X_MM + b.SLOT_WIDTH_MM / 2
    for marker_id, (x, _y) in b.MARKERS_MM.items():
        if marker_id % 2 == 0:
            assert x + b.MARKER_SIZE_MM + b.MARKER_QUIET_MM <= slot_left
        else:
            assert x - b.MARKER_QUIET_MM >= slot_right
    for left_id in (10, 12, 14):
        (lx, ly), (rx, ry) = b.MARKERS_MM[left_id], b.MARKERS_MM[left_id + 1]
        assert ly == ry
        assert b.SLOT_CENTER_X_MM - (lx + b.MARKER_SIZE_MM) == rx - b.SLOT_CENTER_X_MM


def test_markers_bracket_the_60_to_100_mm_measuring_band():
    heights = [b.y_to_height(y) for _, y in b.MARKERS_MM.values()]
    assert min(heights) - b.MARKER_SIZE_MM <= 60.0
    assert max(heights) >= 100.0


def test_markers_and_swatch_keep_clear_of_each_other():
    rects = [(x, y, x + b.MARKER_SIZE_MM, y + b.MARKER_SIZE_MM) for x, y in b.MARKERS_MM.values()]
    rects.append(b.SWATCH_RECT_MM)
    for i, (ax0, ay0, ax1, ay1) in enumerate(rects):
        for bx0, by0, bx1, by1 in rects[i + 1 :]:
            gap_x = max(bx0 - ax1, ax0 - bx1)
            gap_y = max(by0 - ay1, ay0 - by1)
            assert max(gap_x, gap_y) >= b.MARKER_QUIET_MM


def test_required_area_fits_inside_the_mounted_camera_view():
    x0, y0, x1, y1 = b.required_view_rect_mm()
    assert x1 - x0 <= VIEW_WIDTH_MM - 20.0  # at least 10 mm of slack on each side
    assert b.y_to_height(y1) >= VIEW_MIN_HEIGHT_MM
    assert b.y_to_height(y0) <= VIEW_MAX_HEIGHT_MM
    assert x0 > 0 and x1 < b.SHEET_WIDTH_MM and y0 > 0 and y1 < b.CUT_Y_MM


def test_slot_is_the_9_mm_spear_plus_2_mm_each_side():
    assert b.SPEAR_WIDTH_MM == 9.0
    assert b.SLOT_WIDTH_MM == 13.0


def test_everything_printed_fits_a4_and_letter_with_printer_margins():
    scale = 4.0
    ink = np.argwhere(b.render_board(scale).min(axis=2) < 250) / scale  # (y, x) in mm
    (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
    assert x0 >= 8 and x1 <= b.SHEET_WIDTH_MM - 8
    assert y0 >= 15 and y1 <= 279.4 - 15  # Letter is the shorter page


def test_swatch_is_printed_solid_black():
    scale = 8.0
    x0, y0, x1, y1 = (round(v * scale) for v in b.SWATCH_RECT_MM)
    patch = b.render_board(scale)[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2]
    assert patch.max() == 0


def test_swatch_is_15_mm_and_above_the_top_markers():
    x0, y0, x1, y1 = b.SWATCH_RECT_MM
    assert (x1 - x0, y1 - y0) == (15.0, 15.0)
    assert (x0 + x1) / 2 == b.SLOT_CENTER_X_MM
    assert y1 < min(y for _, y in b.MARKERS_MM.values())


def _detect(image: np.ndarray) -> dict[int, np.ndarray]:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel(), strict=True)}


def test_rendered_markers_decode_at_their_layout_positions():
    scale = 8.0
    found = _detect(b.render_board(scale))
    assert sorted(found) == sorted(b.MARKERS_MM)
    for marker_id, corners_px in found.items():
        error_mm = np.abs(corners_px / scale - b.marker_corners_mm(marker_id)).max()
        assert error_mm < 0.3, f"marker {marker_id} is {error_mm:.2f} mm off"


def test_markers_decode_at_the_mounted_camera_scale_and_roll():
    # ~6.5 px/mm, rolled 90 degrees, mildly blurred: roughly what the C270 delivers.
    sheet = b.render_board(6.5)
    view = cv2.GaussianBlur(cv2.rotate(sheet, cv2.ROTATE_90_CLOCKWISE), (0, 0), 1.5)
    assert sorted(_detect(view)) == sorted(b.MARKERS_MM)


@pytest.mark.skipif(shutil.which("sips") is None, reason="needs macOS sips to rasterise PDFs")
def test_pdf_page_content_is_at_true_size(tmp_path):
    """Rasterise the real PDF and measure it: markers and the 50 mm bar in millimetres."""
    scale = 8.0
    pdf, png = b.write_pdf(tmp_path / "board.pdf"), tmp_path / "board.png"
    subprocess.run(
        ["sips", "-s", "format", "png", "-Z", str(round(297 * scale)), str(pdf), "--out", str(png)],
        check=True,
        capture_output=True,
    )
    rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)  # sips leaves the page transparent
    alpha = rgba[..., 3:].astype(np.float32) / 255
    image = (rgba[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    assert image.shape[0] == round(297 * scale)
    assert abs(image.shape[1] - 210 * scale) <= 1  # A4 aspect ratio, to the pixel

    found = _detect(image)
    assert sorted(found) == sorted(b.MARKERS_MM)
    for marker_id, corners_px in found.items():
        error_mm = np.abs(corners_px / scale - b.marker_corners_mm(marker_id)).max()
        assert error_mm < 0.3, f"marker {marker_id} is {error_mm:.2f} mm off in the PDF"

    # Measure between the bar's end ticks, 2 mm above the bar (clear of its "50 mm" label).
    tick_row = round((b.height_to_y(b.PRINT_CHECK_BAR_HEIGHT_MM) - 2.0) * scale)
    bar_x0 = b.SLOT_CENTER_X_MM - b.PRINT_CHECK_BAR_MM / 2
    span = image[tick_row, round((bar_x0 - 2) * scale) : round((bar_x0 + 52) * scale)]
    dark = np.where(span.max(axis=1) < 128)[0]
    left, right = dark[dark < 4 * scale], dark[dark > 48 * scale]
    assert (right.mean() - left.mean()) / scale == pytest.approx(50.0, abs=0.2)


def test_pdf_is_a4_at_true_size(tmp_path):
    path = b.write_pdf(tmp_path / "board.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    import re

    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    assert box, "no MediaBox in the PDF"
    width_pt, height_pt = float(box.group(3)), float(box.group(4))
    assert width_pt == pytest.approx(210 / 25.4 * 72, abs=1.0)
    assert height_pt == pytest.approx(297 / 25.4 * 72, abs=1.0)
