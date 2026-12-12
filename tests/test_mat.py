"""Calibration mat layout and drawing: offline, offscreen Qt, no camera."""

import os
import re
import shutil
import subprocess

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from me320_sensing import board_v2 as v2  # noqa: E402
from me320_sensing import mat as m  # noqa: E402

SCALE = 6.0  # px/mm, roughly what the camera delivers
LETTER_HEIGHT_MM = 279.4


def _marker_rect(marker_id):
    x, y = m.MARKERS_MM[marker_id]
    return (x, y, x + m.MARKER_SIZE_MM, y + m.MARKER_SIZE_MM)


def _grow(rect, by):
    x0, y0, x1, y1 = rect
    return (x0 - by, y0 - by, x1 + by, y1 + by)


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _tick_rects(k):
    """Bounding boxes of the drawn ticks in both margins."""
    rects = []
    for d, y in m.tick_positions(k):
        length = m.PICKED_TICK_LENGTH_MM if d == m.PICKED_OFFSET_MM else m.TICK_LENGTH_MM
        w = m.PICKED_TICK_WIDTH_MM if d == m.PICKED_OFFSET_MM else m.TICK_WIDTH_MM
        lx0, rx1 = m.LEFT_MARGIN_MM[0], m.RIGHT_MARGIN_MM[1]
        rects.append((lx0, y - w / 2, lx0 + length, y + w / 2))
        rects.append((rx1 - length, y - w / 2, rx1, y + w / 2))
    return rects


def _line_rects():
    h = m.LINE_WIDTH_MM / 2
    return [
        (x0, m.LINE_Y_MM - h, x1, m.LINE_Y_MM + h)
        for x0, x1 in (m.LEFT_MARGIN_MM, m.RIGHT_MARGIN_MM)
    ]


def _detect(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel(), strict=True)}


def test_marker_ids_are_20_to_25_and_disjoint_from_older_boards():
    assert sorted(m.MARKERS_MM) == [20, 21, 22, 23, 24, 25]
    older = set(range(4)) | set(v2.MARKERS_MM)
    assert older.isdisjoint(m.MARKERS_MM)


def test_marker_layout_columns_and_rows():
    assert m.MARKERS_MM[20] == (3.0, 22.0)
    assert m.MARKERS_MM[21] == (65.0, 22.0)
    assert m.MARKERS_MM[22] == (3.0, 66.0)
    assert m.MARKERS_MM[25] == (65.0, 104.0)
    assert m.MARKER_SIZE_MM == 12.0


def test_rendered_markers_decode_at_their_layout_positions():
    found = _detect(m.render_mat(SCALE))
    assert sorted(found) == sorted(m.MARKERS_MM)
    for marker_id, corners_px in found.items():
        error_mm = np.abs(corners_px / SCALE - m.marker_corners_mm(marker_id)).max()
        assert error_mm < 0.3, f"marker {marker_id} is {error_mm:.2f} mm off"


def test_spear_zone_is_uniform_grey_and_nothing_else():
    image = m.render_mat(SCALE)
    x0, y0, x1, y1 = (
        round((v + s * 0.5) * SCALE) for v, s in zip(m.SPEAR_ZONE_MM, (1, 1, -1, -1), strict=True)
    )
    zone = image[y0:y1, x0:x1].astype(int)
    assert zone.size > 0
    assert np.abs(zone - m.SPEAR_ZONE_GREY).max() <= 3


def test_printed_things_do_not_overlap_each_other_or_the_zone():
    zone = m.SPEAR_ZONE_MM
    outline = (0.0, 0.0, *m.OUTLINE_MM)
    items = {f"marker {i}": _marker_rect(i) for i in m.MARKERS_MM}
    items |= {f"chip {i}": r for i, r in enumerate(m.CHIP_BOXES_MM)}
    items |= {f"line {i}": r for i, r in enumerate(_line_rects())}
    for k in (1.0, 1.25, 1.5):
        items |= {f"tick {k} {i}": r for i, r in enumerate(_tick_rects(k))}
    for name, r in items.items():
        assert not _overlap(r, zone), name
        assert r[0] >= 0 and r[1] >= 0 and r[2] <= outline[2] and r[3] <= outline[3], name
    markers = [(n, r) for n, r in items.items() if n.startswith("marker")]
    others = [(n, r) for n, r in items.items() if not n.startswith("marker")]
    for _, mr in markers:
        for name, r in others:
            assert not _overlap(_grow(mr, m.MARKER_QUIET_MM), r), name
    rects = list(m.CHIP_BOXES_MM) + [r for _, r in markers] + _line_rects()
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert not _overlap(a, b)


def test_marker_quiet_zones_are_white():
    image = m.render_mat(SCALE)
    q = m.MARKER_QUIET_MM
    for marker_id in m.MARKERS_MM:
        x0, y0, x1, y1 = _marker_rect(marker_id)
        mask = np.zeros(image.shape[:2], bool)
        outer = [round(v * SCALE) for v in (x0 - q, y0 - q, x1 + q, y1 + q)]
        inner = [round(v * SCALE) for v in (x0 - 0.3, y0 - 0.3, x1 + 0.3, y1 + 0.3)]
        mask[outer[1] : outer[3], outer[0] : outer[2]] = True
        mask[inner[1] : inner[3], inner[0] : inner[2]] = False
        assert image[mask].min() == 255, f"marker {marker_id} quiet zone is not white"


def test_reference_line_is_in_both_margins_at_line_y():
    image = m.render_mat(SCALE)
    for x_mm in (m.LEFT_MARGIN_MM[1] - 1, m.RIGHT_MARGIN_MM[0] + 1):  # clear of labels
        column = image[:, round(x_mm * SCALE)].min(axis=1)
        dark = np.where(column < 128)[0]
        near = dark[np.abs(dark / SCALE - m.LINE_Y_MM) < 3]
        assert near.size > 0
        assert (near.mean() + 0.5) / SCALE == pytest.approx(m.LINE_Y_MM, abs=0.15)
        assert (near.max() - near.min() + 1) / SCALE == pytest.approx(m.LINE_WIDTH_MM, abs=0.3)


def test_tick_positions_follow_magnification():
    assert m.tick_positions(1.0) == [(d, m.LINE_Y_MM - d) for d in m.TICK_OFFSETS_MM]
    got = m.tick_positions(1.5)
    assert got
    for d, y in got:
        assert y == pytest.approx(m.LINE_Y_MM - 1.5 * d)
        for _mx, my in m.MARKERS_MM.values():
            assert not (my - 2.5 < y < my + m.MARKER_SIZE_MM + 2.5)
    assert len(got) < len(m.TICK_OFFSETS_MM)  # the +/-10 mm ticks collide and are skipped


@pytest.mark.parametrize("k", [0.99, 2.01, -1.0])
def test_out_of_range_magnification_raises(k):
    with pytest.raises(ValueError):
        m.tick_positions(k)
    with pytest.raises(ValueError):
        m.render_mat(4.0, k)


@pytest.mark.parametrize("k", [1.0, 1.25, 1.5])
def test_the_shortest_picked_spear_tick_exists(k):
    ticks = dict(m.tick_positions(k))
    assert ticks[2.5] == pytest.approx(m.LINE_Y_MM - 2.5 * k)


def test_chip_boxes_are_six_solid_pla_colours_black_first():
    assert len(m.CHIP_BOXES_MM) == len(m.CHIP_COLOURS_RGB) == len(m.CHIP_LABELS) == 6
    assert m.CHIP_LABELS == ("BLACK", "WHITE", "YELLOW", "GREEN", "BLUE", "PINK")
    assert len(set(m.CHIP_COLOURS_RGB)) == 6
    assert max(m.CHIP_COLOURS_RGB[0]) < 40  # the black box really is black
    assert m.CHIP_BOXES_MM[0][0] == min(r[0] for r in m.CHIP_BOXES_MM)
    image = m.render_mat(SCALE)
    for (x0, y0, x1, y1), (r, g, b) in zip(m.CHIP_BOXES_MM, m.CHIP_COLOURS_RGB, strict=True):
        assert (x1 - x0, y1 - y0) == (10.0, 10.0)
        patch = image[
            round((y0 + 0.5) * SCALE) : round((y1 - 0.5) * SCALE),
            round((x0 + 0.5) * SCALE) : round((x1 - 0.5) * SCALE),
        ]
        assert (patch == (b, g, r)).all()  # solid, edge to edge (the raster is BGR)


def test_page_layout_fits_a4_and_letter():
    ox, oy = m.PAGE_ORIGIN_MM
    assert ox + m.OUTLINE_MM[0] <= m.SHEET_WIDTH_MM - 8
    assert oy >= 15 and m.PRINT_CHECK_BAR_PAGE_Y_MM + 10 <= LETTER_HEIGHT_MM - 15


def test_pdf_is_a4_at_true_size(tmp_path):
    path = m.write_pdf(tmp_path / "mat.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    assert box, "no MediaBox in the PDF"
    assert float(box.group(3)) == pytest.approx(210 / 25.4 * 72, abs=1.0)
    assert float(box.group(4)) == pytest.approx(297 / 25.4 * 72, abs=1.0)


@pytest.mark.skipif(shutil.which("sips") is None, reason="needs macOS sips to rasterise PDFs")
def test_pdf_page_content_is_at_true_size_and_fits_letter(tmp_path):
    scale = 8.0
    pdf, png = m.write_pdf(tmp_path / "mat.pdf"), tmp_path / "mat.png"
    subprocess.run(
        ["sips", "-s", "format", "png", "-Z", str(round(297 * scale)), str(pdf), "--out", str(png)],
        check=True,
        capture_output=True,
    )
    rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)  # sips leaves the page transparent
    alpha = rgba[..., 3:].astype(np.float32) / 255
    image = (rgba[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    assert image.shape[0] == round(297 * scale)
    assert abs(image.shape[1] - 210 * scale) <= 1

    ox, oy = m.PAGE_ORIGIN_MM
    found = _detect(image)
    assert sorted(found) == sorted(m.MARKERS_MM)
    for marker_id, corners_px in found.items():
        error_mm = np.abs(corners_px / scale - (m.marker_corners_mm(marker_id) + (ox, oy))).max()
        assert error_mm < 0.3, f"marker {marker_id} is {error_mm:.2f} mm off in the PDF"

    # Measure between the bar's end ticks, 2 mm above the bar.
    tick_row = round((m.PRINT_CHECK_BAR_PAGE_Y_MM - 2.0) * scale)
    bar_x0 = m.PRINT_CHECK_BAR_PAGE_X_MM
    span = image[tick_row, round((bar_x0 - 2) * scale) : round((bar_x0 + 52) * scale)]
    dark = np.where(span.max(axis=1) < 128)[0]
    left, right = dark[dark < 4 * scale], dark[dark > 48 * scale]
    assert (right.mean() - left.mean()) / scale == pytest.approx(50.0, abs=0.2)

    # Everything printed lies within US Letter's printable area (and A4's width).
    ink = np.argwhere(image.min(axis=2) < 250) / scale  # (y, x) in mm
    (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
    assert x0 >= 8 and x1 <= m.SHEET_WIDTH_MM - 8
    assert y0 >= 15 and y1 <= LETTER_HEIGHT_MM - 15
