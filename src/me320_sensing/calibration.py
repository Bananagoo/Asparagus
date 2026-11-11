"""Calibration-board geometry (pure functions).

Three vertical coordinate systems appear in this project; keep them apart:
* sheet y   - mm from the top of the *uncut* A4 sheet, increasing downward (PDF/design).
* table z   - mm above the tabletop, increasing upward. The cut edge (y = 265) is z = 0.
* spear h   - mm above the removable-spear base junction (y = 228, z = 37).

ArUco detection and the homography are added in a later chunk.
"""

from __future__ import annotations

import numpy as np

from me320_sensing.config import (
    ARUCO_MARKER_SIZE_MM,
    ARUCO_MARKERS_MM,
    HARVEST_THRESHOLD_MM,
    SHEET_CUT_Y_MM,
    SPEAR_ZERO_Y_MM,
)


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """Sheet coordinates of one marker's four outer corners, shape (4, 2).

    Order is top-left, top-right, bottom-right, bottom-left: the same order in
    which OpenCV's ArUco detector returns corners for an upright marker.
    """
    if marker_id not in ARUCO_MARKERS_MM:
        raise KeyError(f"marker {marker_id} is not on the calibration board")
    x, y = ARUCO_MARKERS_MM[marker_id]
    s = ARUCO_MARKER_SIZE_MM
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float64)


def sheet_y_to_table_z(y_mm: float) -> float:
    return SHEET_CUT_Y_MM - y_mm


def table_z_to_sheet_y(z_mm: float) -> float:
    return SHEET_CUT_Y_MM - z_mm


def sheet_y_to_spear_height(y_mm: float) -> float:
    return SPEAR_ZERO_Y_MM - y_mm


def spear_height_to_sheet_y(h_mm: float) -> float:
    return SPEAR_ZERO_Y_MM - h_mm


# Overlay reference lines: label -> sheet y.
REFERENCE_LINES_Y_MM: dict[str, float] = {
    "0 mm (base, table +37)": spear_height_to_sheet_y(0.0),
    f"{HARVEST_THRESHOLD_MM:.0f} mm threshold": spear_height_to_sheet_y(HARVEST_THRESHOLD_MM),
    "100 mm reference": spear_height_to_sheet_y(100.0),
}
