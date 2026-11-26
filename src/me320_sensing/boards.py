"""The calibration boards the software understands.

v1 is the original A4 sheet (four markers, IDs 0-3). v2 is the smaller layout sized to
the camera as mounted on the robot (six markers, IDs 10-15, around a spear slot). The
marker IDs do not overlap, so the board in view is identified from the markers alone.

Coordinates are millimetres on the uncut sheet: origin top-left, +x right, +y down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from me320_sensing import board_v2, config


@dataclass(frozen=True)
class BoardSpec:
    name: str
    markers_mm: dict[int, tuple[float, float]]  # id -> top-left of the black square
    marker_size_mm: float
    sheet_width_mm: float
    cut_y_mm: float  # trimmed bottom edge on the tabletop (table z = 0)
    zero_y_mm: float  # spear base junction (spear height 0)
    min_markers: int  # fewest markers a calibration may be fitted to
    paper_sample_mm: tuple[float, float, float, float]  # blank paper: x0, y0, x1, y1
    scale_probe_mm: tuple[float, float]  # where px-per-mm is reported
    swatch_max_y_mm: float  # a swatch selection must lie above this sheet y
    swatch_region_problem: str
    overlay_line_x_mm: tuple[float, float, float]  # reference lines: x0, x1, label x
    swatch_rect_mm: tuple[float, float, float, float] | None = None  # printed black square
    slot_mm: tuple[float, float] | None = None  # spear slot: centre x, width

    def height_to_y(self, height_mm: float) -> float:
        return self.zero_y_mm - height_mm

    def y_to_height(self, y_mm: float) -> float:
        return self.zero_y_mm - y_mm

    def marker_corners(self, marker_id: int) -> np.ndarray:
        """Outer corners (TL, TR, BR, BL), the order OpenCV's ArUco detector reports."""
        x, y = self.markers_mm[marker_id]
        s = self.marker_size_mm
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float64)

    def marker_problems(self, found_ids) -> list[str]:
        """Why the markers seen are not enough to calibrate (empty list = enough)."""
        found = sorted(i for i in found_ids if i in self.markers_mm)
        if len(self.markers_mm) == self.min_markers:  # every marker is required
            missing = [i for i in sorted(self.markers_mm) if i not in found]
            if missing:
                first, last = min(self.markers_mm), max(self.markers_mm)
                return [
                    f"missing marker ID(s) {missing}: all of {first}-{last} must be fully visible"
                ]
            return []
        problems = []
        if len(found) < self.min_markers:
            problems.append(
                f"only {len(found)} of {len(self.markers_mm)} markers visible "
                f"(IDs {found}): at least {self.min_markers} are needed"
            )
        if self.slot_mm is not None and found:
            centre = self.slot_mm[0]
            left = [i for i in found if self.markers_mm[i][0] < centre]
            if not left or len(left) == len(found):
                side = "left" if not left else "right"
                problems.append(
                    f"no marker visible on the {side} of the slot: "
                    "at least one is needed on each side"
                )
        return problems


V1 = BoardSpec(
    name="v1",
    markers_mm=dict(config.ARUCO_MARKERS_MM),
    marker_size_mm=config.ARUCO_MARKER_SIZE_MM,
    sheet_width_mm=config.SHEET_WIDTH_MM,
    cut_y_mm=config.SHEET_CUT_Y_MM,
    zero_y_mm=config.SPEAR_ZERO_Y_MM,
    min_markers=4,
    paper_sample_mm=(60.0, 33.0, 150.0, 52.0),
    scale_probe_mm=(config.SHEET_WIDTH_MM / 2, config.SPEAR_ZERO_Y_MM - 40.0),
    swatch_max_y_mm=config.MAX_REFERENCE_Y_MM,
    swatch_region_problem="selection must be entirely above the 100 mm reference line",
    overlay_line_x_mm=(42.0, 168.0, 195.0),
)

_V2_TOP_MARKER_Y = min(y for _, y in board_v2.MARKERS_MM.values())
_V2_RIGHT_EDGE = max(x for x, _ in board_v2.MARKERS_MM.values()) + board_v2.MARKER_SIZE_MM

V2 = BoardSpec(
    name="v2",
    markers_mm=dict(board_v2.MARKERS_MM),
    marker_size_mm=board_v2.MARKER_SIZE_MM,
    sheet_width_mm=board_v2.SHEET_WIDTH_MM,
    cut_y_mm=board_v2.CUT_Y_MM,
    zero_y_mm=board_v2.ZERO_Y_MM,
    min_markers=4,
    # Blank paper beside the black square, level with it.
    paper_sample_mm=(
        board_v2.SWATCH_RECT_MM[2] + 8.0,
        board_v2.SWATCH_RECT_MM[1] + 1.0,
        _V2_RIGHT_EDGE,
        board_v2.SWATCH_RECT_MM[3] - 1.0,
    ),
    scale_probe_mm=(board_v2.SLOT_CENTER_X_MM, board_v2.height_to_y(80.0)),
    swatch_max_y_mm=_V2_TOP_MARKER_Y,
    swatch_region_problem="selection must be on the black square above the top markers",
    overlay_line_x_mm=(
        board_v2.SLOT_CENTER_X_MM - 12.0,
        board_v2.SLOT_CENTER_X_MM + 12.0,
        _V2_RIGHT_EDGE + 6.0,
    ),
    swatch_rect_mm=board_v2.SWATCH_RECT_MM,
    slot_mm=(board_v2.SLOT_CENTER_X_MM, board_v2.SLOT_WIDTH_MM),
)

BOARDS: dict[str, BoardSpec] = {"v1": V1, "v2": V2}


def board_for_ids(marker_ids) -> BoardSpec:
    """The board most of the given marker IDs belong to (v1 when there is no evidence)."""
    ids = list(marker_ids)
    counts = {name: sum(i in spec.markers_mm for i in ids) for name, spec in BOARDS.items()}
    return V2 if counts["v2"] > counts["v1"] else V1
