"""Calibration board v2: sized to the view of the camera as mounted on the robot.

The mounted C270 (rolled 90 degrees) sees a window about 100 mm wide covering spear
heights of roughly 45-235 mm, measured from captures of the v1 board on 2026-11-26.
The v1 board's markers are 150 x 190 mm apart, so only one was ever in view.

v2 puts six small markers around a narrow "slot" where the spear must stand, all
inside that window with slack for the camera shifting. The bottom (cut) edge still sits
on the tabletop, so heights are referenced to the table although the camera never sees
the spear's base.

Coordinates are millimetres on the uncut A4 sheet: origin top-left, +x right, +y down.
Everything printed lies between y = 63 and y = 250, so the sheet also survives being
printed at 100% on Letter paper (279 mm tall).
This module only describes and draws the board. The calibration code does not use it yet.

    uv run python -m me320_sensing.board_v2 docs/calibration/ME320_Calibration_Board_v2_A4.pdf
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

SHEET_WIDTH_MM = 210.0
SHEET_HEIGHT_MM = 297.0

SPEAR_BASE_ABOVE_TABLE_MM = 37.0
CUT_Y_MM = 250.0  # trimmed bottom edge, sits on the tabletop (table z = 0)
ZERO_Y_MM = CUT_Y_MM - SPEAR_BASE_ABOVE_TABLE_MM  # spear base junction (height 0)

# The slot: the column the spear has to stand in. Spears measure 9 mm wide on the
# robot (the spec says 10), so the slot allows +/- 2 mm of stopping error along the rail.
SLOT_CENTER_X_MM = 105.0
SPEAR_WIDTH_MM = 9.0
SLOT_TOLERANCE_MM = 2.0
SLOT_WIDTH_MM = SPEAR_WIDTH_MM + 2 * SLOT_TOLERANCE_MM

# Markers. IDs 10-15 so a v1 board (IDs 0-3) can never be mistaken for this one.
ARUCO_DICTIONARY_NAME = "DICT_4X4_50"
MARKER_SIZE_MM = 16.0
MARKER_QUIET_MM = 4.0  # nothing printed this close to a marker
_MARKER_INNER_OFFSET_MM = 16.0  # slot centre to the marker edge nearest the slot
_MARKER_ROW_TOP_HEIGHTS_MM = (74.0, 101.0, 128.0)  # spear height of each row's top edge

SWATCH_SIZE_MM = 15.0
SWATCH_BOTTOM_HEIGHT_MM = 135.0  # printed solid black, above the top marker row

SCALE_HEIGHTS_MM = tuple(range(50, 131, 10))
THRESHOLD_HEIGHT_MM = 80.0
PRINT_CHECK_BAR_MM = 50.0
PRINT_CHECK_BAR_HEIGHT_MM = 20.0  # where the bar is drawn (below the camera's view)


def height_to_y(height_mm: float) -> float:
    """Sheet y of a spear height (mm above the base junction)."""
    return ZERO_Y_MM - height_mm


def y_to_height(y_mm: float) -> float:
    return ZERO_Y_MM - y_mm


def _marker_layout() -> dict[int, tuple[float, float]]:
    left_x = SLOT_CENTER_X_MM - _MARKER_INNER_OFFSET_MM - MARKER_SIZE_MM
    right_x = SLOT_CENTER_X_MM + _MARKER_INNER_OFFSET_MM
    layout: dict[int, tuple[float, float]] = {}
    for row, top_height in enumerate(_MARKER_ROW_TOP_HEIGHTS_MM):
        y = height_to_y(top_height)
        layout[10 + 2 * row] = (left_x, y)
        layout[11 + 2 * row] = (right_x, y)
    return layout


# Top-left corner of each marker's outer black square. Even IDs are left of the slot,
# odd IDs right; 10/11 are the bottom row, 14/15 the top row.
MARKERS_MM: dict[int, tuple[float, float]] = _marker_layout()

# (x0, y0, x1, y1) of the printed black reference square.
SWATCH_RECT_MM: tuple[float, float, float, float] = (
    SLOT_CENTER_X_MM - SWATCH_SIZE_MM / 2,
    height_to_y(SWATCH_BOTTOM_HEIGHT_MM + SWATCH_SIZE_MM),
    SLOT_CENTER_X_MM + SWATCH_SIZE_MM / 2,
    height_to_y(SWATCH_BOTTOM_HEIGHT_MM),
)


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """Outer corners (TL, TR, BR, BL), the order OpenCV's ArUco detector reports."""
    x, y = MARKERS_MM[marker_id]
    s = MARKER_SIZE_MM
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float64)


def required_view_rect_mm() -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) that the camera must see: all markers and the swatch."""
    xs = [x for x, _ in MARKERS_MM.values()]
    ys = [y for _, y in MARKERS_MM.values()]
    return (
        min(xs) - MARKER_QUIET_MM,
        SWATCH_RECT_MM[1] - 2.0,
        max(xs) + MARKER_SIZE_MM + MARKER_QUIET_MM,
        max(ys) + MARKER_SIZE_MM + MARKER_QUIET_MM,
    )


# ------------------------------------------------------------------ drawing


def _marker_cells(marker_id: int) -> np.ndarray:
    """6 x 6 array, True where the cell is black (1-cell black border included)."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY_NAME))
    return cv2.aruco.generateImageMarker(dictionary, marker_id, 6, borderBits=1) < 128


def paint_board(painter) -> None:
    """Draw the board with a QPainter whose units are already millimetres."""
    from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainterPath, QPen

    black, grey = QColor(0, 0, 0), QColor(150, 155, 165)
    blue, green, red = QColor(40, 90, 180), QColor(50, 140, 110), QColor(190, 50, 40)

    def pen(color, width, style=Qt.PenStyle.SolidLine):
        p = QPen(color, width, style)
        p.setCapStyle(Qt.PenCapStyle.FlatCap)
        return p

    def text(x, y, s, color=black, bold=False):
        font = QFont("Helvetica")
        font.setPixelSize(26)  # drawn at 10x then scaled down: 2.6 mm text
        font.setBold(bold)
        painter.save()
        painter.translate(x, y)
        painter.scale(0.1, 0.1)
        painter.setFont(font)
        painter.setPen(color)
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(QRectF(0, -100, 2000, 200), flags | Qt.TextFlag.TextDontClip, s)
        painter.restore()

    cx, half = SLOT_CENTER_X_MM, SLOT_WIDTH_MM / 2
    line_half = _MARKER_INNER_OFFSET_MM - MARKER_QUIET_MM  # scale lines stop short of markers
    outer = _MARKER_INNER_OFFSET_MM + MARKER_SIZE_MM + MARKER_QUIET_MM

    # Scale lines across the slot; ticks and numbers outside the marker columns.
    for h in SCALE_HEIGHTS_MM:
        y = height_to_y(h)
        color, width = grey, 0.2
        if h == THRESHOLD_HEIGHT_MM:
            color, width = blue, 0.7
        elif h == 100:
            color, width = green, 0.5
        painter.setPen(pen(color, width))
        painter.drawLine(QLineF(cx - line_half, y, cx + line_half, y))
        for side in (-1, 1):
            painter.drawLine(QLineF(cx + side * outer, y, cx + side * (outer + 5), y))
        text(cx + outer + 7, y, f"{h}", color, bold=h == THRESHOLD_HEIGHT_MM)

    # Slot: solid edges the spear must stay between, and a fine centre line.
    top, bottom = height_to_y(SCALE_HEIGHTS_MM[-1] + 2), height_to_y(SCALE_HEIGHTS_MM[0] - 4)
    painter.setPen(pen(black, 0.3))
    for side in (-1, 1):
        painter.drawLine(QLineF(cx + side * half, top, cx + side * half, bottom))
    painter.setPen(pen(grey, 0.15, Qt.PenStyle.DashLine))
    painter.drawLine(QLineF(cx, top, cx, bottom))

    # Markers.
    cell = MARKER_SIZE_MM / 6
    painter.setPen(Qt.PenStyle.NoPen)
    for marker_id, (mx, my) in MARKERS_MM.items():
        painter.fillRect(QRectF(mx, my, MARKER_SIZE_MM, MARKER_SIZE_MM), black)
        # One merged white shape per marker: separate cell rectangles leave hairline
        # seams between neighbours when a PDF viewer or printer rasterises them.
        white = QPainterPath()
        white.setFillRule(Qt.FillRule.WindingFill)
        cells = _marker_cells(marker_id)
        for r in range(6):
            for c in range(6):
                if not cells[r, c]:
                    white.addRect(QRectF(mx + c * cell, my + r * cell, cell, cell))
        painter.fillPath(white.simplified(), QColor(255, 255, 255))

    # Black reference square.
    x0, y0, x1, y1 = SWATCH_RECT_MM
    painter.fillRect(QRectF(x0, y0, x1 - x0, y1 - y0), black)

    # Zero line, 37 mm dimension, print-check bar, cut line (all below the camera's view).
    painter.setPen(pen(black, 0.7))
    painter.drawLine(QLineF(cx - 50, ZERO_Y_MM, cx + 50, ZERO_Y_MM))
    text(cx + outer + 7, ZERO_Y_MM - 3, "0")

    bar_y, bar_x0 = height_to_y(PRINT_CHECK_BAR_HEIGHT_MM), cx - PRINT_CHECK_BAR_MM / 2
    painter.setPen(pen(black, 0.5))
    painter.drawLine(QLineF(bar_x0, bar_y, bar_x0 + PRINT_CHECK_BAR_MM, bar_y))
    for x in (bar_x0, bar_x0 + PRINT_CHECK_BAR_MM):
        painter.drawLine(QLineF(x, bar_y - 2.5, x, bar_y + 2.5))
    text(bar_x0 + PRINT_CHECK_BAR_MM + 3, bar_y, f"{PRINT_CHECK_BAR_MM:.0f} mm")

    dim_x = cx + 42
    painter.setPen(pen(QColor(170, 90, 40), 0.5))
    painter.drawLine(QLineF(dim_x, ZERO_Y_MM, dim_x, CUT_Y_MM))
    for y in (ZERO_Y_MM, CUT_Y_MM):
        painter.drawLine(QLineF(dim_x - 3, y, dim_x + 3, y))
    text(dim_x + 4, (ZERO_Y_MM + CUT_Y_MM) / 2, "37 mm", QColor(170, 90, 40))

    painter.setPen(pen(red, 0.5, Qt.PenStyle.DashLine))
    painter.drawLine(QPointF(10, CUT_Y_MM), QPointF(SHEET_WIDTH_MM - 10, CUT_Y_MM))
    text(12, CUT_Y_MM + 4, "CUT", red, bold=True)


_APP = None  # keeps the Qt application alive for text rendering


def _qt_app() -> None:
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    _APP = QGuiApplication.instance() or QGuiApplication([])


def render_board(px_per_mm: float = 8.0) -> np.ndarray:
    """Raster of the whole sheet as a BGR image (for previews, tests and simulation)."""
    from PySide6.QtGui import QImage, QPainter

    _qt_app()
    w, h = round(SHEET_WIDTH_MM * px_per_mm), round(SHEET_HEIGHT_MM * px_per_mm)
    image = QImage(w, h, QImage.Format.Format_RGB888)
    image.fill(0xFFFFFF)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.scale(px_per_mm, px_per_mm)
    paint_board(painter)
    painter.end()
    rgb = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, : w * 3]
    return cv2.cvtColor(rgb.reshape(h, w, 3), cv2.COLOR_RGB2BGR)


def write_pdf(path: str | Path) -> Path:
    """Write the board as a vector A4 PDF at true size."""
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

    _qt_app()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = QPdfWriter(str(path))
    writer.setResolution(1200)
    writer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(0, 0, 0, 0),
            QPageLayout.Unit.Millimeter,
        )
    )
    writer.setTitle("ME-320 camera calibration target v2")
    painter = QPainter(writer)
    painter.scale(1200 / 25.4, 1200 / 25.4)
    paint_board(painter)
    painter.end()
    return path


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/calibration/ME320_Calibration_Board_v2_A4.pdf"
    print(f"Wrote {write_pdf(out)}")
