"""Calibration mat: a backdrop glued behind the spear that stays in view for the whole trial.

The mat is a 80 x 120 mm card fixed to an overhanging piece behind the spear. Camera lens,
spear and mat centre lie on one line, and the spear stands in front of the mat, entering
from its bottom edge anywhere inside the plain grey "spear zone". The operator positions the
mat so that, seen from the camera, the reference line sits exactly where the tip of an
80 mm spear appears. Spears are 9 mm wide and 60-100 mm tall in any colour; only black ones
taller than 80 mm are picked (82.5 mm is the shortest picked).

Because the mat is farther from the camera than the spear, a height difference d at the
spear appears as k * d on the mat, k = (camera-to-mat distance) / (camera-to-spear distance)
>= 1. k is not known yet, so it is a parameter (default 1.0) that sets the tick spacing.

Coordinates are mat-local millimetres: origin = top-left corner of the cut outline, +x right,
+y down. Nothing is printed inside the spear zone, so nothing behind a spear tip can be
mistaken for it. Six ArUco markers (IDs 20-25) sit in the side margins, the reference line
and ticks only in the margins, and six boxes at the top are printed in typical PLA colours.
Printed ink does not match PLA, so a real PLA chip glued over a box is the better reference.
On the A4 page the outline sits at (65, 40) mm so the sheet also survives Letter paper; the
title and the 50 mm print-check bar are printed
outside the outline and do not matter to the software.
This module only describes and draws the mat. The calibration code does not use it yet.

    uv run python -m me320_sensing.mat docs/calibration/ME320_Calibration_Mat_A4.pdf
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

SHEET_WIDTH_MM = 210.0
SHEET_HEIGHT_MM = 297.0
OUTLINE_MM = (80.0, 120.0)  # width, height of the cut outline
PAGE_ORIGIN_MM = (65.0, 40.0)  # where the outline's top-left sits on the A4 page

# The spear zone: where spears stand. Plain mid grey (50 % black) so white and black spears
# both stand out; it runs to the bottom edge, where the spear enters.
SPEAR_ZONE_MM = (18.0, 18.0, 62.0, 120.0)  # x0, y0, x1, y1
SPEAR_ZONE_GREY = 128

# Markers. IDs 20-25 so the v1 (0-3) and v2 (10-15) boards can never be mistaken for these.
ARUCO_DICTIONARY_NAME = "DICT_4X4_50"
MARKER_SIZE_MM = 12.0
MARKER_QUIET_MM = MARKER_SIZE_MM / 6  # one marker cell of white around each marker
_MARKER_COLUMNS_X_MM = (3.0, 65.0)  # left edge of the left / right column
_MARKER_ROWS_Y_MM = (22.0, 66.0, 104.0)  # top edge of the top / middle / bottom row

# Top-left corner of each marker's outer black square. 20/21 are the top row, 22/23 the
# middle, 24/25 the bottom; even IDs are in the left column, odd in the right.
MARKERS_MM: dict[int, tuple[float, float]] = {
    20 + 2 * row + col: (x, y)
    for row, y in enumerate(_MARKER_ROWS_Y_MM)
    for col, x in enumerate(_MARKER_COLUMNS_X_MM)
}

# Reference line: where the tip of an 80 mm spear appears. Heavy, side margins only.
LINE_Y_MM = 50.0
LINE_WIDTH_MM = 0.8
LEFT_MARGIN_MM = (1.0, 16.0)  # x extent of the line and ticks on the left
RIGHT_MARGIN_MM = (64.0, 79.0)  # and on the right
REFERENCE_HEIGHT_MM = 80.0

# Ticks at spear-height offsets d from the line (positive = taller, i.e. smaller y).
# The +2.5 tick is the shortest picked spear (82.5 mm) and is drawn heavier and longer.
TICK_OFFSETS_MM = (-10.0, -7.5, -5.0, -2.5, 2.5, 5.0, 7.5, 10.0)
PICKED_OFFSET_MM = 2.5
TICK_LENGTH_MM = 4.0  # measured inward from the outer end of the margin
PICKED_TICK_LENGTH_MM = 6.0
TICK_WIDTH_MM = 0.2
PICKED_TICK_WIDTH_MM = 0.4
TICK_CLEARANCE_MM = 2.5  # ticks keep at least this far from any marker
MAGNIFICATION_RANGE = (1.0, 2.0)

# Colour boxes: printed in a typical PLA colour, and where a real PLA chip can be glued on
# top. Black (the only colour that is picked) is first.
CHIP_SIZE_MM = 10.0
CHIP_TOP_MM = 4.0
CHIP_LEFTS_MM = (3.75, 16.25, 28.75, 41.25, 53.75, 66.25)
CHIP_BOXES_MM: list[tuple[float, float, float, float]] = [
    (x, CHIP_TOP_MM, x + CHIP_SIZE_MM, CHIP_TOP_MM + CHIP_SIZE_MM) for x in CHIP_LEFTS_MM
]
CHIP_LABELS = ("BLACK", "WHITE", "YELLOW", "GREEN", "BLUE", "PINK")
# sRGB guesses at common PLA filaments; a printer will not reproduce them exactly.
CHIP_COLOURS_RGB = (
    (20, 20, 20),
    (255, 255, 255),
    (250, 210, 40),
    (40, 150, 70),
    (30, 90, 200),
    (245, 130, 170),
)
CHIP_OUTLINE_MM = 0.25

# Outside the outline (page coordinates), for checking the print scale.
PRINT_CHECK_BAR_MM = 50.0
PRINT_CHECK_BAR_PAGE_Y_MM = 175.0
PRINT_CHECK_BAR_PAGE_X_MM = 80.0  # left end; centred on the 210 mm page
TITLE_PAGE_Y_MM = 30.0


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """Outer corners (TL, TR, BR, BL), the order OpenCV's ArUco detector reports."""
    x, y = MARKERS_MM[marker_id]
    s = MARKER_SIZE_MM
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=np.float64)


def _check_magnification(magnification: float) -> None:
    lo, hi = MAGNIFICATION_RANGE
    if not lo <= magnification <= hi:
        raise ValueError(f"magnification must be between {lo} and {hi}, got {magnification}")


def tick_positions(magnification: float) -> list[tuple[float, float]]:
    """(spear offset d in mm, mat y in mm) of each tick that is drawn.

    A tick sits at y = LINE_Y_MM - k * d. One that would come within TICK_CLEARANCE_MM of a
    marker is skipped rather than drawn over it.
    """
    _check_magnification(magnification)
    ticks = []
    for d in TICK_OFFSETS_MM:
        y = LINE_Y_MM - magnification * d
        if all(
            y < my - TICK_CLEARANCE_MM or y > my + MARKER_SIZE_MM + TICK_CLEARANCE_MM
            for _mx, my in MARKERS_MM.values()
        ):
            ticks.append((d, y))
    return ticks


# ------------------------------------------------------------------ drawing


def _marker_cells(marker_id: int) -> np.ndarray:
    """6 x 6 array, True where the cell is black (1-cell black border included)."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY_NAME))
    return cv2.aruco.generateImageMarker(dictionary, marker_id, 6, borderBits=1) < 128


def paint_mat(painter, magnification: float = 1.0) -> None:
    """Draw the mat with a QPainter whose units are millimetres and origin the outline's corner.

    The caller sets up the mm scale and any page offset. The title and print-check bar go
    outside the outline (negative or oversize coordinates), where the raster does not show them.
    """
    from PySide6.QtCore import QLineF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainterPath, QPen

    _check_magnification(magnification)
    black, white = QColor(0, 0, 0), QColor(255, 255, 255)
    red = QColor(190, 50, 40)
    ox, oy = PAGE_ORIGIN_MM

    def pen(color, width, style=Qt.PenStyle.SolidLine):
        p = QPen(color, width, style)
        p.setCapStyle(Qt.PenCapStyle.FlatCap)
        return p

    def text(x, y, s, size=1.8, align=Qt.AlignmentFlag.AlignLeft, color=black, bold=False):
        # Drawn at 10x then scaled down; size is the em height in millimetres.
        font = QFont("Helvetica")
        font.setPixelSize(round(size * 10))
        font.setBold(bold)
        painter.save()
        painter.translate(x, y)
        painter.scale(0.1, 0.1)
        painter.setFont(font)
        painter.setPen(color)
        if align == Qt.AlignmentFlag.AlignRight:
            rect = QRectF(-2000, -100, 2000, 200)
        elif align == Qt.AlignmentFlag.AlignHCenter:
            rect = QRectF(-1000, -100, 2000, 200)
        else:
            rect = QRectF(0, -100, 2000, 200)
        flags = align | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextDontClip
        painter.drawText(rect, flags, s)
        painter.restore()

    # Spear zone: the only thing in the middle, plain grey, nothing else inside.
    zx0, zy0, zx1, zy1 = SPEAR_ZONE_MM
    painter.setPen(Qt.PenStyle.NoPen)
    painter.fillRect(
        QRectF(zx0, zy0, zx1 - zx0, zy1 - zy0),
        QColor(SPEAR_ZONE_GREY, SPEAR_ZONE_GREY, SPEAR_ZONE_GREY),
    )

    # Cut outline.
    painter.setPen(pen(black, 0.25, Qt.PenStyle.DashLine))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(QRectF(0, 0, *OUTLINE_MM))

    # Markers.
    cell = MARKER_SIZE_MM / 6
    painter.setPen(Qt.PenStyle.NoPen)
    for marker_id, (mx, my) in MARKERS_MM.items():
        painter.fillRect(QRectF(mx, my, MARKER_SIZE_MM, MARKER_SIZE_MM), black)
        # One merged white shape per marker: separate cell rectangles leave hairline
        # seams between neighbours when a PDF viewer or printer rasterises them.
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        cells = _marker_cells(marker_id)
        for r in range(6):
            for c in range(6):
                if not cells[r, c]:
                    path.addRect(QRectF(mx + c * cell, my + r * cell, cell, cell))
        painter.fillPath(path.simplified(), white)

    # Reference line (both margins, never across the zone) and ticks.
    (lx0, lx1), (rx0, rx1) = LEFT_MARGIN_MM, RIGHT_MARGIN_MM
    painter.setPen(pen(black, LINE_WIDTH_MM))
    painter.drawLine(QLineF(lx0, LINE_Y_MM, lx1, LINE_Y_MM))
    painter.drawLine(QLineF(rx0, LINE_Y_MM, rx1, LINE_Y_MM))
    right = Qt.AlignmentFlag.AlignRight
    text(lx0 + PICKED_TICK_LENGTH_MM + 1.5, LINE_Y_MM + 1.6, "80", bold=True)
    text(rx1 - PICKED_TICK_LENGTH_MM - 1.5, LINE_Y_MM + 1.6, "80", align=right, bold=True)
    for d, y in tick_positions(magnification):
        picked = d == PICKED_OFFSET_MM
        length = PICKED_TICK_LENGTH_MM if picked else TICK_LENGTH_MM
        painter.setPen(pen(black, PICKED_TICK_WIDTH_MM if picked else TICK_WIDTH_MM))
        painter.drawLine(QLineF(lx0, y, lx0 + length, y))
        painter.drawLine(QLineF(rx1 - length, y, rx1, y))
        if picked:
            text(lx0 + length + 2, y, "82.5")
            text(rx1 - length - 2, y, "82.5", align=right)

    # PLA colour boxes: outlined, filled with their colour, label just below.
    chips = zip(CHIP_BOXES_MM, CHIP_LABELS, CHIP_COLOURS_RGB, strict=True)
    for (x0, y0, x1, y1), label, rgb in chips:
        painter.setPen(pen(black, CHIP_OUTLINE_MM))
        painter.setBrush(QColor(*rgb))
        painter.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        text((x0 + x1) / 2, y1 + 2.0, label, size=1.6, align=Qt.AlignmentFlag.AlignHCenter)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    # Outside the outline: title and print-check bar (page coordinates minus the origin).
    text(
        -ox + 55,
        TITLE_PAGE_Y_MM - oy,
        f"ME-320 calibration mat, magnification k = {magnification:.2f}",
        size=2.6,
    )
    bar_x = PRINT_CHECK_BAR_PAGE_X_MM - ox
    bar_y = PRINT_CHECK_BAR_PAGE_Y_MM - oy
    painter.setPen(pen(black, 0.5))
    painter.drawLine(QLineF(bar_x, bar_y, bar_x + PRINT_CHECK_BAR_MM, bar_y))
    for x in (bar_x, bar_x + PRINT_CHECK_BAR_MM):
        painter.drawLine(QLineF(x, bar_y - 2.5, x, bar_y + 2.5))
    text(bar_x, bar_y + 6, f"{PRINT_CHECK_BAR_MM:.0f} mm: measure this with a ruler", size=2.6)
    painter.setPen(pen(red, 0.25))  # reset to something harmless


_APP = None  # keeps the Qt application alive for text rendering


def _qt_app() -> None:
    global _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    _APP = QGuiApplication.instance() or QGuiApplication([])


def render_mat(px_per_mm: float = 8.0, magnification: float = 1.0) -> np.ndarray:
    """BGR raster of just the mat (outline's top-left at pixel 0, 0), for tests and simulation."""
    from PySide6.QtGui import QImage, QPainter

    _qt_app()
    w, h = round(OUTLINE_MM[0] * px_per_mm), round(OUTLINE_MM[1] * px_per_mm)
    image = QImage(w, h, QImage.Format.Format_RGB888)
    image.fill(0xFFFFFF)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.scale(px_per_mm, px_per_mm)
    paint_mat(painter, magnification)
    painter.end()
    rgb = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, : w * 3]
    return cv2.cvtColor(rgb.reshape(h, w, 3), cv2.COLOR_RGB2BGR)


def write_pdf(path: str | Path, magnification: float = 1.0) -> Path:
    """Write the mat as a vector A4 PDF at true size."""
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

    _check_magnification(magnification)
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
    writer.setTitle("ME-320 calibration mat")
    painter = QPainter(writer)
    painter.scale(1200 / 25.4, 1200 / 25.4)
    painter.translate(*PAGE_ORIGIN_MM)
    paint_mat(painter, magnification)
    painter.end()
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write the calibration mat as an A4 PDF.")
    parser.add_argument("out", nargs="?", default="docs/calibration/ME320_Calibration_Mat_A4.pdf")
    parser.add_argument("--magnification", type=float, default=1.0, help="k, at least 1.0")
    args = parser.parse_args(argv)
    print(f"Wrote {write_pdf(args.out, args.magnification)}")


if __name__ == "__main__":
    main(sys.argv[1:])
