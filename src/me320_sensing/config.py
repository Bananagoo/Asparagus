"""Physical constants of the calibration board and tunable application settings.

Board coordinates are millimetres on the *original, uncut* A4 sheet: origin at the
sheet's top-left corner, +x to the right, +y downward. These values were checked
against the drawing commands of docs/calibration/ME320_Calibration_Board_A4.pdf.
They are design intent, not a measurement of the printed/cut board.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Local, machine-specific run data (git-ignored).
DATA_DIR = Path("calibration_data")
BOARD_CALIBRATION_PATH = DATA_DIR / "board_calibration.json"
# --- Calibration board (authoritative design values, docs/PROJECT_SPEC.md §4) ---
SHEET_WIDTH_MM = 210.0
SHEET_HEIGHT_MM = 297.0

ARUCO_DICTIONARY_NAME = "DICT_4X4_50"
ARUCO_MARKER_SIZE_MM = 24.0
# Top-left corner of each marker's outer black square.
ARUCO_MARKERS_MM: dict[int, tuple[float, float]] = {
    0: (18.0, 29.0),  # left / top
    1: (168.0, 29.0),  # right / top
    2: (18.0, 219.0),  # left / bottom
    3: (168.0, 219.0),  # right / bottom
}

SHEET_CUT_Y_MM = 265.0  # trimmed bottom edge, sits on the tabletop (table z = 0)
SPEAR_ZERO_Y_MM = 228.0  # removable-spear base junction
THRESHOLD_Y_MM = 148.0  # 80 mm spear height
MAX_REFERENCE_Y_MM = 128.0  # 100 mm spear height
SPEAR_BASE_ABOVE_TABLE_MM = 37.0
PRINT_CHECK_BAR_MM = 50.0

# --- Competition rule ---
HARVEST_THRESHOLD_MM = 80.0  # eligible only if strictly greater
SPEAR_DIAMETER_MM = 10.0
SPEAR_MIN_HEIGHT_MM = 60.0
SPEAR_MAX_HEIGHT_MM = 100.0


@dataclass
class CameraSettings:
    index: int = 0
    width: int = 1280
    height: int = 720
    use_avfoundation: bool = True


@dataclass
class CalibrationSettings:
    """Quality gates for accepting a board calibration."""

    max_reprojection_rms_px: float = 1.5
    max_reprojection_max_px: float = 4.0
    min_marker_side_px: float = 20.0
    # Black-PLA swatch ROI checks
    swatch_min_pixels: int = 150
    swatch_marker_margin_mm: float = 4.0  # keep clear of markers and their white border
    swatch_max_saturated_fraction: float = 0.02  # glare / clipped highlights
    swatch_max_lightness: float = 45.0  # Lab L* (0-100); paper is ~90+
    swatch_max_lightness_std: float = 12.0  # mixed region (swatch + paper edge)


@dataclass
class DecisionSettings:
    """Gates applied by decision.decide(). Defaults are conservative V1 guesses."""

    threshold_mm: float = HARVEST_THRESHOLD_MM
    max_uncertainty_mm: float = 5.0
    min_color_confidence: float = 0.6
    min_height_confidence: float = 0.5


@dataclass
class SerialSettings:
    port: str | None = None
    baud: int = 115200
    ready_timeout_s: float = 4.0  # Uno auto-resets when the port opens (~1.5-2 s boot)
    ack_timeout_s: float = 1.0


@dataclass
class AppSettings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    decision: DecisionSettings = field(default_factory=DecisionSettings)
    serial: SerialSettings = field(default_factory=SerialSettings)
