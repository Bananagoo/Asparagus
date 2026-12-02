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
SETTINGS_PATH = DATA_DIR / "settings.json"
LOG_DIR = Path("logs")
CAPTURE_DIR = Path("captures")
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
    # Clockwise rotation applied to every frame: 0, 90, 180 or 270. The robot's camera
    # is mounted on its side (world-up is image-right), which 270 turns upright.
    rotate_deg: int = 0


@dataclass
class CalibrationSettings:
    """Quality gates for accepting a board calibration."""

    # The fit passes if it is within the pixel limit OR the millimetre limit. The pixel
    # limits suit a distant board (~2.5 px/mm, where 1.5 px is 0.6 mm); up close the
    # same physical error spans more pixels, so it is judged in millimetres.
    max_reprojection_rms_px: float = 1.5
    max_reprojection_max_px: float = 4.0
    max_reprojection_rms_mm: float = 0.6
    max_reprojection_max_mm: float = 1.6
    min_marker_side_px: float = 20.0
    # Black-PLA swatch ROI checks
    swatch_min_pixels: int = 150
    swatch_marker_margin_mm: float = 4.0  # keep clear of markers and their white border
    swatch_max_saturated_fraction: float = 0.02  # glare / clipped highlights
    swatch_max_lightness: float = 45.0  # Lab L* (0-100); paper is ~90+
    swatch_max_lightness_std: float = 12.0  # mixed region (swatch + paper edge)


@dataclass
class DetectionSettings:
    """Spear segmentation / measurement. EXPERIMENTAL defaults, tuned on simulated
    frames only: re-tune with real photos of known spears."""

    burst_frames: int = 5  # 3-7: median over a short burst
    min_valid_frames: int = 3
    search_x_min_mm: float = 0.0  # expected spear x-range on the board plane (sheet mm)
    search_x_max_mm: float = 210.0
    foreground_delta_e: float = 20.0  # Lab colour distance from backdrop => spear pixel
    glare_close_mm: float = 2.0  # horizontal closing bridges a specular stripe
    min_width_mm: float = 6.0
    max_width_mm: float = 16.0
    min_visible_height_mm: float = 20.0
    width_warn_tolerance_mm: float = 1.5  # apparent width vs 10 mm => depth warning only
    max_x_spread_mm: float = 3.0  # spear must not move during the burst
    # Base junction: searched only within +/- band of the board's 0 mm line.
    junction_band_mm: float = 2.0
    junction_min_delta_e: float = 12.0  # colour step / seam strength
    junction_min_width_dip: float = 0.25  # narrow neck at the joint (fraction)
    datum_uncertainty_mm: float = 1.0  # added when the 37 mm board line is used instead
    # Uncertainty model inputs
    edge_uncertainty_px: float = 0.75
    camera_distance_mm: float = 250.0  # PLACEHOLDER: measure on the robot
    depth_variation_mm: float = 2.0  # PLACEHOLDER: spear-vs-board depth variation
    # Board v2 (camera close-up, spear base below the view): the spear is looked for
    # in a column around the slot and must reach the bottom of what the camera sees.
    # Half-width of the searched area around the slot. Wide enough for the whole camera
    # view: the slot is where the gripper closes, not a condition for measuring.
    slot_search_half_width_mm: float = 45.0
    min_visible_tip_mm: float = 8.0  # at least this much spear must be in view
    slot_tolerance_mm: float = 2.0  # spear centre further than this from the slot: warning
    still_max_motion: float = 2.0  # grey levels; see camera.wait_until_still
    still_timeout_s: float = 1.0
    still_frames: int = 3  # frames in a row that must be still (~0.1 s at 30 fps)


@dataclass
class ColorSettings:
    """Black vs non-black, relative to the black-PLA swatch sampled at calibration."""

    # Tightened after a simulated dark-grey PLA (dL* 14.5) passed as BLACK at 15.
    black_max_delta_l: float = 8.0  # spear L* may exceed swatch L* by at most this
    black_max_chroma: float = 12.0
    nonblack_min_delta_l: float = 15.0  # clearly lighter; 8..15 is a deliberate UNKNOWN gap
    nonblack_min_chroma: float = 20.0  # clearly coloured
    min_sample_pixels: int = 50
    glare_keep_percentile: float = 70.0  # drop the brightest 30 % (specular highlights)
    require_backdrop_reference: bool = True  # no lighting reference => colour UNKNOWN
    max_lighting_gain: float = 1.5  # backdrop brighter/darker than this => UNKNOWN


@dataclass
class DecisionSettings:
    """Gates applied by decision.decide(). Defaults are conservative V1 guesses."""

    threshold_mm: float = HARVEST_THRESHOLD_MM
    max_uncertainty_mm: float = 5.0
    min_color_confidence: float = 0.6
    min_height_confidence: float = 0.5


@dataclass
class HarvestSettings:
    """Servo angles and speeds for the two arm actions (docs/SETUP_GROUND_TRUTH.md).

    PICK: the SWING servo whacks the spear off and returns to rest.
    BUNCH: the WRAP servo wraps the elastic round the spears, then the TIP servo tips the
    holder over so the bunch falls out. Each returns to its rest angle afterwards.

    The firmware steps a servo one degree every `*_ms_per_deg` (0 = jump straight there)
    and reports DONE when its count reaches the target. If that is faster than the servo
    can really turn, DONE arrives early: raise the value, or the settle time.
    """

    swing_rest_deg: int = 0  # towards the camera
    swing_spear_deg: int = 98  # end of the whack (aligned with the spear)
    swing_ms_per_deg: int = 5  # 98 degrees in about 0.5 s; 0 = as fast as the servo goes
    settle_after_hit_s: float = 0.10  # pause at the end of the whack before returning

    # PLACEHOLDERS: set from the real mechanism with the Testing-tab buttons.
    wrap_rest_deg: int = 0
    wrap_active_deg: int = 90  # elastic wrapped round the bunch
    wrap_ms_per_deg: int = 5
    settle_after_wrap_s: float = 0.50  # let the elastic seat before the holder tips
    tip_rest_deg: int = 0
    tip_active_deg: int = 90  # holder tipped over and out
    tip_ms_per_deg: int = 5
    settle_after_tip_s: float = 0.50  # let the bunch fall before the holder returns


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
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    color: ColorSettings = field(default_factory=ColorSettings)
    decision: DecisionSettings = field(default_factory=DecisionSettings)
    harvest: HarvestSettings = field(default_factory=HarvestSettings)
    serial: SerialSettings = field(default_factory=SerialSettings)
