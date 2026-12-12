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
# The one pass rule of the mat pipeline. Spears come in 2.5 mm steps: one of exactly
# 80.0 mm is rejected and 82.5 mm is the shortest that is picked, so the line sits
# midway and a measurement may be up to 1.25 mm off either way without changing sides.
PASS_LINE_MM = 81.25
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
    # is mounted on its side; which value turns it upright depends on how it is mounted
    # (270 on 2026-11-26, 90 as remounted on 2026-12-11).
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
    # Calibration mat: the spear's lightness is placed between the mat's black box (0)
    # and its grey spear zone (1), both read from the same frame as the spear.
    mat_black_max_fraction: float = 0.45  # at most this far from black towards the grey
    mat_black_max_chroma: float = 15.0
    mat_nonblack_min_fraction: float = 0.60  # 0.45..0.60 is a deliberate UNKNOWN gap
    mat_min_reference_contrast: float = 15.0  # grey L* minus black L*; less = unusable
    # BLACK also needs the spear's diffuse L* within this much of the black reference's
    # (the printed box, or a black PLA chip glued over it). Real black PLA is as dark as
    # printed black or darker; a dark grey or dark coloured spear is clearly lighter.
    mat_black_max_delta_l: float = 8.0
    # Diffuse lightness of the stem and of the black box: start at this percentile of
    # their L* (below any glare) and keep everything up to mat_glare_step_l above it.
    mat_dark_start_percentile: float = 10.0
    mat_glare_step_l: float = 6.0


@dataclass
class MatSettings:
    """Measuring against the calibration mat behind the spear (mat.py). EXPERIMENTAL
    defaults, tuned on simulated frames only."""

    spear_diameter_mm: float = 9.0  # measured on the robot; sets the mat's magnification
    # Camera-to-mat distance / camera-to-spear distance. 0 = measure it from each
    # spear's width; a value above 0 fixes it (use once the distances are known).
    mat_magnification: float = 0.0
    min_magnification: float = 0.9  # a measured value outside this range is refused
    max_magnification: float = 2.2
    min_magnification_uncertainty: float = 0.02  # relative; floor for the width-based value
    line_offset_mm: float = 0.0  # mat mm; + moves the 80 mm line down the mat (fine nudge)
    min_spear_width_mm: float = 6.0  # apparent width on the mat: 9 mm times 1..2
    max_spear_width_mm: float = 22.0
    bottom_band_mm: float = 8.0  # a spear is solid in this band above the zone's bottom
    bottom_margin_mm: float = 2.0  # rows right at the mat's cut edge are not trusted
    taper_mm: float = 15.0  # spear mm below the tip left out of the width measurement
    chip_inset_mm: float = 2.0  # colour boxes are sampled this far inside their outline
    roi_margin_mm: float = 4.0  # the automatic rectangle is the mat plus this much
    # The analysed rectangle (image px, end exclusive) and the picture size it was set
    # on. All zero: no rectangle. It is only used on a picture of that same size.
    roi_x0: int = 0
    roi_y0: int = 0
    roi_x1: int = 0
    roi_y1: int = 0
    roi_image_width: int = 0
    roi_image_height: int = 0
    # Systematic allowance added to every reported height uncertainty: placing the 80 mm
    # line (by eye, or by "zero on a known spear") and the tip finder's shape bias. Random
    # terms do not cover these. Lower it only after zeroing on known spears.
    alignment_uncertainty_mm: float = 0.3
    # Spear pixels must be at least this far from the grey towards the stem's own colour
    # (0 = grey, 1 = stem, measured in Lab). Between this and shadow_max_fraction a pixel
    # could be either spear or a dark shadow on the mat.
    spear_core_fraction: float = 0.8
    shadow_max_fraction: float = 0.45
    # Tip shape: the top of a spear is a nub no wider than this (spear mm) ...
    max_nub_width_mm: float = 5.5
    # ... and the stem's full width is reached within this far below the tip (spear mm).
    max_taper_mm: float = 22.0
    # A spear tilted against the mat's vertical by more than this gets a warning.
    tilt_warn_deg: float = 2.0
    # With a mat found earlier (reference_fit): outline corners may differ by at most this.
    reference_fit_tolerance_px: float = 3.0


@dataclass
class DecisionSettings:
    """Gates applied by decision.decide() (old board) and decision.decide_on_mat()
    (calibration mat). Defaults are conservative V1 guesses."""

    threshold_mm: float = HARVEST_THRESHOLD_MM  # old board pipeline only
    max_uncertainty_mm: float = 5.0  # old board pipeline only
    # Mat pipeline: picked only if the measured height is above this line (and black).
    pass_line_mm: float = PASS_LINE_MM
    # Mat pipeline: a height less certain than this cannot tell 80 from 82.5 mm.
    max_mat_uncertainty_mm: float = 1.25
    min_color_confidence: float = 0.6
    min_height_confidence: float = 0.5


@dataclass
class HarvestSettings:
    """Servo angles and speeds for one pick (docs/SETUP_GROUND_TRUTH.md).

    The firmware steps a servo one degree every `ms_per_deg` and reports DONE when its
    count reaches the target. If that is faster than the servo can really turn, DONE
    arrives early: raise the value, or the settle time, if the gripper closes too soon.
    """

    # Pick routine agreed 2026-12-12, as reported by the team (not yet re-verified).
    # Each angle is one step, so any single step can be changed on its own.
    swing_rest_deg: int = 0  # out of the camera's view: swung here before measuring
    swing_wait_deg: int = 140  # start/wait pose; also where a pick or a reject ends
    grip_start_deg: int = 170  # gripper angle when the arm is powered up (closed)
    swing_approach_deg: int = 140  # pick step 1: in front of the spear
    grip_open_deg: int = 120  # pick step 2: open
    swing_spear_deg: int = 163  # pick step 3: advanced onto the spear
    grip_closed_deg: int = 170  # pick step 4: closed on the spear
    swing_shake_out_deg: int = 100  # pick step 5: pull away
    swing_shake_back_deg: int = 150  # pick step 6: swing back, shakes a stuck spear loose
    swing_release_deg: int = 50  # pick step 7: release position
    grip_release_deg: int = 140  # pick step 8: open to drop the spear (left here after)
    # Buncher on D10. Bunch routine as reported by the team 2026-12-12 (not yet verified
    # by this software): step from rest up to open, hold, then step back to rest.
    bunch_rest_deg: int = 0  # holds the bunch
    bunch_open_deg: int = 60  # releases the bunch
    bunch_step_deg: int = 10  # each increment; the last one may be shorter
    bunch_step_pause_s: float = 0.2  # pause after each increment
    bunch_hold_s: float = 3.0  # time held open before going back
    swing_ms_per_deg: int = 5  # 98 degrees in about 0.5 s
    grip_ms_per_deg: int = 3  # open to closed in about 0.5 s
    bunch_ms_per_deg: int = 3
    settle_after_swing_s: float = 0.10
    # Seen on the robot 2026-11-26: with 0.15 s the arm swung away before the jaws had
    # closed. The gripper closes reliably when given 2 s; 0.6 s is a first, untuned cut.
    settle_after_close_s: float = 0.60
    settle_after_open_s: float = 0.15  # the spear drops as soon as the jaws start to open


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
    mat: MatSettings = field(default_factory=MatSettings)
    harvest: HarvestSettings = field(default_factory=HarvestSettings)
    serial: SerialSettings = field(default_factory=SerialSettings)
