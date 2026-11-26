"""EXPERIMENTAL spear detection, height measurement and analysis pipeline.

NOT VALIDATED on real photos: thresholds were tuned on SIMULATED frames only.

Method (side view, spear standing in the calibrated board plane):
1. Rectify the search region through the board homography, so image rows are
   sheet-y (vertical mm) and columns are sheet-x, even if the camera is tilted.
2. Spear pixels = Lab colour distance from the backdrop > threshold; morphological
   closing bridges the specular stripe; pick the spear-shaped connected component
   nearest the centre of the configured x-range (spears land at different x).
3. Tip = sub-pixel half-contrast edge at the top of the central columns.
4. Base junction = searched only within +/- junction_band_mm of the board's 0 mm
   line: a narrow neck (gap) or a colour step/seam. If none is clear, fall back to
   the 37 mm board datum with an added datum uncertainty.
5. Burst: median height; uncertainty is a conservative *sum* of edge, base,
   calibration, depth (board-plane assumption) and frame-to-frame terms.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from me320_sensing.calibration import BoardCalibration, any_board_markers, sheet_to_image
from me320_sensing.color import (
    PatchStats,
    classify_burst,
    classify_frame,
    lab_pixels,
    patch_stats,
    spear_color_stats,
)
from me320_sensing.config import (
    SHEET_CUT_Y_MM,
    SPEAR_DIAMETER_MM,
    SPEAR_ZERO_Y_MM,
    ColorSettings,
    DecisionSettings,
    DetectionSettings,
)
from me320_sensing.decision import decide
from me320_sensing.models import (
    ColorClass,
    ColorEstimate,
    Decision,
    DecisionResult,
    HeightEstimate,
)

EXPERIMENTAL_NOTE = "EXPERIMENTAL: length/colour algorithm not validated on real spears"
_TOP_MARGIN_MM = 115.0  # rectified region starts this far above the 0 mm line
BACKDROP_STRIP_MM = 8.0  # top of the view: above the tallest spear, backdrop only
# Board v2 view (spear heights): from above the printed black square down to below
# anything the mounted camera can see. The top strip is blank paper / plain backdrop.
_V2_VIEW_TOP_HEIGHT_MM = 162.0
_V2_VIEW_BOTTOM_HEIGHT_MM = 35.0
_FLATTEN_MM = 40.0  # lighting is evened out over this width: a spear plus a marker fit in it


# ------------------------------------------------------------ rectified view


@dataclass(frozen=True)
class ViewGeometry:
    """Rectified pixel (col, row) <-> sheet mm (x0 + col/s, y0 + row/s)."""

    x0_mm: float
    y0_mm: float
    px_per_mm: float
    width: int
    height: int

    def to_image_matrix(self, homography: np.ndarray) -> np.ndarray:
        s = self.px_per_mm
        view_to_sheet = np.array([[1 / s, 0, self.x0_mm], [0, 1 / s, self.y0_mm], [0, 0, 1]])
        return homography @ view_to_sheet

    def row(self, y_mm: float) -> float:
        return (y_mm - self.y0_mm) * self.px_per_mm

    def y_mm(self, row: float) -> float:
        return self.y0_mm + row / self.px_per_mm

    def x_mm(self, col: float) -> float:
        return self.x0_mm + col / self.px_per_mm


def make_view_geometry(cal: BoardCalibration, settings: DetectionSettings) -> ViewGeometry:
    # Oversample ~2x the native scale so sub-pixel edges and the +/-2 mm band span
    # enough rows; interpolation adds no information, only finer bookkeeping.
    s = float(np.clip(2 * (cal.px_per_mm_at_spear or 3.0), 3.0, 8.0))
    spec = cal.spec
    if spec.slot_mm is not None:  # close-up board: a column around the slot
        half = settings.slot_search_half_width_mm
        x0, x1 = spec.slot_mm[0] - half, spec.slot_mm[0] + half
        y0 = spec.height_to_y(_V2_VIEW_TOP_HEIGHT_MM)
        y1 = spec.height_to_y(_V2_VIEW_BOTTOM_HEIGHT_MM)
    else:
        x0, x1 = settings.search_x_min_mm, settings.search_x_max_mm
        y0, y1 = SPEAR_ZERO_Y_MM - _TOP_MARGIN_MM, SHEET_CUT_Y_MM - 1.0
    return ViewGeometry(x0, y0, s, int(math.ceil((x1 - x0) * s)), int(math.ceil((y1 - y0) * s)))


def rectify(image: np.ndarray, geo: ViewGeometry, homography: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(
        image,
        geo.to_image_matrix(homography),
        (geo.width, geo.height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def backdrop_strip_pixels(view: np.ndarray, valid: np.ndarray, geo: ViewGeometry) -> np.ndarray:
    rows = int(BACKDROP_STRIP_MM * geo.px_per_mm)
    return view[:rows][valid[:rows]]


def _apply_gain(bgr: np.ndarray, gain: float | None) -> np.ndarray:
    if gain is None:
        return bgr
    return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def capture_backdrop_reference(
    frames: list[np.ndarray], cal: BoardCalibration, settings: DetectionSettings | None = None
) -> tuple[PatchStats | None, list[str]]:
    """Sample the empty backdrop (board removed) where detection measures lighting."""
    if cal.homography is None or not frames:
        return None, ["calibrate the board first"]
    geo = make_view_geometry(cal, settings or DetectionSettings())
    h, w = frames[0].shape[:2]
    valid = rectify(np.full((h, w), 255, np.uint8), geo, cal.homography) > 0
    px = [backdrop_strip_pixels(rectify(f, geo, cal.homography), valid, geo) for f in frames]
    pixels = np.concatenate(px) if px else np.empty((0, 3), np.uint8)
    if len(pixels) < 100:
        return None, ["backdrop strip is outside the camera image"]
    stats = patch_stats(pixels)
    problems = []
    # A close-up board may stay behind the spear as the backdrop; the v1 sheet may not.
    if cal.spec.slot_mm is None and any_board_markers(frames[0]):
        problems.append("calibration board still in view: remove it first")
    if stats.saturated_fraction > 0.05:
        problems.append("backdrop overexposed (clipped): reduce light or exposure")
    if stats.lab_median[0] < 30:
        problems.append("backdrop too dark for a lighting reference")
    if stats.lightness_std > 15:
        problems.append("backdrop strip not uniform: remove the board and objects above spears")
    return (None, problems) if problems else (stats, [])


# ------------------------------------------------------------ single frame


@dataclass(frozen=True)
class FrameMeasurement:
    found: bool
    reason: str = ""
    x_mm: float = math.nan
    tip_y_mm: float = math.nan
    junction_y_mm: float | None = None  # None: no clear joint inside the band
    junction_cue: str = ""
    width_mm: float = math.nan
    color_stats: PatchStats | None = None
    candidates: int = 0
    lighting_gain: float | None = None  # reference / current backdrop brightness
    contour: np.ndarray | None = None  # rectified px, for the overlay
    tip_obscured: bool = False  # the tip ends against something dark beside it (a marker)


def _subpixel_peak(values: np.ndarray, i: int) -> float:
    if 0 < i < len(values) - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        denom = a - 2 * b + c
        if denom != 0:
            return i + float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
    return float(i)


def _tip_row(dist: np.ndarray, comp: np.ndarray, cols: range, edge_level: float) -> float | None:
    """Median sub-pixel row where each central column crosses the half-contrast level."""
    rows = []
    for c in cols:
        top = int(np.argmax(comp[:, c]))
        if not comp[top, c]:
            continue
        for r in range(max(top - 3, 1), min(top + 4, dist.shape[0])):
            lo, hi = dist[r - 1, c], dist[r, c]
            if lo < edge_level <= hi:
                rows.append(r - 1 + (edge_level - lo) / (hi - lo))
                break
    return float(np.median(rows)) if rows else None


def _find_junction(
    fg: np.ndarray,
    lab: np.ndarray,
    geo: ViewGeometry,
    center_col: int,
    width_px: float,
    s: DetectionSettings,
) -> tuple[float | None, str]:
    """Joint row inside +/- band of the 0 mm line, or (None, reason).

    Cues are scored over a wider window than the band, and a joint is accepted only
    if the *strongest* response lies inside the band: otherwise a joint just outside
    the band would leak in through the comparison windows.
    """
    ppm = geo.px_per_mm
    zr = geo.row(SPEAR_ZERO_Y_MM)
    band = s.junction_band_mm * ppm
    r0, r1 = int(math.floor(zr - band)), int(math.ceil(zr + band))
    k = max(int(round(1.5 * ppm)), 2)  # comparison window for the colour cue
    e0, e1 = r0 - 2 * k, r1 + 2 * k  # extended scoring range
    ref_lo, ref_hi = int(zr - 9 * ppm), int(zr + 9 * ppm)
    if ref_lo < 0 or ref_hi >= fg.shape[0]:
        return None, "joint region outside the view"

    def in_band(row: float) -> bool:
        return r0 <= row <= r1

    # Cue A: narrow neck (a gap at the joint shows backdrop either side).
    half = int(0.75 * width_px)
    cols = slice(max(center_col - half, 0), center_col + half + 1)
    widths = fg[:, cols].sum(axis=1).astype(np.float64)
    ref = np.median(np.r_[widths[ref_lo:e0], widths[e1 + 1 : ref_hi]])
    if ref > 0:
        dip = 1.0 - widths[e0 : e1 + 1] / ref
        peak = int(np.argmax(dip))
        if dip[peak] >= s.junction_min_width_dip:
            strong = np.flatnonzero(dip >= s.junction_min_width_dip)
            strong = strong[np.abs(strong - peak) <= 2 * k]  # the neck around the peak
            row = e0 + float(np.average(strong, weights=dip[strong]))
            if in_band(row):
                return row, "neck"
            return None, "joint-like neck found outside the band (ignored)"

    # Cue B: colour step or seam line in the central columns.
    q = max(int(0.25 * width_px), 1)
    prof = np.median(lab[:, center_col - q : center_col + q + 1], axis=1)  # (rows, 3)
    scores = np.zeros(e1 - e0 + 1)
    for j, r in enumerate(range(e0, e1 + 1)):
        above, below = prof[r - k : r].mean(axis=0), prof[r + 1 : r + 1 + k].mean(axis=0)
        step = np.linalg.norm(above - below)
        peak_score = np.linalg.norm(prof[r] - (above + below) / 2)
        scores[j] = max(step, peak_score)
    best = int(np.argmax(scores))
    if scores[best] >= s.junction_min_delta_e:
        row = e0 + _subpixel_peak(scores, best)
        if in_band(row):
            return row, "colour"
        return None, "joint-like colour change found outside the band (ignored)"
    return None, "no clear joint in band"


def foreground(
    view: np.ndarray,
    valid: np.ndarray,
    geo: ViewGeometry,
    s: DetectionSettings,
    flatten_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(Lab image, colour distance from backdrop, raw spear mask) or None if no pixels.

    With `flatten_mm`, uneven lighting is removed first: along each row the backdrop
    brightness is taken as the bright envelope over that width (wider than a spear
    plus a marker), so a shaded part of the backdrop is not mistaken for an object.
    """
    lab = lab_pixels(view.reshape(-1, 3)).reshape(view.shape)
    if flatten_mm is not None and valid.any():
        k = max(int(round(flatten_mm * geo.px_per_mm)), 3) | 1
        lightness = np.where(valid, lab[..., 0], 0.0).astype(np.float32)
        envelope = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
        lab[..., 0] += float(np.median(envelope[valid])) - envelope
    rows = int(BACKDROP_STRIP_MM * geo.px_per_mm)
    bg_px = lab[:rows][valid[:rows]]
    if len(bg_px) < 100:
        bg_px = lab[valid]
    if len(bg_px) == 0:
        return None
    dist = np.linalg.norm(lab - np.median(bg_px, axis=0), axis=2)
    dist[~valid] = 0.0
    return lab, dist, (dist > s.foreground_delta_e).astype(np.uint8)


def measure_frame(
    view: np.ndarray,
    valid: np.ndarray,
    geo: ViewGeometry,
    s: DetectionSettings,
    color_settings: ColorSettings,
    backdrop_ref_luma: float | None = None,
) -> FrameMeasurement:
    ppm = geo.px_per_mm
    seg = foreground(view, valid, geo, s)
    if seg is None:
        return FrameMeasurement(False, "search region is outside the camera image")
    lab, dist, fg = seg
    # Lighting gain vs the reference backdrop; applied to stem pixels before colour.
    gain = None
    bg_bgr = backdrop_strip_pixels(view, valid, geo)
    if backdrop_ref_luma is not None and len(bg_bgr) >= 100:
        luma_now = float(np.mean(np.median(bg_bgr, axis=0)))
        gain = backdrop_ref_luma / luma_now if luma_now > 0 else None

    kx = max(int(round(s.glare_close_mm * ppm)), 1) | 1
    ky = max(int(round(1.5 * ppm)), 1) | 1
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
    k_open = max(int(round(1.0 * ppm)), 1) | 1
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

    zr = geo.row(SPEAR_ZERO_Y_MM)
    need_bottom = geo.row(SPEAR_ZERO_Y_MM + s.junction_band_mm + 1.0)
    need_top = geo.row(SPEAR_ZERO_Y_MM - s.min_visible_height_mm)
    center_x = (geo.width - 1) / 2
    candidates = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        if not (s.min_width_mm * ppm <= w <= 1.5 * s.max_width_mm * ppm):
            continue
        if y > need_top or y + h - 1 < need_bottom:
            continue
        candidates.append(i)
    if not candidates:
        return FrameMeasurement(False, "no spear-like object (with visible base) in search range")
    best = min(candidates, key=lambda i: abs(centroids[i][0] - center_x))
    comp = labels == best

    # Stem rows between tip and joint (away from both) give width and interior colour.
    top_row = int(stats[best][1])
    stem = slice(int(top_row + 5 * ppm), int(zr - 5 * ppm))
    row_widths = comp[stem].sum(axis=1)
    if len(row_widths) == 0 or row_widths.max() == 0:
        return FrameMeasurement(False, "visible stem too short", candidates=len(candidates))
    width_px = float(np.median(row_widths[row_widths > 0]))
    center_col = int(round(centroids[best][0]))
    q = max(int(0.25 * width_px), 1)
    central = range(max(center_col - q, 0), min(center_col + q + 1, geo.width))

    stem_mask = np.zeros_like(comp)
    stem_mask[stem, central.start : central.stop] = comp[stem, central.start : central.stop]
    stem_contrast = float(np.median(dist[stem_mask])) if stem_mask.any() else 0.0
    tip_row = _tip_row(dist, comp, central, 0.5 * stem_contrast)
    if tip_row is None:
        return FrameMeasurement(False, "tip edge not found", candidates=len(candidates))

    junction_row, cue = _find_junction(fg, lab, geo, center_col, width_px, s)
    contours, _ = cv2.findContours(
        comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return FrameMeasurement(
        found=True,
        x_mm=geo.x_mm(centroids[best][0]),
        tip_y_mm=geo.y_mm(tip_row),
        junction_y_mm=None if junction_row is None else geo.y_mm(junction_row),
        junction_cue=cue,
        width_mm=width_px / ppm,
        color_stats=spear_color_stats(_apply_gain(view[stem_mask], gain), color_settings),
        lighting_gain=gain,
        candidates=len(candidates),
        contour=max(contours, key=cv2.contourArea) if contours else None,
    )


def _apex_row(
    dist: np.ndarray, col_lo: int, col_hi: int, top_row: int, level: float, ppm: float
) -> float | None:
    """Sub-pixel row of the very top of a (possibly pointed) spear.

    Scans down the spear's columns for the first row where at least 0.5 mm of width is
    above the half-contrast level. Works on the raw colour distance, because the mask
    clean-up that removes printed lines also shaves a pointed tip.
    """
    k = max(int(round(0.5 * ppm)), 2)
    r0 = max(int(top_row - 4 * ppm), 1)
    r1 = min(int(top_row + 4 * ppm), dist.shape[0] - 1)
    strength = np.sort(dist[r0 - 1 : r1 + 1, col_lo : col_hi + 1], axis=1)[:, -k]
    # A printed line behind the spear can cross the level by itself: the tip is the
    # start of the run that stays above the level down to the detected stem.
    above = strength >= level
    start = len(above) - 1
    if not above[start]:
        return None
    while start > 0 and above[start - 1]:
        start -= 1
    if start == 0:
        return float(r0 - 1)
    lo, hi = strength[start - 1], strength[start]
    return r0 - 1 + start - 1 + float((level - lo) / (hi - lo))


def measure_frame_tip_only(
    view: np.ndarray,
    valid: np.ndarray,
    geo: ViewGeometry,
    s: DetectionSettings,
    color_settings: ColorSettings,
    backdrop_ref_luma: float | None = None,
) -> FrameMeasurement:
    """Measure a spear whose base is below the camera's view (board v2).

    The spear is the spear-wide object that rises from the bottom edge of what the
    camera sees. Only its tip is located; the caller takes the base from the board.
    """
    ppm = geo.px_per_mm
    seg = foreground(view, valid, geo, s, _FLATTEN_MM)
    if seg is None:
        return FrameMeasurement(False, "search region is outside the camera image")
    lab, dist, fg = seg
    gain = None
    bg_bgr = backdrop_strip_pixels(view, valid, geo)
    if backdrop_ref_luma is not None and len(bg_bgr) >= 100:
        luma_now = float(np.mean(np.median(bg_bgr, axis=0)))
        gain = backdrop_ref_luma / luma_now if luma_now > 0 else None

    k_open = max(int(round(1.5 * ppm)), 1) | 1  # removes printed scale lines behind the spear
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    kx = max(int(round(s.glare_close_mm * ppm)), 1) | 1
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((k_open, kx), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

    if not valid.any():
        return FrameMeasurement(False, "search region is outside the camera image")
    # A spear is a spear-wide run of columns that is solid in the band just above the
    # bottom of what the camera sees. Looking only at that band keeps a spear apart
    # from anything it passes in front of higher up (a calibration marker).
    rows_idx = np.arange(geo.height)[:, None]
    col_bottom = np.where(valid.any(axis=0), geo.height - 1 - np.argmax(valid[::-1], axis=0), -1)
    band = max(int(round(s.min_visible_tip_mm * ppm)), 2)
    edge = max(int(round(2.0 * ppm)), 1)  # rows right at the image edge are unreliable
    in_band = (rows_idx <= col_bottom - edge) & (rows_idx > col_bottom - edge - band)
    filled = (closed.astype(bool) & in_band).sum(axis=0) >= 0.8 * band
    filled &= col_bottom >= edge + band
    candidates = [
        (lo, hi)
        for lo, hi in _runs(filled)
        if s.min_width_mm * ppm <= hi - lo + 1 <= 1.5 * s.max_width_mm * ppm
    ]
    if not candidates:
        return FrameMeasurement(False, "no spear rising from the bottom of the view")
    center_x = (geo.width - 1) / 2  # the slot: prefer the spear nearest to it
    run_lo, run_hi = min(candidates, key=lambda r: abs((r[0] + r[1]) / 2 - center_x))
    # Tight, so a marker beside or behind the spear is not taken as part of it.
    margin = max(int(round(0.75 * ppm)), 1)
    strip_lo, strip_hi = max(run_lo - margin, 0), min(run_hi + margin, geo.width - 1)
    bottom = int(col_bottom[run_lo : run_hi + 1].min())
    _count, strip_labels = cv2.connectedComponents(
        np.ascontiguousarray(closed[:, strip_lo : strip_hi + 1]), connectivity=8
    )
    seed = strip_labels[bottom - edge - band + 1 : bottom - edge + 1]
    seed = seed[:, run_lo - strip_lo : run_hi - strip_lo + 1]
    seed_ids = seed[seed > 0]
    if len(seed_ids) == 0:
        return FrameMeasurement(False, "no spear rising from the bottom of the view")
    comp = np.zeros(closed.shape, bool)
    comp[:, strip_lo : strip_hi + 1] = strip_labels == np.bincount(seed_ids).argmax()

    top_row = int(np.flatnonzero(comp.any(axis=1))[0])
    # Dark beside the tip, outside the spear's own columns: the tip is against a marker
    # (or another dark object) and cannot be told apart from it.
    side = max(int(round(3.0 * ppm)), 1)
    tip_rows = slice(top_row, min(top_row + side, geo.height))
    flanks = [
        closed[tip_rows, max(strip_lo - side, 0) : strip_lo],
        closed[tip_rows, strip_hi + 1 : strip_hi + 1 + side],
    ]
    tip_obscured = any(f.size > 0 and f.mean() > 0.4 for f in flanks)
    stem = slice(int(top_row + 5 * ppm), int(bottom - 1 * ppm))
    row_widths = comp[stem].sum(axis=1)
    if len(row_widths) == 0 or row_widths.max() == 0:
        return FrameMeasurement(False, "visible stem too short", candidates=len(candidates))
    width_px = float(np.median(row_widths[row_widths > 0]))
    stem_cols = np.flatnonzero(comp[stem].any(axis=0))
    center_col = int(round((stem_cols[0] + stem_cols[-1]) / 2))
    q = max(int(0.25 * width_px), 1)
    central = range(max(center_col - q, 0), min(center_col + q + 1, geo.width))

    stem_mask = np.zeros_like(comp)
    stem_mask[stem, central.start : central.stop] = comp[stem, central.start : central.stop]
    stem_contrast = float(np.median(dist[stem_mask])) if stem_mask.any() else 0.0
    tip_row = _apex_row(dist, stem_cols[0], stem_cols[-1], top_row, 0.5 * stem_contrast, ppm)
    if tip_row is None:
        return FrameMeasurement(False, "tip edge not found", candidates=len(candidates))
    contours, _ = cv2.findContours(
        comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return FrameMeasurement(
        found=True,
        x_mm=geo.x_mm(center_col),
        tip_y_mm=geo.y_mm(tip_row),
        junction_y_mm=None,
        junction_cue="base below the view",
        width_mm=width_px / ppm,
        color_stats=spear_color_stats(_apply_gain(view[stem_mask], gain), color_settings),
        lighting_gain=gain,
        candidates=len(candidates),
        contour=max(contours, key=cv2.contourArea) if contours else None,
        tip_obscured=tip_obscured,
    )


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of every run of True values."""
    change = np.diff(np.concatenate(([False], flags, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


# ------------------------------------------------------------ burst analysis


@dataclass(frozen=True)
class SpearAnalysis:
    decision: DecisionResult
    height: HeightEstimate | None
    color: ColorEstimate
    frames: tuple[FrameMeasurement, ...] = ()
    base_y_mm: float | None = None
    base_source: str = ""  # "joint (neck)", "joint (colour)", "37 mm datum"
    tip_y_mm: float | None = None
    x_mm: float | None = None
    # Spear centre minus slot centre (+ = right). A guide for picking: the spear is
    # measured wherever it stands in the view. None when the board has no slot.
    slot_offset_mm: float | None = None
    uncertainty_terms: dict[str, float] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    geometry: ViewGeometry | None = None
    notes: tuple[str, ...] = (EXPERIMENTAL_NOTE,)
    # Last frame of the burst, as the algorithm saw it (for the debug panels).
    debug_view: np.ndarray | None = None  # rectified BGR
    debug_mask: np.ndarray | None = None  # raw spear-pixel mask (0/1)


def _classify_color(
    good: list[FrameMeasurement], cal: BoardCalibration, cs: ColorSettings
) -> ColorEstimate:
    """Per-frame classification + vote, gated on the lighting reference."""
    if cal.swatch is None:
        return ColorEstimate(ColorClass.UNKNOWN, 0.0, ("no black-PLA swatch selected",))
    if cal.backdrop_reference is None and cs.require_backdrop_reference:
        return ColorEstimate(
            ColorClass.UNKNOWN, 0.0, ("no backdrop lighting reference: capture one first",)
        )
    gains = [m.lighting_gain for m in good if m.lighting_gain is not None]
    warnings: tuple[str, ...] = ()
    if gains:
        g = float(np.median(gains))
        if not 1 / cs.max_lighting_gain <= g <= cs.max_lighting_gain:
            return ColorEstimate(
                ColorClass.UNKNOWN,
                0.0,
                (f"lighting changed x{1 / g:.2f} since calibration: recapture references",),
            )
        if abs(g - 1) > 0.1:
            warnings = (f"lighting changed x{1 / g:.2f} since calibration (compensated)",)
    estimate = classify_burst([classify_frame(m.color_stats, cal.swatch.stats, cs) for m in good])
    return ColorEstimate(estimate.color, estimate.confidence, estimate.warnings + warnings)


def _unknown(reason: str, frames=(), timings=None, **debug) -> SpearAnalysis:
    color = ColorEstimate(ColorClass.UNKNOWN, 0.0)
    decision = DecisionResult(Decision.UNKNOWN, (reason,))
    return SpearAnalysis(decision, None, color, tuple(frames), timings_ms=timings or {}, **debug)


def analyze_burst(
    frames: list[np.ndarray],
    cal: BoardCalibration,
    detection: DetectionSettings | None = None,
    color_settings: ColorSettings | None = None,
    decision_settings: DecisionSettings | None = None,
    camera_index: int | None = None,
) -> SpearAnalysis:
    """Measure a burst of frames and run the shared decision function."""
    ds = detection or DetectionSettings()
    cs = color_settings or ColorSettings()
    t_start = time.perf_counter()
    if not frames:
        return _unknown("no frames captured")
    if cal.homography is None or not cal.px_per_mm_at_spear:
        return _unknown("calibration missing or invalid")
    spec = cal.spec
    measure = measure_frame if spec.slot_mm is None else measure_frame_tip_only
    h_img, w_img = frames[0].shape[:2]
    cal_problems = list(cal.problems) + cal.compatibility_problems(w_img, h_img, camera_index)

    geo = make_view_geometry(cal, ds)
    ref = cal.backdrop_reference
    ref_luma = float(np.mean(ref.median_bgr)) if ref is not None else None
    valid = rectify(np.full((h_img, w_img), 255, np.uint8), geo, cal.homography) > 0
    measurements = []
    for frame in frames:
        view = rectify(frame, geo, cal.homography)
        measurements.append(measure(view, valid, geo, ds, cs, ref_luma))
    timings = {"measure_total": (time.perf_counter() - t_start) * 1000}
    timings["per_frame"] = timings["measure_total"] / len(frames)
    seg = foreground(view, valid, geo, ds, None if spec.slot_mm is None else _FLATTEN_MM)
    debug = {
        "geometry": geo,
        "debug_view": view,
        "debug_mask": None if seg is None else seg[2],
    }

    good = [m for m in measurements if m.found]
    warnings: list[str] = []
    if len(good) < min(ds.min_valid_frames, len(frames)):
        reasons = sorted({m.reason for m in measurements if not m.found})
        return _unknown(
            f"spear found in only {len(good)}/{len(frames)} frames: {'; '.join(reasons)}",
            measurements,
            timings,
            **debug,
        )
    if len(good) < len(frames):
        warnings.append(f"spear missed in {len(frames) - len(good)}/{len(frames)} frames")
    if max(m.candidates for m in good) > 1:
        warnings.append("several spear-like objects in range: measured the most central one")
    xs = [m.x_mm for m in good]
    if max(xs) - min(xs) > ds.max_x_spread_mm:
        return _unknown(
            "spear moved during the burst (wait until stationary)", measurements, timings, **debug
        )

    # Base: the joint if it is found consistently, otherwise the 37 mm board datum.
    joints = [m.junction_y_mm for m in good if m.junction_y_mm is not None]
    native_ppm = cal.px_per_mm_at_spear
    edge_mm = ds.edge_uncertainty_px / native_ppm
    if len(joints) >= math.ceil(0.6 * len(good)) and np.ptp(joints) <= 1.0:
        base_y = float(np.median(joints))
        cues = sorted({m.junction_cue for m in good if m.junction_y_mm is not None})
        base_source = f"joint ({'/'.join(cues)})"
        u_base = max(float(np.ptp(joints)) / 2, edge_mm)
    else:
        base_y = spec.zero_y_mm
        base_source = "37 mm datum"
        u_base = ds.datum_uncertainty_mm
        warnings.append(
            f"joint not clearly visible: using the board's 0 mm line (±{u_base:.1f} mm)"
        )

    heights = np.array([base_y - m.tip_y_mm for m in good])
    height = float(np.median(heights))
    terms = {
        "tip edge": edge_mm,
        "base": u_base,
        "calibration": 2 * (cal.reprojection_rms_mm or 0.0),
        "depth (board plane)": abs(height) * ds.depth_variation_mm / ds.camera_distance_mm,
        "frame spread": float(np.ptp(heights)) / 2,
    }
    uncertainty = float(sum(terms.values()))

    width = float(np.median([m.width_mm for m in good]))
    confidence = len(good) / len(frames) * (1.0 if base_source != "37 mm datum" else 0.85)
    if abs(width - SPEAR_DIAMETER_MM) > ds.width_warn_tolerance_mm:
        warnings.append(
            f"apparent width {width:.1f} mm (expected {SPEAR_DIAMETER_MM:.0f}): spear may be "
            "at a different depth than the board, so height may be scaled"
        )
        confidence *= 0.8
    slot_offset = None
    if spec.slot_mm is not None:
        if sum(m.tip_obscured for m in good) * 2 > len(good):
            warnings.append(
                "the tip is against a calibration marker, so the height may be wrong: "
                "move the spear towards the slot, or take the board away"
            )
        offset = slot_offset = float(np.median(xs)) - spec.slot_mm[0]
        if abs(offset) > ds.slot_tolerance_mm:
            side = "right" if offset > 0 else "left"
            warnings.append(
                f"spear is {abs(offset):.1f} mm {side} of the slot centre "
                f"(allowed {ds.slot_tolerance_mm:.1f} mm)"
            )
    height_est = HeightEstimate(height, uncertainty, confidence, tuple(warnings))

    color = _classify_color(good, cal, cs)
    decision = decide(not cal_problems and cal.valid, height_est, color, decision_settings)
    if cal_problems:
        decision = DecisionResult(
            decision.decision,
            decision.reasons + tuple(cal_problems),
            decision.height_mm,
            decision.uncertainty_mm,
            decision.color,
            decision.confidence,
            decision.warnings,
        )
    timings["total"] = (time.perf_counter() - t_start) * 1000
    return SpearAnalysis(
        decision=decision,
        height=height_est,
        color=color,
        frames=tuple(measurements),
        base_y_mm=base_y,
        base_source=base_source,
        tip_y_mm=base_y - height,
        x_mm=float(np.median(xs)),
        slot_offset_mm=slot_offset,
        uncertainty_terms=terms,
        timings_ms=timings,
        **debug,
    )


# ------------------------------------------------------------ overlay

_DECISION_COLORS = {
    Decision.ELIGIBLE: (60, 170, 60),
    Decision.REJECT: (40, 40, 220),
    Decision.UNKNOWN: (0, 170, 230),
}


def draw_detection_overlay(
    image: np.ndarray, analysis: SpearAnalysis, cal: BoardCalibration
) -> np.ndarray:
    """Copy of `image` with search band, outline, tip/base marks and the result."""
    out = image.copy()
    H, geo = cal.homography, analysis.geometry
    if H is not None and geo is not None:
        x0, x1 = geo.x0_mm, geo.x0_mm + geo.width / geo.px_per_mm
        for dy in (-1, 1):  # junction search band
            y = cal.spec.zero_y_mm + dy * 2.0
            a, b = sheet_to_image(H, [[x0, y], [x1, y]])
            cv2.line(out, _pt(a), _pt(b), (160, 160, 160), 1, cv2.LINE_AA)
        last = next((m for m in reversed(analysis.frames) if m.found), None)
        if last is not None and last.contour is not None:
            c = last.contour.reshape(-1, 2).astype(np.float64)
            pts_mm = np.c_[geo.x_mm(c[:, 0]), geo.y_mm(c[:, 1])]
            poly = np.round(sheet_to_image(H, pts_mm)).astype(np.int32)
            cv2.polylines(out, [poly], True, (255, 200, 0), 1, cv2.LINE_AA)
        if analysis.x_mm is not None and analysis.tip_y_mm is not None:
            x = analysis.x_mm
            base_color = (60, 170, 60) if "joint" in analysis.base_source else (0, 140, 255)
            for y, color in ((analysis.tip_y_mm, (255, 0, 255)), (analysis.base_y_mm, base_color)):
                a, b = sheet_to_image(H, [[x - 9, y], [x + 9, y]])
                cv2.line(out, _pt(a), _pt(b), color, 2, cv2.LINE_AA)
    d = analysis.decision
    if analysis.height is not None:
        text = f"H {analysis.height.height_mm:.1f} +/- {analysis.height.uncertainty_mm:.1f} mm"
    else:
        text = "H --"
    text += f" | {analysis.color.color} | {d.decision}"
    _banner(out, text, 34, _DECISION_COLORS[d.decision])
    _banner(out, (d.reasons[0] if d.reasons else "")[:95], 62, (230, 230, 230), 0.5)
    _banner(out, EXPERIMENTAL_NOTE, out.shape[0] - 12, (0, 170, 230), 0.5)
    return out


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _banner(img: np.ndarray, text: str, y: int, color, scale: float = 0.7) -> None:
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, 2 if scale >= 0.7 else 1
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    x = img.shape[1] - w - 16
    cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + base + 4), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)
