"""EXPERIMENTAL spear measurement against the calibration mat behind the spear.

NOT VALIDATED on real photos: thresholds were tuned on SIMULATED frames only.

The mat (mat.py) stays in the camera's view for the whole trial, so nothing is calibrated
beforehand: every burst finds the mat again from its six markers.

Method:
1. Fit a homography mat-mm -> image px from the markers. With a rectangle (ROI) given,
   only the picture inside it is looked at, so the background does not matter.
2. Rectify the mat's grey spear zone. Spear pixels = Lab distance from the zone's own
   grey. The spear is the spear-wide object rising from the zone's bottom edge, anywhere
   across the zone.
3. Tip = sub-pixel half-contrast edge at the very top of the (pointed) spear.
4. The mat is farther from the camera than the spear, so the spear hides k times its
   own size on the mat. k comes from the stem's apparent width (the spear is 9 mm
   wide), or from a fixed setting. Height = 80 + (line y - tip y) / k: the mat's line is
   where the tip of an 80 mm spear appears.
5. Colour: the spear's lightness is placed between the mat's black box and the grey
   zone, both read from the same frame, so exposure changes cancel.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from me320_sensing import mat
from me320_sensing.calibration import _detect_raw, local_px_per_mm, sheet_to_image
from me320_sensing.color import (
    PatchStats,
    classify_burst,
    lab_pixels,
    patch_stats,
    spear_color_stats,
)
from me320_sensing.config import (
    PASS_LINE_MM,
    AppSettings,
    CalibrationSettings,
    ColorSettings,
    DetectionSettings,
    MatSettings,
)
from me320_sensing.decision import decide_on_mat
from me320_sensing.detection import (
    FrameMeasurement,
    SpearAnalysis,
    ViewGeometry,
    _apex_row,
    _banner,
    _pt,
    _runs,
    rectify,
)
from me320_sensing.models import (
    ColorClass,
    ColorEstimate,
    Decision,
    DecisionResult,
    HeightEstimate,
)

Roi = tuple[int, int, int, int]  # x0, y0, x1, y1 in image px (x1, y1 exclusive)

LEFT_MARKER_IDS = frozenset(i for i, (x, _) in mat.MARKERS_MM.items() if x < 40)
RIGHT_MARKER_IDS = frozenset(mat.MARKERS_MM) - LEFT_MARKER_IDS
# Each column holds three markers, so four always include one from each side of the spear
# zone: the fit never rests on one column alone.
MIN_MARKERS = 4
BASE_SOURCE = "80 mm line on the mat"
# The printed 50 % grey reads about L* 54 when well exposed. Outside this range black or
# white spears no longer differ from it by the foreground threshold.
_GREY_TOO_DARK, _GREY_TOO_BRIGHT = 30.0, 78.0


# ------------------------------------------------------------ finding the mat


@dataclass(frozen=True)
class MatFit:
    """Where the mat is in one image. Always returned; check `valid` and `problems`."""

    valid: bool
    problems: tuple[str, ...]
    warnings: tuple[str, ...]
    image_width: int
    image_height: int
    homography: np.ndarray | None = None  # mat mm -> image px
    marker_corners_px: dict[int, np.ndarray] = field(default_factory=dict)
    reprojection_rms_px: float | None = None
    reprojection_max_px: float | None = None
    px_per_mat_mm: float | None = None  # at the 80 mm line, middle of the spear zone
    outline_px: np.ndarray | None = None  # cut outline TL, TR, BR, BL
    roi: Roi | None = None  # the rectangle that was searched (None = whole image)


def _clip_roi(roi: Roi | None, width: int, height: int) -> Roi | None:
    if roi is None:
        return None
    x0, y0, x1, y1 = (int(round(v)) for v in roi)
    x0, x1 = sorted((min(max(x0, 0), width), min(max(x1, 0), width)))
    y0, y1 = sorted((min(max(y0, 0), height), min(max(y1, 0), height)))
    return x0, y0, x1, y1


def _outline_mm(margin_mm: float = 0.0) -> np.ndarray:
    w, h = mat.OUTLINE_MM
    m = margin_mm
    return np.array([[-m, -m], [w + m, -m], [w + m, h + m], [-m, h + m]], np.float64)


def find_mat(
    image: np.ndarray, roi: Roi | None = None, settings: CalibrationSettings | None = None
) -> MatFit:
    """Find the mat from its markers. With `roi`, nothing outside it is looked at."""
    s = settings or CalibrationSettings()
    h_img, w_img = image.shape[:2]
    roi = _clip_roi(roi, w_img, h_img)

    def failed(*problems: str, warnings: tuple[str, ...] = ()) -> MatFit:
        return MatFit(False, problems, warnings, w_img, h_img, roi=roi)

    x_off = y_off = 0
    search = image
    if roi is not None:
        x_off, y_off, x1, y1 = roi
        if x1 - x_off < 8 or y1 - y_off < 8:
            return failed("the analysed rectangle is empty")
        search = np.ascontiguousarray(image[y_off:y1, x_off:x1])
    corners: dict[int, np.ndarray] = {}
    duplicates, others = set(), set()
    for marker_id, quad in _detect_raw(search):
        if marker_id not in mat.MARKERS_MM:
            others.add(marker_id)
        elif marker_id in corners:
            duplicates.add(marker_id)
        else:
            corners[marker_id] = quad + (x_off, y_off)

    problems: list[str] = []
    warnings: list[str] = []
    if others:
        warnings.append(f"ignored marker ID(s) {sorted(others)} that are not on the mat")
    if duplicates:
        problems.append(f"mat marker ID(s) {sorted(duplicates)} seen more than once")
    found = set(corners)
    if len(found) < MIN_MARKERS:
        problems.append(
            f"calibration mat not found: {len(found)} of its {len(mat.MARKERS_MM)} markers "
            f"visible (need {MIN_MARKERS})"
        )
    elif len(found) < len(mat.MARKERS_MM):
        missing = sorted(set(mat.MARKERS_MM) - found)
        warnings.append(f"mat marker ID(s) {missing} not visible")
    for marker_id, quad in corners.items():
        side = float(np.min(np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)))
        if side < s.min_marker_side_px:
            problems.append(
                f"mat marker {marker_id} too small ({side:.0f} px < {s.min_marker_side_px:.0f})"
            )
    if problems:
        return failed(*problems, warnings=tuple(warnings))

    ids = sorted(corners)
    src = np.vstack([mat.marker_corners_mm(i) for i in ids])
    dst = np.vstack([corners[i] for i in ids])
    homography, _ = cv2.findHomography(src, dst, 0)
    if homography is None or not np.all(np.isfinite(homography)):
        return failed("mat fit failed (degenerate marker geometry)", warnings=tuple(warnings))
    residuals = np.linalg.norm(sheet_to_image(homography, src) - dst, axis=1)
    rms, worst = float(np.sqrt(np.mean(residuals**2))), float(residuals.max())
    zone_x = (mat.SPEAR_ZONE_MM[0] + mat.SPEAR_ZONE_MM[2]) / 2
    scale = local_px_per_mm(homography, zone_x, mat.LINE_Y_MM)
    rms_limit = max(s.max_reprojection_rms_px, s.max_reprojection_rms_mm * scale)
    worst_limit = max(s.max_reprojection_max_px, s.max_reprojection_max_mm * scale)
    if rms > rms_limit:
        problems.append(
            f"mat fit RMS {rms:.2f} px > {rms_limit:.2f} px (mat bent, or badly blurred)"
        )
    if worst > worst_limit:
        problems.append(f"mat fit worst corner {worst:.2f} px > {worst_limit:.2f} px")
    return MatFit(
        valid=not problems,
        problems=tuple(problems),
        warnings=tuple(warnings),
        image_width=w_img,
        image_height=h_img,
        homography=homography,
        marker_corners_px=corners,
        reprojection_rms_px=rms,
        reprojection_max_px=worst,
        px_per_mat_mm=scale,
        outline_px=sheet_to_image(homography, _outline_mm()),
        roi=roi,
    )


def default_roi(fit: MatFit, image_shape, margin_mm: float = 4.0) -> Roi | None:
    """The image rectangle around the mat's outline plus a margin, inside the image.
    None if the mat was not found."""
    if fit.homography is None:
        return None
    h_img, w_img = image_shape[:2]
    quad = sheet_to_image(fit.homography, _outline_mm(margin_mm))
    x0, y0 = np.floor(quad.min(axis=0))
    x1, y1 = np.ceil(quad.max(axis=0)) + 1
    return _clip_roi((int(x0), int(y0), int(x1), int(y1)), w_img, h_img)


# ------------------------------------------------------------ one frame


@dataclass(frozen=True)
class _ZoneFrame:
    """One frame's measurement, plus what only the mat pipeline needs."""

    measurement: FrameMeasurement
    grey_lightness: float = math.nan  # L* of the zone's grey in this frame
    short_stem: bool = False  # too little stem in view for a width clear of the taper


def _patch_geometry(box: tuple[float, float, float, float], ppm: float) -> ViewGeometry:
    x0, y0, x1, y1 = box
    width = max(int(math.ceil((x1 - x0) * ppm)), 1)
    height = max(int(math.ceil((y1 - y0) * ppm)), 1)
    return ViewGeometry(x0, y0, ppm, width, height)


def _roi_mask(shape, roi: Roi | None) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    if roi is None:
        mask[:] = 255
    else:
        x0, y0, x1, y1 = roi
        mask[y0:y1, x0:x1] = 255
    return mask


def _zone_background(
    lab: np.ndarray, valid: np.ndarray, delta_e: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """(colour distance from the zone's grey, grey Lab) or None if nothing is visible.

    The grey is taken from the zone itself: its median first (a spear covers well under
    half the zone), then a plane fitted to the lightness of everything close to that, so
    a slow lighting gradient across the mat is not mistaken for an object.
    """
    if not valid.any():
        return None
    height, width = valid.shape
    grey = np.median(lab[valid], axis=0).astype(np.float64)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xx, yy = xx / max(width - 1, 1) - 0.5, yy / max(height - 1, 1) - 0.5
    lightness = np.full((height, width), grey[0], np.float32)
    dist = np.zeros((height, width), np.float32)
    for _ in range(3):
        d_l = lab[..., 0] - lightness
        dist = np.sqrt(d_l**2 + (lab[..., 1] - grey[1]) ** 2 + (lab[..., 2] - grey[2]) ** 2)
        backdrop = valid & (dist < 0.6 * delta_e)
        if backdrop.sum() < 200:
            break
        sample = (slice(None, None, 3), slice(None, None, 3))
        keep = backdrop[sample]
        a = np.c_[np.ones(int(keep.sum())), xx[sample][keep], yy[sample][keep]]
        coeff, *_ = np.linalg.lstsq(a, lab[..., 0][sample][keep].astype(np.float64), rcond=None)
        lightness = (coeff[0] + coeff[1] * xx + coeff[2] * yy).astype(np.float32)
        grey = np.array([coeff[0], *np.median(lab[backdrop][:, 1:], axis=0)])
    dist[~valid] = 0.0
    return dist, grey


def _edge_columns(profile: np.ndarray, level: float) -> tuple[float, float] | None:
    """Sub-pixel left and right half-contrast crossings of one row, found from the
    outside in (so a glare stripe inside the spear does not count as an edge)."""
    above = np.flatnonzero(profile >= level)
    if len(above) == 0 or above[0] == 0 or above[-1] == len(profile) - 1:
        return None
    i, j = int(above[0]), int(above[-1])
    left = i - 1 + (level - profile[i - 1]) / (profile[i] - profile[i - 1])
    right = j + (profile[j] - level) / (profile[j] - profile[j + 1])
    return float(left), float(right)


def _measure_zone(
    view: np.ndarray,
    valid: np.ndarray,
    geo: ViewGeometry,
    ms: MatSettings,
    ds: DetectionSettings,
    cs: ColorSettings,
) -> tuple[_ZoneFrame, np.ndarray | None]:
    """Measure the spear in one rectified view of the spear zone.
    Returns the measurement and the raw spear mask (for the debug view)."""

    def missing(reason: str, mask=None, **kw) -> tuple[_ZoneFrame, np.ndarray | None]:
        return _ZoneFrame(FrameMeasurement(False, reason, **kw)), mask

    ppm = geo.px_per_mm
    lab = lab_pixels(view.reshape(-1, 3)).reshape(view.shape)
    seg = _zone_background(lab, valid, ds.foreground_delta_e)
    if seg is None:
        return missing("the mat's spear zone is outside the picture or the rectangle")
    dist, grey = seg
    raw = (dist > ds.foreground_delta_e).astype(np.uint8)
    # Nothing is printed in the zone, so only specks of noise need removing: the opening
    # is kept small, and the tip is found on the raw distance anyway.
    k_open = max(int(round(0.7 * ppm)), 1) | 1
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    kx = max(int(round(ds.glare_close_mm * ppm)), 1) | 1
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((k_open, kx), np.uint8))

    # A spear is a spear-wide run of columns that is solid in the band just above the
    # bottom of the zone, which is where it comes in.
    rows_idx = np.arange(geo.height)[:, None]
    col_bottom = np.where(valid.any(axis=0), geo.height - 1 - np.argmax(valid[::-1], axis=0), -1)
    band = max(int(round(ms.bottom_band_mm * ppm)), 2)
    edge = max(int(round(ms.bottom_margin_mm * ppm)), 1)
    in_band = (rows_idx <= col_bottom - edge) & (rows_idx > col_bottom - edge - band)
    filled = (closed.astype(bool) & in_band).sum(axis=0) >= 0.8 * band
    filled &= col_bottom >= edge + band
    candidates = [
        (lo, hi)
        for lo, hi in _runs(filled)
        if ms.min_spear_width_mm * ppm <= hi - lo + 1 <= ms.max_spear_width_mm * ppm
    ]
    if not candidates:
        reason = "no spear rising from the bottom of the mat"
        # A spear and the grey come too close together to tell apart when the picture is
        # badly exposed, so say so: "no spear" alone would send the operator looking.
        if grey[0] < _GREY_TOO_DARK:
            reason += f" (the picture is very dark: the mat's grey reads L* {grey[0]:.0f})"
        elif grey[0] > _GREY_TOO_BRIGHT:
            reason += f" (the picture is very bright: the mat's grey reads L* {grey[0]:.0f})"
        return missing(reason, raw)
    run_lo, run_hi = max(candidates, key=lambda r: r[1] - r[0])
    n_candidates = len(candidates)
    # Tight, so a shadow or anything else beside the spear is not taken as part of it.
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
        return missing("no spear rising from the bottom of the mat", raw)
    comp = np.zeros(closed.shape, bool)
    comp[:, strip_lo : strip_hi + 1] = strip_labels == np.bincount(seed_ids).argmax()
    top_row = int(np.flatnonzero(comp.any(axis=1))[0])
    band_rows = slice(bottom - edge - band + 1, bottom - edge + 1)

    q = max((run_hi - run_lo + 1) // 4, 1)
    mid = (run_lo + run_hi) // 2
    contrast = float(np.median(dist[band_rows, mid - q : mid + q + 1]))
    level = 0.5 * contrast
    tip_row = _apex_row(dist, run_lo, run_hi, top_row, level, ppm)
    if tip_row is None:
        return missing("tip edge not found", raw, candidates=n_candidates)

    # Width of the cylindrical stem, clear of the tapered tip. The taper's length on the
    # mat depends on the magnification, estimated here from the band's run width.
    k_rough = (run_hi - run_lo + 1) / ppm / ms.spear_diameter_mm
    stem_top = int(math.ceil(tip_row + ms.taper_mm * k_rough * ppm))
    stem_rows = range(stem_top, bottom - edge + 1)
    short_stem = len(stem_rows) < 3.0 * ppm
    if short_stem:
        stem_rows = range(band_rows.start, band_rows.stop)
    pad = max(int(round(1.5 * ppm)), 2)
    c0, c1 = max(strip_lo - pad, 0), min(strip_hi + pad, geo.width - 1)
    edges = [_edge_columns(dist[r, c0 : c1 + 1], level) for r in stem_rows]
    edges = np.array([e for e in edges if e is not None], np.float64)
    if len(edges) < 0.5 * len(stem_rows) or len(edges) < 3:
        return missing("stem edges not found", raw, candidates=n_candidates)
    width_px = float(np.median(edges[:, 1] - edges[:, 0]))
    center_col = c0 + float(np.median(edges.mean(axis=1)))

    half = max(int(0.25 * width_px), 1)
    centre = int(round(center_col))
    stem_mask = np.zeros_like(comp)
    cols = slice(max(centre - half, 0), min(centre + half + 1, geo.width))
    stem_mask[stem_rows.start : stem_rows.stop, cols] = comp[stem_rows.start : stem_rows.stop, cols]
    contours, _ = cv2.findContours(
        comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    stem_pixels = view[stem_mask]
    color_stats = spear_color_stats(stem_pixels, cs)
    if color_stats is None and len(stem_pixels) >= cs.min_sample_pixels:
        # Nothing is left once clipped pixels are dropped: a light spear, overexposed.
        # That is still a colour reading (it is certainly not black), so keep all of it.
        color_stats = patch_stats(stem_pixels)
    measurement = FrameMeasurement(
        found=True,
        x_mm=geo.x_mm(center_col),
        tip_y_mm=geo.y_mm(tip_row),
        junction_y_mm=None,
        junction_cue="base below the mat",
        width_mm=width_px / ppm,
        color_stats=color_stats,
        candidates=n_candidates,
        contour=max(contours, key=cv2.contourArea) if contours else None,
    )
    return _ZoneFrame(measurement, float(grey[0]), short_stem), raw


# ------------------------------------------------------------ colour


def _sample_box(
    image: np.ndarray, fit: MatFit, box, inset_mm: float, roi_mask: np.ndarray
) -> PatchStats | None:
    """Colour of the inside of one of the mat's boxes, or None if it is not in view."""
    x0, y0, x1, y1 = box
    inner = (x0 + inset_mm, y0 + inset_mm, x1 - inset_mm, y1 - inset_mm)
    geo = _patch_geometry(inner, max(fit.px_per_mat_mm or 3.0, 3.0))
    seen = rectify(roi_mask, geo, fit.homography) > 0
    if seen.mean() < 0.9:
        return None
    return patch_stats(rectify(image, geo, fit.homography)[seen])


def classify_on_mat(
    spear: PatchStats | None,
    black: PatchStats | None,
    grey_lightness: float,
    settings: ColorSettings,
) -> tuple[ColorClass, float, str]:
    """Classify one frame's stem sample against the mat's black box and grey zone.
    Returns (class, confidence 0..1, reason).

    f places the spear's lightness between the black box (0) and the grey zone (1).
    Between the BLACK and NON_BLACK limits there is a deliberate gap -> UNKNOWN.
    """
    s = settings
    if black is None:
        return ColorClass.UNKNOWN, 0.0, "the mat's black box is not in view"
    if spear is None:
        return ColorClass.UNKNOWN, 0.0, "too few clean stem pixels"
    contrast = grey_lightness - black.lab_median[0]
    if not math.isfinite(contrast) or contrast < s.mat_min_reference_contrast:
        return (
            ColorClass.UNKNOWN,
            0.0,
            "the mat's black box is not clearly darker than its grey zone "
            "(box covered, glare or bad exposure)",
        )
    f = (spear.lab_median[0] - black.lab_median[0]) / contrast
    chroma = spear.chroma_median
    detail = f"lightness {f:+.2f} of black-to-grey, C* {chroma:.1f}"
    if f <= s.mat_black_max_fraction and chroma <= s.mat_black_max_chroma:
        margin = min(
            (s.mat_black_max_fraction - f) / s.mat_black_max_fraction,
            (s.mat_black_max_chroma - chroma) / s.mat_black_max_chroma,
        )
        return ColorClass.BLACK, 0.6 + 0.4 * min(margin, 1.0), detail
    if f >= s.mat_nonblack_min_fraction or chroma >= s.nonblack_min_chroma:
        margin = max(
            (f - s.mat_nonblack_min_fraction) / s.mat_nonblack_min_fraction,
            (chroma - s.nonblack_min_chroma) / s.nonblack_min_chroma,
        )
        return ColorClass.NON_BLACK, 0.6 + 0.4 * min(margin, 1.0), detail
    return ColorClass.UNKNOWN, 0.0, f"between limits ({detail})"


def nearest_reference(spear: PatchStats | None, references: dict[str, PatchStats]) -> str | None:
    """Name of the mat box whose colour is closest to the spear's. For display only."""
    if spear is None or not references:
        return None
    lab = np.asarray(spear.lab_median)
    return min(references, key=lambda n: np.linalg.norm(lab - references[n].lab_median))


# ------------------------------------------------------------ burst analysis


@dataclass(frozen=True)
class MatAnalysis:
    """A burst measured against the mat: the usual result plus the mat-specific parts."""

    analysis: SpearAnalysis
    fit: MatFit
    roi: Roi | None = None
    magnification: float | None = None  # k used for the height
    stem_width_mat_mm: float | None = None  # apparent stem width on the mat
    references: dict[str, PatchStats] = field(default_factory=dict)  # box name -> colour


def _unknown(
    reasons: tuple[str, ...], frames=(), timings=None, warnings=(), **debug
) -> SpearAnalysis:
    color = ColorEstimate(ColorClass.UNKNOWN, 0.0)
    decision = DecisionResult(Decision.UNKNOWN, reasons, warnings=tuple(warnings))
    return SpearAnalysis(decision, None, color, tuple(frames), timings_ms=timings or {}, **debug)


def analyze_mat(
    frames: list[np.ndarray],
    settings: AppSettings | None = None,
    roi: Roi | None = None,
    camera_index: int | None = None,
) -> MatAnalysis:
    """Find the mat, measure the burst and run the shared decision function.

    `camera_index` is accepted for symmetry with `detection.analyze_burst`; nothing is
    remembered between bursts, so there is no stored camera to compare it with.
    """
    settings = settings or AppSettings()
    ms, ds, cs = settings.mat, settings.detection, settings.color
    t_start = time.perf_counter()
    if not frames:
        return MatAnalysis(_unknown(("no frames captured",)), MatFit(False, (), (), 0, 0))
    # Noise moves marker corners a little; the per-pixel median of the burst is steadier.
    still = np.median(np.stack(frames), axis=0).astype(np.uint8) if len(frames) >= 3 else frames[0]
    fit = find_mat(still, roi, settings.calibration)
    timings = {"find mat": (time.perf_counter() - t_start) * 1000}
    if not fit.valid:
        return MatAnalysis(_unknown(fit.problems, timings=timings, warnings=fit.warnings), fit, roi)

    ppm = float(np.clip(2 * fit.px_per_mat_mm, 3.0, 8.0))
    zone = _patch_geometry(mat.SPEAR_ZONE_MM, ppm)
    roi_mask = _roi_mask(still.shape, fit.roi)
    valid = rectify(roi_mask, zone, fit.homography) > 0
    t_measure = time.perf_counter()
    zone_frames, view, mask = [], None, None
    for frame in frames:
        view = rectify(frame, zone, fit.homography)
        measured, mask = _measure_zone(view, valid, zone, ms, ds, cs)
        zone_frames.append(measured)
    measurements = [z.measurement for z in zone_frames]
    timings["measure_total"] = (time.perf_counter() - t_measure) * 1000
    timings["per_frame"] = timings["measure_total"] / len(frames)
    debug = {"geometry": zone, "debug_view": view, "debug_mask": mask}
    references = {}
    for label, box in zip(mat.CHIP_LABELS, mat.CHIP_BOXES_MM, strict=True):
        stats = _sample_box(still, fit, box, ms.chip_inset_mm, roi_mask)
        if stats is not None:
            references[label.lower()] = stats

    def unknown(reason: str) -> MatAnalysis:
        analysis = _unknown((reason,), measurements, timings, fit.warnings, **debug)
        return MatAnalysis(analysis, fit, fit.roi, references=references)

    good = [z for z in zone_frames if z.measurement.found]
    warnings = list(fit.warnings)
    if len(good) < min(ds.min_valid_frames, len(frames)):
        reasons = sorted({m.reason for m in measurements if not m.found})
        return unknown(
            f"spear found in only {len(good)}/{len(frames)} frames: {'; '.join(reasons)}"
        )
    if len(good) < len(frames):
        warnings.append(f"spear missed in {len(frames) - len(good)}/{len(frames)} frames")
    if max(z.measurement.candidates for z in good) > 1:
        warnings.append("several spear-like objects on the mat: measured the widest one")

    widths = np.array([z.measurement.width_mm for z in good])
    width = float(np.median(widths))
    if ms.mat_magnification > 0:
        k, k_relative = float(ms.mat_magnification), 0.0
    else:
        k = width / ms.spear_diameter_mm
        k_relative = max(ms.min_magnification_uncertainty, float(np.ptp(widths)) / 2 / width)
        if not ms.min_magnification <= k <= ms.max_magnification:
            return unknown(
                f"the spear looks {width:.1f} mm wide on the mat, which is not a "
                f"{ms.spear_diameter_mm:.0f} mm spear in front of it (magnification {k:.2f})"
            )
        if sum(z.short_stem for z in good) * 2 > len(good):
            warnings.append(
                "little of the stem is in view below the tip: the mat's magnification "
                "was measured on the lowest part only"
            )
    xs = np.array([z.measurement.x_mm for z in good])
    if float(np.ptp(xs)) / k > ds.max_x_spread_mm:
        return unknown("spear moved during the burst (wait until stationary)")

    line_y = mat.LINE_Y_MM + ms.line_offset_mm
    tips = np.array([z.measurement.tip_y_mm for z in good])
    heights = mat.REFERENCE_HEIGHT_MM + (line_y - tips) / k
    height = float(np.median(heights))
    native_px_per_spear_mm = fit.px_per_mat_mm * k
    terms = {
        "tip edge": ds.edge_uncertainty_px / native_px_per_spear_mm,
        "frame spread": float(np.ptp(heights)) / 2,
        "magnification": k_relative * abs(height - mat.REFERENCE_HEIGHT_MM),
        "mat fit": (fit.reprojection_rms_px or 0.0) / native_px_per_spear_mm,
    }
    height_est = HeightEstimate(
        height, float(sum(terms.values())), len(good) / len(frames), tuple(warnings)
    )

    black = references.get(mat.CHIP_LABELS[0].lower())
    votes = [classify_on_mat(z.measurement.color_stats, black, z.grey_lightness, cs) for z in good]
    voted = classify_burst(votes)
    samples = [z.measurement.color_stats for z in good if z.measurement.color_stats is not None]
    name = nearest_reference(samples[len(samples) // 2] if samples else None, references)
    color = ColorEstimate(voted.color, voted.confidence, voted.warnings, name)

    decision = decide_on_mat(height_est, color, settings.decision)
    timings["total"] = (time.perf_counter() - t_start) * 1000
    analysis = SpearAnalysis(
        decision=decision,
        height=height_est,
        color=color,
        frames=tuple(measurements),
        base_y_mm=line_y,
        base_source=BASE_SOURCE,
        tip_y_mm=float(np.median(tips)),
        x_mm=float(np.median(xs)),
        uncertainty_terms=terms,
        timings_ms=timings,
        **debug,
    )
    return MatAnalysis(analysis, fit, fit.roi, k, width, references)


def analyze_burst_on_mat(
    frames: list[np.ndarray],
    settings: AppSettings | None = None,
    roi: Roi | None = None,
    camera_index: int | None = None,
) -> SpearAnalysis:
    """`analyze_mat`, returning only what `detection.analyze_burst` returns."""
    return analyze_mat(frames, settings, roi, camera_index).analysis


# ------------------------------------------------------------ overlay


def draw_mat_overlay(
    image: np.ndarray,
    fit: MatFit,
    analysis: MatAnalysis | None = None,
    roi: Roi | None = None,
    pass_line_mm: float = PASS_LINE_MM,
    line_offset_mm: float = 0.0,
) -> np.ndarray:
    """Copy of `image` with the analysed rectangle, the mat's outline, the 80 mm line and
    the pass line across the spear zone and, with an analysis, the tip and the result.
    Without an analysis the 80 mm line is drawn `line_offset_mm` (the operator's nudge)
    from the printed one."""
    out = image.copy()
    roi = roi if roi is not None else fit.roi
    if roi is not None:
        cv2.rectangle(out, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), (0, 220, 255), 2)
    if fit.homography is None:
        _banner(out, (fit.problems[0] if fit.problems else "mat not found")[:95], 34, (40, 40, 220))
        return out
    H = fit.homography
    outline = np.round(fit.outline_px).astype(np.int32)
    cv2.polylines(out, [outline], True, (60, 170, 60) if fit.valid else (40, 40, 220), 2)

    def across(y_mm: float, colour, thickness: int, x0=None, x1=None) -> None:
        x0 = mat.SPEAR_ZONE_MM[0] if x0 is None else x0
        x1 = mat.SPEAR_ZONE_MM[2] if x1 is None else x1
        a, b = sheet_to_image(H, [[x0, y_mm], [x1, y_mm]])
        cv2.line(out, _pt(a), _pt(b), colour, thickness, cv2.LINE_AA)

    result = analysis.analysis if analysis is not None else None
    line_y = mat.LINE_Y_MM + line_offset_mm
    if result is not None and result.base_y_mm is not None:
        line_y = result.base_y_mm
    k = analysis.magnification if analysis and analysis.magnification else 1.0
    across(line_y, (255, 120, 0), 1)  # where an 80 mm tip appears
    across(line_y - k * (pass_line_mm - mat.REFERENCE_HEIGHT_MM), (60, 170, 60), 2)
    if result is None:
        return out
    geo = result.geometry
    last = next((m for m in reversed(result.frames) if m.found), None)
    if geo is not None and last is not None and last.contour is not None:
        c = last.contour.reshape(-1, 2).astype(np.float64)
        pts_mm = np.c_[geo.x_mm(c[:, 0]), geo.y_mm(c[:, 1])]
        cv2.polylines(
            out, [np.round(sheet_to_image(H, pts_mm)).astype(np.int32)], True, (255, 200, 0), 1
        )
    if result.x_mm is not None and result.tip_y_mm is not None:
        half = 0.9 * (analysis.stem_width_mat_mm or 12.0)
        across(result.tip_y_mm, (255, 0, 255), 2, result.x_mm - half, result.x_mm + half)
    d = result.decision
    if result.height is not None:
        text = f"H {result.height.height_mm:.1f} +/- {result.height.uncertainty_mm:.1f} mm"
    else:
        text = "H --"
    text += f" | {result.color.name or result.color.color} | {d.decision}"
    _banner(out, text, 34, (230, 230, 230))
    _banner(out, (d.reasons[0] if d.reasons else "")[:95], 62, (230, 230, 230), 0.5)
    return out
