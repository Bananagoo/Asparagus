"""EXPERIMENTAL spear measurement against the calibration mat behind the spear.

NOT VALIDATED on real photos: thresholds were tuned on SIMULATED frames only.

The mat (mat.py) stays in the camera's view for the whole trial, so nothing is calibrated
beforehand: every burst finds the mat again from its six markers (or, given the fit from
"Find mat", checks that the mat has not moved and falls back to it when the markers are
hard to read).

Method:
1. Fit a homography mat-mm -> image px from the markers. With a rectangle (ROI) given,
   only the picture inside it is looked at, so the background does not matter.
2. Rectify the mat's grey spear zone and model its lit grey (a plane, so a lighting
   gradient is not an object). The spear is the spear-wide object rising from the zone's
   bottom edge, anywhere across the zone; a glare stripe that splits it is bridged.
3. Every pixel is placed between the local grey (0) and the stem's own colour (1). Only
   pixels clearly on the stem's side are spear; a shadow on the mat is a darker grey,
   not the stem's colour, so it does not count, and one that cannot be told from the
   spear makes the result UNKNOWN. The stem is followed up to its tip, whose shape must
   be a spear's (a narrow nub widening to the stem).
4. Tip and stem edges are the half-way crossings between the spear and what is just
   outside it, in LINEAR light (where lens blur is symmetric), so blur does not bias
   them. k = stem width / 9 mm (or a fixed setting) and height = 80 + (line - tip) / k:
   the mat's line is where the tip of an 80 mm spear appears.
5. Colour: the stem's diffuse lightness (glare left out, the camera's cast removed using
   the grey zone) against the mat's black box, both read from the same frame.

Placement (measured on SIMULATED frames, mat_sim, k 1.3, 5.6 px per mat mm, 3 frames):
- The spear must stand wholly inside the grey zone (x 18-62 mm): measured normally with
  its centre at x 26-54 mm, refused at 25 and 55 mm, i.e. its sides at least about 2 mm
  from the zone's sides. Otherwise: "spear partly outside the grey zone".
- Its base must come within 2 mm of the zone's bottom edge (3 mm and more is refused):
  "spear does not reach the bottom of the grey zone".
- The tip needs about 2 mm of grey above it inside the zone and the analysed rectangle
  (tip at mat y 20.1 measured, 18.8 refused): "tip at the top edge of the analysed area".
- A mat turned against the vertical by up to 10 degrees, or a spear leaning by up to
  8 degrees, is measured, with the uncertainty growing to cover the error ("mat level"
  term: how far from the line's middle the spear crosses it, times the measured tilt;
  more than 2 degrees also warns). At 5 degrees and 10 mm from the middle the error is
  0.7 mm (uncertainty 1.2 mm); at 8 degrees 1.2 mm (1.6 mm), which stops a pick.
  A turned mat also moves the zone's sides, so the usable x range shrinks.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from me320_sensing import mat
from me320_sensing.calibration import local_px_per_mm, sheet_to_image
from me320_sensing.color import (
    PatchStats,
    classify_burst,
    diffuse_patch_stats,
    diffuse_selection,
    lab_pixels,
    linear_to_srgb8,
    patch_stats,
    srgb_to_linear,
    white_balanced_lab,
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
# With a reference fit, this many markers that agree with it confirm the mat is still put.
MIN_REFERENCE_MARKERS = 2
BASE_SOURCE = "80 mm line on the mat"
# The printed 50 % grey reads about L* 54 when well exposed. Outside this range black or
# white spears no longer differ from it by the foreground threshold.
_GREY_TOO_DARK, _GREY_TOO_BRIGHT = 30.0, 78.0
# A local background more than this far (0..1) from the grey towards the spear is
# something dark next to the spear (a shadow), not the lit grey.
_SHADOW_PRESENT = 0.2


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
    marker_corners_px: dict[int, np.ndarray] = field(default_factory=dict)  # also if failed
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


def _aruco_detector(tolerant: bool) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if tolerant:
        # A soft (out of focus) or overexposed print: thresholds over a wider range of
        # window sizes and a looser outline fit. Decoding (bits, error correction) is
        # unchanged, so this finds no other IDs than the default detector would.
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 6
        params.polygonalApproxAccuracyRate = 0.06
        params.minMarkerPerimeterRate = 0.01
        params.perspectiveRemoveIgnoredMarginPerCell = 0.25
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mat.ARUCO_DICTIONARY_NAME))
    return cv2.aruco.ArucoDetector(dictionary, params)


def _detect_markers(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Every marker found, as (id, corners). The default detector first; mat markers it
    misses are looked for again with tolerant settings, then on a darkened copy (which
    brings back markers on clipped white paper). Only IDs not already found are added,
    and only if the extra pass sees them once."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    def run(detector, img) -> list[tuple[int, np.ndarray]]:
        corners, ids, _ = detector.detectMarkers(img)
        ids = [] if ids is None else ids.ravel()
        return [
            (int(i), c.reshape(4, 2).astype(np.float64)) for c, i in zip(corners, ids, strict=True)
        ]

    found = run(_aruco_detector(False), gray)
    darkened = (255.0 * (gray.astype(np.float32) / 255.0) ** 2.2).astype(np.uint8)
    for img in (gray, darkened):
        have = {i for i, _ in found}
        if set(mat.MARKERS_MM) <= have:
            break
        extra = run(_aruco_detector(True), img)
        counts: dict[int, int] = {}
        for i, _ in extra:
            counts[i] = counts.get(i, 0) + 1
        found += [
            (i, q) for i, q in extra if i in mat.MARKERS_MM and i not in have and counts[i] == 1
        ]
    return [(i, _refine_corners(gray, q)) for i, q in found]


def _refine_corners(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Corners refined on the LINEAR-light image. Lens blur is symmetric in linear light;
    on the gamma-encoded image white paper bleeds into the black square, so its corners
    come out about a third of a pixel inside it, and a fit to four markers extrapolates
    that to over a pixel at the mat's far corners."""
    lin = srgb_to_linear(gray) * np.float32(255.0)
    pts = quad.astype(np.float32).reshape(-1, 1, 2).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(lin, pts, (5, 5), (-1, -1), criteria)
    refined = pts.reshape(4, 2).astype(np.float64)
    # A corner the refinement dragged far (onto something else) keeps ArUco's value.
    far = np.linalg.norm(refined - quad, axis=1) > 2.0
    refined[far] = quad[far]
    return refined


def find_mat(
    image: np.ndarray, roi: Roi | None = None, settings: CalibrationSettings | None = None
) -> MatFit:
    """Find the mat from its markers. With `roi`, nothing outside it is looked at."""
    s = settings or CalibrationSettings()
    h_img, w_img = image.shape[:2]
    roi = _clip_roi(roi, w_img, h_img)
    corners: dict[int, np.ndarray] = {}

    def failed(*problems: str, warnings: tuple[str, ...] = ()) -> MatFit:
        return MatFit(False, problems, warnings, w_img, h_img, marker_corners_px=corners, roi=roi)

    x_off = y_off = 0
    search = image
    if roi is not None:
        x_off, y_off, x1, y1 = roi
        if x1 - x_off < 8 or y1 - y_off < 8:
            return failed("the analysed rectangle is empty")
        search = np.ascontiguousarray(image[y_off:y1, x_off:x1])
    duplicates, others = set(), set()
    for marker_id, quad in _detect_markers(search):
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


def check_against_reference(
    fresh: MatFit, reference: MatFit, tolerance_px: float
) -> tuple[MatFit | None, str]:
    """Decide which fit to use when a reference fit (from "Find mat") is available.

    Returns (fit, note). fit is None when the mat cannot be confirmed; note is then the
    reason, otherwise a warning ("" if none). The reference is never used blindly: it
    needs MIN_REFERENCE_MARKERS markers of this image that agree with it.
    """
    again = "press Find mat again"
    if reference.homography is None or not reference.valid:
        return None, f"the reference mat fit is not valid: {again}"
    if fresh.valid and fresh.outline_px is not None:
        shift = float(np.abs(fresh.outline_px - reference.outline_px).max())
        if shift > tolerance_px:
            return None, (
                f"the mat or the camera moved since Find mat (outline moved {shift:.1f} px "
                f"> {tolerance_px:.1f} px): {again}"
            )
        return fresh, ""
    seen = fresh.marker_corners_px
    if len(seen) < MIN_REFERENCE_MARKERS:
        return None, (
            f"only {len(seen)} mat marker(s) readable, so the mat's position cannot be "
            f"checked (soft focus, glare or overexposure?): {again}"
        )
    worst = max(
        float(np.abs(sheet_to_image(reference.homography, mat.marker_corners_mm(i)) - q).max())
        for i, q in seen.items()
    )
    if worst > tolerance_px:
        return None, (
            f"the mat or the camera moved since Find mat (marker moved {worst:.1f} px "
            f"> {tolerance_px:.1f} px): {again}"
        )
    note = (
        f"markers hard to read; used the Find mat fit, confirmed by {len(seen)} marker(s) "
        f"({worst:.1f} px)"
    )
    return dataclasses.replace(reference, roi=fresh.roi, problems=(), warnings=(note,)), note


# ------------------------------------------------------------ one frame


@dataclass(frozen=True)
class _ZoneFrame:
    """One frame's measurement, plus what only the mat pipeline needs."""

    measurement: FrameMeasurement
    grey_lightness: float = math.nan  # L* of the zone's grey in this frame (cast removed)
    short_stem: bool = False  # too little stem in view for a width clear of the taper
    tilt_deg: float = 0.0  # the stem's axis against the mat's vertical
    soft_edges: bool = False  # the stem's sides were blurred by its own glare or lit rim
    line_x_mm: float = math.nan  # where the stem's axis crosses the mat's line
    grey_linear: tuple[float, float, float] | None = None  # the zone's grey, linear BGR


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


@dataclass
class _Zone:
    """The rectified zone in the forms the measurement needs."""

    lab: np.ndarray  # (H, W, 3) Lab
    lin: np.ndarray  # (H, W, 3) linear BGR
    dist: np.ndarray  # Lab distance from the local grey
    grey: np.ndarray  # grey Lab (L* at the zone's centre)
    grey_l: np.ndarray  # (H, W) local grey L*
    grey_lin: np.ndarray  # (H, W, 3) local grey, linear BGR


def _plane(values: np.ndarray, keep: np.ndarray, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    sample = (slice(None, None, 3), slice(None, None, 3))
    k = keep[sample]
    a = np.c_[np.ones(int(k.sum())), xx[sample][k], yy[sample][k]]
    coeff, *_ = np.linalg.lstsq(a, values[sample][k].astype(np.float64), rcond=None)
    return (coeff[0] + coeff[1] * xx + coeff[2] * yy).astype(np.float32)


def _zone_model(view: np.ndarray, valid: np.ndarray, delta_e: float) -> _Zone | None:
    """Lab, linear light and the lit grey of the zone; None if nothing is visible.

    The grey is taken from the zone itself: its median first (a spear covers well under
    half the zone), then planes fitted to everything close to that, so a slow lighting
    gradient across the mat is not mistaken for an object.
    """
    if not valid.any():
        return None
    lab = lab_pixels(view.reshape(-1, 3)).reshape(view.shape)
    lin = srgb_to_linear(view)
    height, width = valid.shape
    grey = np.median(lab[valid], axis=0).astype(np.float64)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xx, yy = xx / max(width - 1, 1) - 0.5, yy / max(height - 1, 1) - 0.5
    lightness = np.full((height, width), grey[0], np.float32)
    backdrop = valid
    dist = np.zeros((height, width), np.float32)
    for _ in range(3):
        d_l = lab[..., 0] - lightness
        dist = np.sqrt(d_l**2 + (lab[..., 1] - grey[1]) ** 2 + (lab[..., 2] - grey[2]) ** 2)
        candidate = valid & (dist < 0.6 * delta_e)
        if candidate.sum() < 200:
            break
        backdrop = candidate
        lightness = _plane(lab[..., 0], backdrop, xx, yy)
        grey = np.array(
            [float(lightness[height // 2, width // 2]), *np.median(lab[backdrop][:, 1:], axis=0)]
        )
    dist[~valid] = 0.0
    if backdrop.sum() >= 200:
        grey_lin = np.stack([_plane(lin[..., c], backdrop, xx, yy) for c in range(3)], axis=-1)
    else:
        grey_lin = np.broadcast_to(np.median(lin[valid], axis=0), lin.shape).astype(np.float32)
    return _Zone(lab, lin, dist, grey, lightness, np.maximum(grey_lin, 1e-4))


def _bridge(runs: list[tuple[int, int]], max_width: float) -> list[tuple[int, int]]:
    """Join runs split by a gap (a glare stripe inside a spear) when the joined run is
    still no wider than a spear and the gap is under 60 % of it."""
    out: list[tuple[int, int]] = []
    for lo, hi in runs:
        if out:
            plo, phi = out[-1]
            span = hi - plo + 1
            if span <= max_width and lo - phi - 1 <= 0.6 * span:
                out[-1] = (plo, hi)
                continue
        out.append((lo, hi))
    return out


def _crossing(profile: np.ndarray, start: int, step: int, level: float) -> float | None:
    """Sub-pixel index where `profile`, walked from `start` in direction `step` (+1/-1),
    first drops below `level`. None if it never does inside the profile."""
    i = start
    n = len(profile)
    if not 0 <= i < n or profile[i] < level:
        return None
    while 0 <= i + step < n:
        nxt = i + step
        if profile[nxt] < level:
            a, b = float(profile[i]), float(profile[nxt])
            return i + step * (a - level) / (a - b)
        i = nxt
    return None


def _edge(
    t_row: np.ndarray,
    inside: int,
    step: int,
    plateau: float,
    outside: float,
) -> tuple[float, float] | None:
    """(half-way crossing, 25-75 % width) of one edge, walking outwards from `inside`."""
    span = plateau - outside
    if span <= 0:
        return None
    half = _crossing(t_row, inside, step, outside + 0.5 * span)
    hi = _crossing(t_row, inside, step, outside + 0.75 * span)
    lo = _crossing(t_row, inside, step, outside + 0.25 * span)
    if half is None or hi is None or lo is None:
        return None
    return half, abs(lo - hi)


@dataclass(frozen=True)
class _Edge:
    """One edge of the spear along a 1-D profile."""

    pos: float  # sub-pixel half-way crossing
    spread: float  # 25-75 % width of the transition, px
    outside: float  # level taken as "outside" (0 = lit grey; more = a shadow there)
    outside_u: float  # how spear-like (Lab, 0 grey .. 1 stem) what lies outside is
    beyond: bool  # the crossing lies further out than blur explains: something dark adjoins
    cut: bool  # outside the analysed area


def _profile_edge(
    t1: np.ndarray,
    u1: np.ndarray,
    ok1: np.ndarray,
    peak: int,
    boundary: int,
    step: int,
    plateau: float,
    sigma: float,
    win: int,
) -> _Edge | None:
    """Locate one edge walking from `peak` (inside the spear) in direction `step`.

    What lies outside is read beyond the blur of the spear's own edge (from `boundary`,
    the last spear pixel). The grey is level 0; a shadow there is its own level, and the
    edge is half-way between the spear and it. None if no crossing is found.
    """
    n = len(t1)
    far = boundary + step * int(math.ceil(4.0 * sigma + 2))
    a, b = sorted((far, far + step * win))
    if a < 0 or b >= n or not ok1[a : b + 1].all():
        return _Edge(math.nan, math.nan, 0.0, 0.0, False, True)
    o_t, o_u = float(np.median(t1[a : b + 1])), float(np.median(u1[a : b + 1]))
    outside = o_t if o_t > _SHADOW_PRESENT else 0.0
    e = _edge(t1, peak, step, plateau, outside)
    if e is None:
        return None
    limit = boundary + step * (2.5 * sigma + 2.0)
    return _Edge(e[0], e[1], outside, o_u, (e[0] - limit) * step > 0, False)


def _measure_zone(
    view: np.ndarray,
    valid: np.ndarray,
    geo: ViewGeometry,
    ms: MatSettings,
    ds: DetectionSettings,
    cs: ColorSettings,
) -> tuple[_ZoneFrame, np.ndarray | None]:
    """Measure the spear in one rectified view of the spear zone.
    Returns the measurement and the spear mask (for the debug view)."""

    def missing(reason: str, mask=None, **kw) -> tuple[_ZoneFrame, np.ndarray | None]:
        return _ZoneFrame(FrameMeasurement(False, reason, **kw)), mask

    ppm = geo.px_per_mm
    zone = _zone_model(view, valid, ds.foreground_delta_e)
    if zone is None:
        return missing("the mat's spear zone is outside the picture or the rectangle")
    dist, grey = zone.dist, zone.grey
    height, width = valid.shape
    raw = ((dist > ds.foreground_delta_e) & valid).astype(np.uint8)
    # Nothing is printed in the zone, so only specks of noise need removing.
    k_open = max(int(round(0.7 * ppm)), 1) | 1
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    kx = max(int(round(ds.glare_close_mm * ppm)), 1) | 1
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((k_open, kx), np.uint8))

    # A spear is a spear-wide run of columns that is solid in the band just above the
    # bottom of the zone, which is where it comes in.
    rows_idx = np.arange(height)[:, None]
    col_bottom = np.where(valid.any(axis=0), height - 1 - np.argmax(valid[::-1], axis=0), -1)
    band = max(int(round(ms.bottom_band_mm * ppm)), 2)
    edge = max(int(round(ms.bottom_margin_mm * ppm)), 1)
    min_w, max_w = ms.min_spear_width_mm * ppm, ms.max_spear_width_mm * ppm

    def band_runs(lift: int) -> list[tuple[int, int]]:
        top = col_bottom - edge - lift
        in_band = (rows_idx <= top) & (rows_idx > top - band)
        filled = (closed.astype(bool) & in_band).sum(axis=0) >= 0.8 * band
        filled &= top >= band
        return _bridge(_runs(filled), max_w)

    not_down = (
        "spear does not reach the bottom of the grey zone: its base must be "
        f"within about {ms.bottom_margin_mm + 1:.0f} mm of the zone's bottom edge"
    )
    runs = band_runs(0)
    candidates = [(lo, hi) for lo, hi in runs if min_w <= hi - lo + 1 <= max_w]
    if not candidates:
        side = [
            r for r in runs if 0.25 * min_w <= r[1] - r[0] + 1 and (r[0] <= 1 or r[1] >= width - 2)
        ]
        if side:
            return missing("spear partly outside the grey zone: stand it wholly on the grey", raw)
        for lift_mm in (6.0, 12.0, 20.0, 30.0):
            lifted = band_runs(int(round(lift_mm * ppm)))
            if any(min_w <= hi - lo + 1 <= max_w for lo, hi in lifted):
                return missing(not_down, raw)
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
    run_w = run_hi - run_lo + 1
    bottom = int(col_bottom[run_lo : run_hi + 1].min())
    band_rows = slice(bottom - edge - band + 1, bottom - edge + 1)
    k_rough = run_w / ppm / ms.spear_diameter_mm

    # The stem's own colour, from the band: spear pixels, glare (the bright tail) left out.
    m = max(int(0.1 * run_w), 1)
    region = (slice(band_rows.start, band_rows.stop), slice(run_lo + m, run_hi - m + 1))
    sel = raw[region].astype(bool)
    if sel.sum() < 10:
        return missing("no spear rising from the bottom of the mat", raw)
    lab_s, lin_s = zone.lab[region][sel], zone.lin[region][sel]
    keep = diffuse_selection(lab_s[:, 0], cs.mat_dark_start_percentile, 2 * cs.mat_glare_step_l)
    stem_lab = np.median(lab_s[keep], axis=0)
    stem_lin = np.median(lin_s[keep], axis=0)
    cy, cx = (band_rows.start + band_rows.stop) // 2, (run_lo + run_hi) // 2
    grey_lab_band = np.array([zone.grey_l[cy, cx], grey[1], grey[2]])
    axis_lab = stem_lab - grey_lab_band
    axis_lin = stem_lin - zone.grey_lin[cy, cx]
    if np.linalg.norm(axis_lab) < 0.75 * ds.foreground_delta_e:
        return missing("the spear's colour is too close to the mat's grey to measure", raw)
    # Where each pixel lies between the local grey (0) and the stem (1): u in Lab decides
    # what is spear, t in linear light places the edges.
    local_lab = zone.lab - np.dstack(
        [zone.grey_l, np.full_like(zone.grey_l, grey[1]), np.full_like(zone.grey_l, grey[2])]
    )
    u = (local_lab @ axis_lab.astype(np.float32)) / float(axis_lab @ axis_lab)
    t = ((zone.lin - zone.grey_lin) @ axis_lin.astype(np.float32)) / float(axis_lin @ axis_lin)
    core = ((u >= ms.spear_core_fraction) & valid).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    # The band's run may include a shadow beside the spear (it differs from the grey
    # too); the spear itself is the core run within it.
    core_band = core[band_rows].sum(axis=0) >= 0.8 * band
    # Pieces of core are one spear when the gap between them is a glare stripe: narrow
    # enough (as for the band above), or lighter than the grey there, which a shadow or
    # the lit grey between two objects never is.
    lighter = np.median(u[band_rows], axis=0) < -0.2
    pieces: list[tuple[int, int]] = []
    for lo, hi in _runs(core_band):
        if pieces:
            plo, phi = pieces[-1]
            span = hi - plo + 1
            gap = slice(phi + 1, lo)
            if span <= max_w and (lo - phi - 1 <= 0.6 * span or lighter[gap].any()):
                pieces[-1] = (plo, hi)
                continue
        pieces.append((lo, hi))
    core_runs = [
        (lo, hi) for lo, hi in pieces if hi >= run_lo and lo <= run_hi and min_w <= hi - lo + 1
    ]
    if not core_runs:
        return missing("no spear rising from the bottom of the mat", raw)
    run_lo, run_hi = max(core_runs, key=lambda r: r[1] - r[0])
    run_w = run_hi - run_lo + 1
    k_rough = run_w / ppm / ms.spear_diameter_mm

    # Follow the stem up from the band, row by row, so a tilted spear stays in view.
    half_window = 0.5 * run_w + 1.5 * ppm
    centre = 0.5 * (run_lo + run_hi)
    lefts: dict[int, int] = {}
    rights: dict[int, int] = {}
    gap, top_core = 0, None
    widest = 0.5 * max_w + 1.5 * ppm
    for r in range(bottom - edge, -1, -1):
        lo = int(max(round(centre - half_window), 0))
        hi = int(min(round(centre + half_window), width - 1))
        cols = np.flatnonzero(core[r, lo : hi + 1])
        if len(cols) == 0:
            gap += 1
            if gap > max(2, int(0.3 * ppm)):
                break
            continue
        gap = 0
        left, right = lo + int(cols[0]), lo + int(cols[-1])
        # Spear reaching the window's side (the rim past a glare stripe, say): look as
        # far as a spear can be wide.
        if left == lo and lo > 0:
            far = int(max(round(centre - widest), 0))
            run = core[r, far : lo + 1][::-1]
            left = lo - (int(np.argmin(run)) - 1 if not run.all() else len(run) - 1)
        if right == hi and hi < width - 1:
            far = int(min(round(centre + widest), width - 1))
            run = core[r, hi : far + 1]
            right = hi + (int(np.argmin(run)) - 1 if not run.all() else len(run) - 1)
        lefts[r], rights[r] = left, right
        top_core = r
        centre = 0.5 * (lefts[r] + rights[r])
    if top_core is None:  # in the band, but not down at the zone's bottom edge
        return missing(not_down, raw)
    spear_mask = np.zeros((height, width), np.uint8)
    for r in lefts:
        spear_mask[r, lefts[r] : rights[r] + 1] = 1
    top_edge = (
        "tip at the top edge of the analysed area (grey zone, rectangle or picture): "
        "the spear is too tall to measure here"
    )
    above = slice(max(top_core - 3, 0), top_core)
    if top_core < 3 or not valid[above, lefts[top_core] : rights[top_core] + 1].all():
        return missing(top_edge, spear_mask, candidates=n_candidates)

    # Tip shape: a narrow nub on top, the full stem width within a taper's length.
    spear_px = k_rough * ppm  # rectified px per spear mm
    nub_rows = [r for r in lefts if r <= top_core + spear_px]
    nub_width = max(rights[r] - lefts[r] + 1 for r in nub_rows) / spear_px
    full_rows = [r for r in sorted(lefts) if rights[r] - lefts[r] + 1 >= 0.85 * run_w]
    taper = (full_rows[0] - top_core) / spear_px if full_rows else math.inf
    stem_len = (bottom - edge - top_core) / spear_px
    if nub_width > ms.max_nub_width_mm or (taper > ms.max_taper_mm and stem_len > ms.max_taper_mm):
        return missing(
            "the top of the object on the mat is not shaped like a spear tip (a shadow or "
            "something else touching the tip?)",
            spear_mask,
            candidates=n_candidates,
        )

    # Stem edges: rows clear of the taper (or the band, if little stem is in view).
    stem_top = int(math.ceil(top_core + ms.taper_mm * spear_px))
    stem_rows = [r for r in range(stem_top, bottom - edge + 1) if r in lefts]
    short_stem = len(stem_rows) < 3.0 * ppm
    if short_stem:
        stem_rows = [r for r in range(band_rows.start, band_rows.stop) if r in lefts]
    inner = max(int(round(1.5 * ppm)), 3)
    win = max(int(round(1.0 * ppm)), 2)
    clear = int(round(2.0 * ppm))
    ok_rows = valid.astype(bool)

    def inside(r: int, side: int) -> tuple[int, float] | None:
        """(column where the spear is most itself near this side, its plateau level)."""
        lft, rgt = lefts[r], rights[r]
        mid = (lft + rgt) // 2
        a, b = (
            (lft, max(min(lft + inner, mid), lft))
            if side < 0
            else (min(max(rgt - inner, mid), rgt), rgt)
        )
        seg, seg_core = t[r, a : b + 1], core[r, a : b + 1]
        if not seg_core.any():
            return None
        return a + int(np.argmax(seg)), float(np.percentile(seg[seg_core], 75))

    # The blur: 25-75 % width of the sides where only lit grey lies beyond (1.349 sigma
    # for a Gaussian edge). The sharper side is the honest one.
    spreads: list[list[float]] = [[], []]
    for r in stem_rows:
        for j, side in enumerate((-1, 1)):
            got = inside(r, side)
            if got is None:
                continue
            b = lefts[r] if side < 0 else rights[r]
            a2, b2 = sorted((b + side * clear, b + side * (clear + win)))
            if a2 < 0 or b2 >= width or np.median(t[r, a2 : b2 + 1]) > _SHADOW_PRESENT:
                continue
            e = _edge(t[r], got[0], side, got[1], 0.0)
            if e is not None:
                spreads[j].append(e[1])
    have = [np.median(v) for v in spreads if v]
    sigma = float(np.clip(min(have) / 1.349, 0.5, 2.0 * ppm)) if have else 0.25 * ppm
    max_spread = 1.6 * 1.349 * sigma + 1.0

    # A side is "sharp" when it is one blurred step down to the grey (or half-way to a
    # shadow); "soft" when the spear's own glare or lit rim runs into it. Soft sides are
    # only used when there are not enough sharp ones (the width, and so k, is then less
    # certain; the height near the 80 mm line hardly depends on it).
    rows_found: dict[bool, list[tuple[int, float, float]]] = {True: [], False: []}
    cut_rows = 0
    for r in stem_rows:
        found, sharp = [], True
        for side in (-1, 1):
            got = inside(r, side)
            if got is None:
                break
            b = lefts[r] if side < 0 else rights[r]
            e = _profile_edge(t[r], u[r], ok_rows[r], got[0], b, side, got[1], sigma, win)
            if e is not None and e.cut:
                cut_rows += 1
                break
            if e is None or e.outside > 0.75 * got[1]:
                break  # no edge, or a shadow nearly as dark as the spear beside it
            if e.beyond or e.spread > max_spread:
                if e.outside > 0:
                    break  # a shadow and a soft edge: cannot say where the spear ends
                sharp = False
            found.append(e.pos)
        if len(found) == 2:
            rows_found[sharp].append((r, found[1] - found[0], 0.5 * (found[0] + found[1])))
    if cut_rows > 0.3 * max(len(stem_rows), 1):
        return missing(
            "spear partly outside the grey zone: stand it wholly on the grey",
            spear_mask,
            candidates=n_candidates,
        )
    need = max(3, 0.5 * len(stem_rows))
    soft_edges = len(rows_found[True]) < need
    chosen = rows_found[True] if not soft_edges else rows_found[True] + rows_found[False]
    if len(chosen) < need:
        return missing(
            "stem edges not found (a dark shadow or glare along the stem?)",
            spear_mask,
            candidates=n_candidates,
        )
    rows_used = [r for r, _, _ in chosen]
    widths = [w for _, w, _ in chosen]
    centres = [c for _, _, c in chosen]
    width_px = float(np.median(widths))
    center_col = float(np.median(centres))
    tilt, slope, offset = 0.0, 0.0, center_col
    if len(rows_used) >= 5 and np.ptp(rows_used) > 0:
        slope, offset = np.polyfit(np.asarray(rows_used, float), np.asarray(centres), 1)
        tilt = math.degrees(math.atan(slope))
    line_col = float(slope * geo.row(mat.LINE_Y_MM) + offset)  # where it crosses the line

    # Tip: in the nub's columns (away from its rounded corners), the half-way crossing
    # from the nub up to what is just above it.
    probe = min(top_core + int(round(0.5 * spear_px)), max(lefts))
    while probe not in lefts:
        probe -= 1
    lft, rgt = lefts[probe], rights[probe]
    trim = min(int(math.ceil(sigma)), (rgt - lft) // 4)
    nub_end = min(top_core + int(round(1.0 * spear_px)) + 1, height)
    shadow_reason = (
        "a dark shadow or object touches the spear's tip, so where the tip ends cannot be "
        "told (light the mat evenly, or move the lamp)"
    )
    glare_reason = (
        "glare on the spear's tip hides where it ends (shade or move the lamp, or turn the "
        "spear so the shine is off its tip)"
    )
    # Just above a true tip lies the mat's grey, or a faint shadow. Anything else there
    # that differs from the grey (the spear's own glare hiding its top, or something
    # touching it) means the top found is not where the spear ends.
    far = top_core - int(math.ceil(2.5 * sigma + 1))
    # (not the zone's own printed top edge, which blurs into the paper beyond it)
    rows_above = slice(max(far - int(round(1.5 * spear_px)), edge), max(far + 1, edge))
    axis_col = slope * top_core + offset  # the stem's axis, carried up to the top found
    cols_above = slice(
        max(int(round(axis_col - 0.5 * width_px)), 0),
        min(int(round(axis_col + 0.5 * width_px)), width - 1) + 1,
    )
    above = dist[rows_above, cols_above][valid[rows_above, cols_above].astype(bool)]
    if above.size and np.mean(above > ds.foreground_delta_e) > 0.05:
        lit = bool((u[rows_above, cols_above] < -0.2).any())  # lighter than grey: glare
        return missing(glare_reason if lit else shadow_reason, spear_mask, candidates=n_candidates)
    tips, tip_spreads = [], []
    for c in range(lft + trim, rgt - trim + 1):
        nub_core = core[top_core:nub_end, c]
        if not nub_core.any():
            continue  # glare on this column of the nub
        col = t[:, c]
        # The nub's top is level: its highest spear pixel is where every column's edge
        # is (a column by the nub's rounded corner starts lower, but its edge does not).
        boundary = top_core
        seg = col[top_core:nub_end]
        peak = top_core + int(np.argmax(seg))
        level = float(np.percentile(seg[nub_core], 75))
        e = _profile_edge(col, u[:, c], ok_rows[:, c], peak, boundary, -1, level, sigma, win)
        if e is None:
            continue
        if e.cut:
            return missing(top_edge, spear_mask, candidates=n_candidates)
        if e.beyond or (e.outside > 0 and e.outside_u >= ms.shadow_max_fraction):
            return missing(shadow_reason, spear_mask, candidates=n_candidates)
        # Just above a true tip lies the mat's grey (or a shadow, handled above). Anything
        # else there that differs from the grey is the spear's own glare hiding its top:
        # the edge found would be the glare's, below the real tip.
        tips.append(e.pos)
        tip_spreads.append(e.spread)
    if not tips:
        return missing("tip edge not found", spear_mask, candidates=n_candidates)
    # A clean tip blurs like the stem's sides; a shadow or a second edge right above it
    # stretches the transition.
    if float(np.median(tip_spreads)) > max_spread:
        return missing(shadow_reason, spear_mask, candidates=n_candidates)
    tip_row = float(np.median(tips))

    # Colour: the stem's width less the blur at each side, in 12 strips across it so a
    # glare stripe is left out whole (a broad one can leave only the rims), cast removed
    # with the zone's grey.
    grey_linear = tuple(float(v) for v in zone.grey_lin[cy, cx])
    pixels, groups = [], []
    for r, w, cc in zip(rows_used, widths, centres, strict=True):
        half = 0.5 * w - (2.5 * sigma + 1.0)
        a, b = int(math.ceil(cc - half)), int(math.floor(cc + half))
        if half <= 0 or b <= a:
            continue
        pixels.append(view[r, a : b + 1])
        groups.append(
            np.clip((np.arange(a, b + 1) - (cc - half)) / (2 * half) * 12, 0, 11).astype(int)
        )
    color_stats = None
    if pixels:
        color_stats = diffuse_patch_stats(
            np.concatenate(pixels), cs, grey_linear, np.concatenate(groups)
        )
    grey_wb = white_balanced_lab(linear_to_srgb8(np.asarray(grey_linear))[None], grey_linear)
    contours, _ = cv2.findContours(spear_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    return (
        _ZoneFrame(
            measurement,
            grey_lightness=float(grey_wb[0, 0]),
            short_stem=short_stem,
            tilt_deg=tilt,
            soft_edges=soft_edges,
            line_x_mm=geo.x_mm(line_col),
            grey_linear=grey_linear,
        ),
        spear_mask,
    )


# ------------------------------------------------------------ colour


def _sample_box(
    image: np.ndarray, fit: MatFit, box, inset_mm: float, roi_mask: np.ndarray
) -> PatchStats | None:
    """Colour of the inside of one of the mat's boxes, or None if it is not in view."""
    pixels = _box_pixels(image, fit, box, inset_mm, roi_mask)
    return None if pixels is None else patch_stats(pixels)


def _box_pixels(
    image: np.ndarray, fit: MatFit, box, inset_mm: float, roi_mask: np.ndarray
) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    inner = (x0 + inset_mm, y0 + inset_mm, x1 - inset_mm, y1 - inset_mm)
    geo = _patch_geometry(inner, max(fit.px_per_mat_mm or 3.0, 3.0))
    seen = rectify(roi_mask, geo, fit.homography) > 0
    if seen.mean() < 0.9:
        return None
    return rectify(image, geo, fit.homography)[seen]


def classify_on_mat(
    spear: PatchStats | None,
    black: PatchStats | None,
    grey_lightness: float,
    settings: ColorSettings,
) -> tuple[ColorClass, float, str]:
    """Classify one frame's stem sample against the mat's black box and grey zone.
    Returns (class, confidence 0..1, reason).

    BLACK needs the spear about as dark as the black box (L* at most
    mat_black_max_delta_l above it) and close to neutral (chroma of the median a*, b*).
    f places the spear's lightness between the black box (0) and the grey zone (1);
    between the BLACK and NON_BLACK limits there is a deliberate gap -> UNKNOWN.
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
            f"the mat's black box is not clearly darker than its grey zone (box L* "
            f"{black.lab_median[0]:.0f}, grey L* {grey_lightness:.0f}, need "
            f"{s.mat_min_reference_contrast:.0f} apart): shade glare off the box, check the "
            "exposure, or glue a matte black PLA chip on it",
        )
    d_l = spear.lab_median[0] - black.lab_median[0]
    f = d_l / contrast
    chroma = float(math.hypot(spear.lab_median[1], spear.lab_median[2]))
    detail = f"L* {d_l:+.1f} vs the black box, {f:+.2f} of black-to-grey, C* {chroma:.1f}"
    if (
        d_l <= s.mat_black_max_delta_l
        and f <= s.mat_black_max_fraction
        and chroma <= s.mat_black_max_chroma
    ):
        margin = min(
            (s.mat_black_max_delta_l - d_l) / s.mat_black_max_delta_l,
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


def line_offset_from_reference(
    measured_height_mm: float, true_height_mm: float, k: float, current_offset_mm: float = 0.0
) -> float:
    """The `MatSettings.line_offset_mm` that makes a spear of known height read true.

    Measure a spear of known height (best: an 80.0 mm black one, at the middle of the
    zone, several bursts averaged) with the current offset, then use the value returned.
    A line moved by d mat mm moves every height by d / k, hence the factor k.
    """
    if not (math.isfinite(measured_height_mm) and math.isfinite(true_height_mm)) or k <= 0:
        raise ValueError("need finite heights and a positive magnification")
    return current_offset_mm + k * (true_height_mm - measured_height_mm)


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
    *,
    reference_fit: MatFit | None = None,
) -> MatAnalysis:
    """Find the mat, measure the burst and run the shared decision function.

    `reference_fit`: the fit from "Find mat". The burst's own fit is used when it agrees
    with it; when the markers are hard to read, the reference is used if enough markers
    confirm it; a mat that moved gives UNKNOWN.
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
    if reference_fit is not None:
        checked, note = check_against_reference(fit, reference_fit, ms.reference_fit_tolerance_px)
        if checked is None:
            failed = dataclasses.replace(fit, valid=False, problems=(note,))
            return MatAnalysis(
                _unknown((note,), timings=timings, warnings=fit.warnings), failed, roi
            )
        fit = checked
    if not fit.valid:
        return MatAnalysis(_unknown(fit.problems, timings=timings, warnings=fit.warnings), fit, roi)

    # Rectified at twice the camera's scale, at most 8 px per mm (so about 1.2-1.6x at
    # 5-6.5 px per mm): enough for sub-pixel edges, which come from interpolation anyway.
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
        if sum(z.soft_edges for z in good) * 2 > len(good):
            k_relative = max(k_relative, 2.5 * ms.min_magnification_uncertainty)
            warnings.append(
                "the stem's sides are soft (glare or a lit rim at its edge): the mat's "
                "magnification is less certain"
            )
        if sum(z.short_stem for z in good) * 2 > len(good):
            warnings.append(
                "little of the stem is in view below the tip: the mat's magnification "
                "was measured on the lowest part only"
            )
    xs = np.array([z.measurement.x_mm for z in good])
    if float(np.ptp(xs)) / k > ds.max_x_spread_mm:
        return unknown("spear moved during the burst (wait until stationary)")
    tilt = float(np.median([z.tilt_deg for z in good]))
    if abs(tilt) > ms.tilt_warn_deg:
        warnings.append(
            f"the spear stands {tilt:+.1f} degrees off the mat's vertical: level the mat "
            "(or straighten the spear); the height is less certain away from the middle"
        )

    line_y = mat.LINE_Y_MM + ms.line_offset_mm
    tips = np.array([z.measurement.tip_y_mm for z in good])
    heights = mat.REFERENCE_HEIGHT_MM + (line_y - tips) / k
    height = float(np.median(heights))
    native_px_per_spear_mm = fit.px_per_mat_mm * k
    zone_middle = 0.5 * (mat.SPEAR_ZONE_MM[0] + mat.SPEAR_ZONE_MM[2])
    terms = {
        "tip edge": ds.edge_uncertainty_px / native_px_per_spear_mm,
        "frame spread": float(np.ptp(heights)) / 2,
        "magnification": k_relative * abs(height - mat.REFERENCE_HEIGHT_MM),
        "mat fit": (fit.reprojection_rms_px or 0.0) / native_px_per_spear_mm,
        # Line placement and tip-shape bias: not visible in any one burst.
        "alignment": ms.alignment_uncertainty_mm,
        # A mat turned against the vertical puts the line too high on one side and too
        # low on the other (about its middle, where it is zeroed); the spear's tilt on the
        # mat shows how much (a leaning spear adds to it, so this errs on the safe side).
        "mat level": abs(float(np.median([z.line_x_mm for z in good])) - zone_middle)
        * math.tan(math.radians(abs(tilt)))
        / k,
    }
    height_est = HeightEstimate(
        height, float(sum(terms.values())), len(good) / len(frames), tuple(warnings)
    )

    votes = []
    for frame, z in zip(frames, zone_frames, strict=True):
        if not z.measurement.found:
            continue
        pixels = _box_pixels(frame, fit, mat.CHIP_BOXES_MM[0], ms.chip_inset_mm, roi_mask)
        black = None if pixels is None else diffuse_patch_stats(pixels, cs, z.grey_linear)
        votes.append(classify_on_mat(z.measurement.color_stats, black, z.grey_lightness, cs))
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
    *,
    reference_fit: MatFit | None = None,
) -> SpearAnalysis:
    """`analyze_mat`, returning only what `detection.analyze_burst` returns."""
    return analyze_mat(frames, settings, roi, camera_index, reference_fit=reference_fit).analysis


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
