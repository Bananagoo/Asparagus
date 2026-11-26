"""Calibration board: geometry, ArUco detection, homography, swatch ROI, save/load.

Three vertical coordinate systems appear in this project; keep them apart:
* sheet y   - mm from the top of the *uncut* A4 sheet, increasing downward (PDF/design).
* table z   - mm above the tabletop, increasing upward. The cut edge (y = 265) is z = 0.
* spear h   - mm above the removable-spear base junction (y = 228, z = 37).

The homography H maps sheet mm (x, y) -> image pixels (u, v). It is fitted to every
outer corner of the markers in view, and its reprojection residual is the quality
measure. H is only exact *on the board plane*; see LIMITATIONS.

Two boards are understood (see boards.py): v1 (IDs 0-3, all four required) and v2
(IDs 10-15, any four with one on each side of the slot). The board is recognised from
its marker IDs. The module-level height helpers below are for v1; board-aware code
should use `BoardCalibration.spec`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from me320_sensing.boards import BOARDS, V1, BoardSpec, board_for_ids
from me320_sensing.color import PatchStats, patch_stats
from me320_sensing.config import (
    ARUCO_MARKERS_MM,
    HARVEST_THRESHOLD_MM,
    SHEET_CUT_Y_MM,
    SPEAR_ZERO_Y_MM,
    CalibrationSettings,
)
from me320_sensing.storage import StorageError, load_json, save_json

SCHEMA_VERSION = 1
REQUIRED_IDS: tuple[int, ...] = tuple(sorted(ARUCO_MARKERS_MM))

LIMITATIONS: tuple[str, ...] = (
    "Board homography is exact only on the board plane; a spear nearer to or farther "
    "from the camera than the board appears larger or smaller.",
    "Lens distortion is not corrected (no checkerboard/ChArUco intrinsic calibration in V1).",
    "Uniform print scaling (e.g. 'fit to page') cannot be detected from the markers; "
    "verify the 50 mm print-check bar with a ruler.",
)

# ------------------------------------------------------------ coordinates


def marker_corners_mm(marker_id: int) -> np.ndarray:
    """Sheet coordinates of one marker's four outer corners, shape (4, 2).

    Order is top-left, top-right, bottom-right, bottom-left: the same order in
    which OpenCV's ArUco detector returns corners for an upright marker.
    """
    for spec in BOARDS.values():
        if marker_id in spec.markers_mm:
            return spec.marker_corners(marker_id)
    raise KeyError(f"marker {marker_id} is not on the calibration board")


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


def sheet_to_image(homography: np.ndarray, points_mm: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_mm, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)


def image_to_sheet(homography: np.ndarray, points_px: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_px, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(homography)).reshape(-1, 2)


def local_px_per_mm(homography: np.ndarray, x_mm: float, y_mm: float) -> float:
    """Average image scale (px per mm) of the board plane around one point."""
    p = sheet_to_image(homography, [[x_mm, y_mm], [x_mm + 1, y_mm], [x_mm, y_mm + 1]])
    return float((np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[0])) / 2)


# ------------------------------------------------------------ detection


@dataclass(frozen=True)
class MarkerDetection:
    corners: dict[int, np.ndarray]  # id -> (4, 2) px, required IDs only (first seen)
    duplicate_ids: tuple[int, ...] = ()
    unexpected_ids: tuple[int, ...] = ()


def _detector() -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # sub-pixel corners
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary, params)


def _detect_raw(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Every marker found, as (id, corners), before deciding which board it belongs to."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _rejected = _detector().detectMarkers(gray)
    ids = [] if ids is None else ids.ravel()
    return [(int(i), c.reshape(4, 2).astype(np.float64)) for c, i in zip(corners, ids, strict=True)]


def _group_markers(raw: list[tuple[int, np.ndarray]], board: BoardSpec) -> MarkerDetection:
    found: dict[int, np.ndarray] = {}
    duplicates: set[int] = set()
    unexpected: set[int] = set()
    for i, c in raw:
        if i not in board.markers_mm:
            unexpected.add(i)
        elif i in found:
            duplicates.add(i)
        else:
            found[i] = c
    return MarkerDetection(found, tuple(sorted(duplicates)), tuple(sorted(unexpected)))


def detect_markers(image: np.ndarray, board: BoardSpec = V1) -> MarkerDetection:
    return _group_markers(_detect_raw(image), board)


def any_board_markers(image: np.ndarray) -> list[int]:
    """IDs of markers from any known board (used to check a board has been removed)."""
    known = {i for spec in BOARDS.values() for i in spec.markers_mm}
    return sorted({i for i, _ in _detect_raw(image) if i in known})


def fit_board_homography(
    corners_px: dict[int, np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray]:
    """Least-squares homography sheet-mm -> px from all corners of the given markers.

    Returns (H, per-corner residuals in px). Uses every corner (no RANSAC) so that
    a bad corner shows up in the residual instead of being silently discarded.
    """
    ids = sorted(corners_px)
    src = np.vstack([marker_corners_mm(i) for i in ids])
    dst = np.vstack([corners_px[i] for i in ids])
    homography, _ = cv2.findHomography(src, dst, 0)
    if homography is None or not np.all(np.isfinite(homography)):
        return None, np.full(len(src), np.inf)
    residuals = np.linalg.norm(sheet_to_image(homography, src) - dst, axis=1)
    return homography, residuals


# ------------------------------------------------------------ calibration record


@dataclass(frozen=True)
class SwatchSample:
    roi_px: tuple[int, int, int, int]  # x, y, w, h in image pixels
    roi_mm: tuple[tuple[float, float], ...]  # ROI corners on the sheet (for the record)
    stats: PatchStats


@dataclass(frozen=True)
class BoardCalibration:
    valid: bool
    problems: tuple[str, ...]
    warnings: tuple[str, ...]
    image_width: int
    image_height: int
    camera_index: int | None = None
    camera_name: str = ""
    simulated: bool = False
    created_at: str = ""
    homography: np.ndarray | None = None  # sheet mm -> image px
    marker_corners_px: dict[int, np.ndarray] = field(default_factory=dict)
    reprojection_rms_px: float | None = None
    reprojection_max_px: float | None = None
    px_per_mm_at_spear: float | None = None
    paper_stats: PatchStats | None = None
    swatch: SwatchSample | None = None
    # Empty-backdrop brightness captured after removing the board; detections compare
    # against it to notice and compensate lighting/exposure changes.
    backdrop_reference: PatchStats | None = None
    lens_intrinsics: None = None  # reserved: V1 has no intrinsic calibration
    limitations: tuple[str, ...] = LIMITATIONS
    board: str = "v1"  # which board this was fitted to (a key of boards.BOARDS)

    @property
    def spec(self) -> BoardSpec:
        return BOARDS[self.board]

    @property
    def reprojection_rms_mm(self) -> float | None:
        if self.reprojection_rms_px is None or not self.px_per_mm_at_spear:
            return None
        return self.reprojection_rms_px / self.px_per_mm_at_spear

    @property
    def ready_for_detection(self) -> bool:
        return self.valid and self.swatch is not None

    @property
    def missing_steps(self) -> list[str]:
        """Operator steps still needed before colour can be classified."""
        steps = []
        if not self.valid:
            steps.append("calibrate the board")
        if self.swatch is None:
            steps.append("select the black PLA swatch")
        if self.backdrop_reference is None:
            steps.append("remove the board and capture the backdrop reference")
        return steps

    def compatibility_problems(
        self, width: int, height: int, camera_index: int | None
    ) -> list[str]:
        """Reasons this calibration must not be used for the current camera/frames."""
        problems = []
        if (width, height) != (self.image_width, self.image_height):
            problems.append(
                f"calibrated at {self.image_width}x{self.image_height}, "
                f"current frames are {width}x{height}: recalibrate"
            )
        if self.camera_index is not None and camera_index != self.camera_index:
            problems.append(
                f"calibrated with camera {self.camera_index}, current camera is "
                f"{camera_index}: recalibrate (or acknowledge if it is the same device)"
            )
        return problems

    # -- JSON ------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        swatch = None
        if self.swatch is not None:
            swatch = {
                "roi_px": list(self.swatch.roi_px),
                "roi_mm": [list(p) for p in self.swatch.roi_mm],
                "stats": self.swatch.stats.to_dict(),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "valid": self.valid,
            "problems": list(self.problems),
            "warnings": list(self.warnings),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "camera_index": self.camera_index,
            "camera_name": self.camera_name,
            "simulated": self.simulated,
            "created_at": self.created_at,
            "homography_mm_to_px": None if self.homography is None else self.homography.tolist(),
            "marker_corners_px": {str(k): v.tolist() for k, v in self.marker_corners_px.items()},
            "reprojection_rms_px": self.reprojection_rms_px,
            "reprojection_max_px": self.reprojection_max_px,
            "reprojection_rms_mm": self.reprojection_rms_mm,
            "px_per_mm_at_spear": self.px_per_mm_at_spear,
            "paper_stats": None if self.paper_stats is None else self.paper_stats.to_dict(),
            "swatch": swatch,
            "backdrop_reference": None
            if self.backdrop_reference is None
            else self.backdrop_reference.to_dict(),
            "lens_intrinsics": None,
            "board": {
                "name": self.board,
                "aruco_dictionary": "DICT_4X4_50",
                "marker_size_mm": self.spec.marker_size_mm,
                "markers_top_left_mm": {str(k): list(v) for k, v in self.spec.markers_mm.items()},
                "sheet_cut_y_mm": self.spec.cut_y_mm,
                "spear_zero_y_mm": self.spec.zero_y_mm,
            },
            "limitations": list(self.limitations),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BoardCalibration:
        if d.get("schema_version") != SCHEMA_VERSION:
            raise StorageError(
                f"calibration schema {d.get('schema_version')!r} is not supported "
                f"(expected {SCHEMA_VERSION}); recalibrate"
            )
        h = d.get("homography_mm_to_px")
        homography = None if h is None else np.array(h, np.float64)
        problems = list(d.get("problems", []))
        valid = bool(d.get("valid"))
        if homography is not None and (
            homography.shape != (3, 3) or not np.all(np.isfinite(homography))
        ):
            homography, valid = None, False
            problems.append("stored homography is malformed")
        if valid and homography is None:
            valid = False
            problems.append("stored calibration has no homography")
        sw = d.get("swatch")
        swatch = None
        if sw is not None:
            swatch = SwatchSample(
                roi_px=tuple(int(v) for v in sw["roi_px"]),
                roi_mm=tuple(tuple(p) for p in sw["roi_mm"]),
                stats=PatchStats.from_dict(sw["stats"]),
            )
        paper = d.get("paper_stats")
        backdrop = d.get("backdrop_reference")
        board = (d.get("board") or {}).get("name", "v1")  # files from before v2 are v1
        if board not in BOARDS:
            valid = False
            problems.append(f"stored calibration is for unknown board {board!r}: recalibrate")
            board = "v1"
        return cls(
            board=board,
            valid=valid,
            problems=tuple(problems),
            warnings=tuple(d.get("warnings", [])),
            image_width=int(d["image_width"]),
            image_height=int(d["image_height"]),
            camera_index=d.get("camera_index"),
            camera_name=d.get("camera_name", ""),
            simulated=bool(d.get("simulated", False)),
            created_at=d.get("created_at", ""),
            homography=homography,
            marker_corners_px={
                int(k): np.array(v, np.float64) for k, v in d.get("marker_corners_px", {}).items()
            },
            reprojection_rms_px=d.get("reprojection_rms_px"),
            reprojection_max_px=d.get("reprojection_max_px"),
            px_per_mm_at_spear=d.get("px_per_mm_at_spear"),
            paper_stats=None if paper is None else PatchStats.from_dict(paper),
            swatch=swatch,
            backdrop_reference=None if backdrop is None else PatchStats.from_dict(backdrop),
        )


def save_calibration(cal: BoardCalibration, path: str | Path) -> Path:
    return save_json(path, cal.to_dict())


def load_calibration(path: str | Path) -> BoardCalibration:
    try:
        return BoardCalibration.from_dict(load_json(path))
    except (KeyError, TypeError, ValueError) as exc:
        raise StorageError(f"calibration file {path} is incomplete or corrupt: {exc}") from exc


# ------------------------------------------------------------ calibrate


def _polygon_pixels(image: np.ndarray, polygon_px: np.ndarray) -> np.ndarray:
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(polygon_px).astype(np.int32)], 255)
    return image[mask > 0]


def _rect_mm(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def calibrate_board(
    image: np.ndarray,
    settings: CalibrationSettings | None = None,
    camera_index: int | None = None,
    camera_name: str = "",
    simulated: bool = False,
) -> BoardCalibration:
    """Detect the board and fit H. Always returns a record; check `.valid`/`.problems`."""
    s = settings or CalibrationSettings()
    h_img, w_img = image.shape[:2]
    raw = _detect_raw(image)
    board = board_for_ids(i for i, _ in raw)
    det = _group_markers(raw, board)
    problems: list[str] = []
    warnings: list[str] = []

    if det.unexpected_ids:
        warnings.append(f"ignored marker IDs not on this board: {list(det.unexpected_ids)}")
    if det.duplicate_ids:
        problems.append(f"marker ID(s) {list(det.duplicate_ids)} seen more than once (ambiguous)")
    missing = board.marker_problems(det.corners)
    problems.extend(missing)
    if not missing and len(det.corners) < len(board.markers_mm):
        hidden = sorted(set(board.markers_mm) - set(det.corners))
        warnings.append(
            f"only {len(det.corners)} of {len(board.markers_mm)} markers visible "
            f"(ID(s) {hidden} hidden): usable, but re-aim for all of them if you can"
        )
    for i, c in det.corners.items():
        side = float(np.mean(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)))
        if side < s.min_marker_side_px:
            problems.append(
                f"marker {i} is only {side:.0f} px wide (< {s.min_marker_side_px:.0f}): "
                "move the camera closer"
            )

    common = dict(
        image_width=w_img,
        image_height=h_img,
        camera_index=camera_index,
        camera_name=camera_name,
        simulated=simulated,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        marker_corners_px=det.corners,
        board=board.name,
    )
    if missing:
        return BoardCalibration(False, tuple(problems), tuple(warnings), **common)

    homography, residuals = fit_board_homography(det.corners)
    if homography is None:
        problems.append("homography fit failed (degenerate marker geometry)")
        return BoardCalibration(False, tuple(problems), tuple(warnings), **common)

    rms = float(np.sqrt(np.mean(residuals**2)))
    worst = float(np.max(residuals))
    scale = local_px_per_mm(homography, *board.scale_probe_mm)
    rms_limit = max(s.max_reprojection_rms_px, s.max_reprojection_rms_mm * scale)
    worst_limit = max(s.max_reprojection_max_px, s.max_reprojection_max_mm * scale)
    if rms > rms_limit:
        problems.append(
            f"reprojection RMS {rms:.2f} px ({rms / scale:.2f} mm) > {rms_limit:.2f} px "
            "(board bent, wrong board, or blurred image)"
        )
    if worst > worst_limit:
        problems.append(
            f"worst corner error {worst:.2f} px ({worst / scale:.2f} mm) > {worst_limit:.2f} px"
        )

    paper_px = _polygon_pixels(image, sheet_to_image(homography, _rect_mm(*board.paper_sample_mm)))
    paper = patch_stats(paper_px) if len(paper_px) else None
    if paper is not None and paper.saturated_fraction > 0.05:
        warnings.append("paper is overexposed (clipped highlights): reduce light or exposure")

    return BoardCalibration(
        valid=not problems,
        problems=tuple(problems),
        warnings=tuple(warnings),
        homography=homography,
        reprojection_rms_px=rms,
        reprojection_max_px=worst,
        px_per_mm_at_spear=scale,
        paper_stats=paper,
        **common,
    )


# ------------------------------------------------------------ black-PLA swatch


def select_swatch(
    cal: BoardCalibration,
    image: np.ndarray,
    roi_px: tuple[int, int, int, int],
    settings: CalibrationSettings | None = None,
) -> tuple[SwatchSample | None, list[str]]:
    """Validate a user-dragged ROI on the black PLA swatch. Returns (sample, problems)."""
    s = settings or CalibrationSettings()
    if not cal.valid or cal.homography is None:
        return None, ["calibrate the board before selecting the swatch"]
    x, y, w, h = (int(round(v)) for v in roi_px)
    img_h, img_w = image.shape[:2]
    if w <= 0 or h <= 0:
        return None, ["empty selection"]
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        return None, ["selection extends outside the image"]
    if w * h < s.swatch_min_pixels:
        return None, [f"selection too small ({w * h} px < {s.swatch_min_pixels} px)"]

    problems = []
    board = cal.spec
    corners_mm = image_to_sheet(cal.homography, _rect_mm(x, y, x + w, y + h))
    if np.any(corners_mm[:, 1] >= board.swatch_max_y_mm):
        problems.append(board.swatch_region_problem)
    if (
        np.any(corners_mm[:, 0] < 0)
        or np.any(corners_mm[:, 0] > board.sheet_width_mm)
        or np.any(corners_mm[:, 1] < 0)
    ):
        problems.append("selection must be on the board")
    m = s.swatch_marker_margin_mm
    sx0, sy0 = corners_mm.min(axis=0)
    sx1, sy1 = corners_mm.max(axis=0)
    for i, (mx, my) in board.markers_mm.items():
        size = board.marker_size_mm
        if sx0 < mx + size + m and sx1 > mx - m and sy0 < my + size + m and sy1 > my - m:
            problems.append(f"selection overlaps marker {i} or its white border")
    if problems:
        return None, problems

    stats = patch_stats(image[y : y + h, x : x + w])
    if stats.saturated_fraction > s.swatch_max_saturated_fraction:
        problems.append(
            f"glare: {stats.saturated_fraction:.0%} of pixels clipped "
            "(move light or reselect a non-shiny area)"
        )
    if stats.lab_median[0] > s.swatch_max_lightness:
        problems.append(
            f"too bright for black PLA (L* {stats.lab_median[0]:.0f} > "
            f"{s.swatch_max_lightness:.0f}): did you select paper?"
        )
    if stats.lightness_std > s.swatch_max_lightness_std:
        problems.append(
            f"not uniform (L* spread {stats.lightness_std:.1f}): keep the selection "
            "inside the swatch, away from its edges"
        )
    if problems:
        return None, problems
    roi_mm = tuple((float(px), float(py)) for px, py in corners_mm)
    return SwatchSample((x, y, w, h), roi_mm, stats), []


def auto_select_swatch(
    cal: BoardCalibration, image: np.ndarray, settings: CalibrationSettings | None = None
) -> tuple[SwatchSample | None, list[str]]:
    """Sample the board's printed black square without the operator dragging a box.

    Only boards that print the square at a known place (v2) support this.
    """
    rect = cal.spec.swatch_rect_mm
    if rect is None:
        return None, [f"board {cal.board} has no printed black square: drag a box instead"]
    if not cal.valid or cal.homography is None:
        return None, ["calibrate the board before selecting the swatch"]
    x0, y0, x1, y1 = rect
    inset = 3.0  # stay off the square's edges, where blur mixes in paper
    quad = sheet_to_image(cal.homography, _rect_mm(x0 + inset, y0 + inset, x1 - inset, y1 - inset))
    cx, cy = quad.mean(axis=0)
    # Largest upright box centred on the square that stays inside the (rotated) quad.
    half_w = float(np.abs(quad[:, 0] - cx).min())
    half_h = float(np.abs(quad[:, 1] - cy).min())
    roi = (round(cx - half_w), round(cy - half_h), int(2 * half_w), int(2 * half_h))
    return select_swatch(cal, image, roi, settings)


def with_swatch(cal: BoardCalibration, swatch: SwatchSample) -> BoardCalibration:
    return replace(cal, swatch=swatch)


# ------------------------------------------------------------ drawing

_GREEN = (60, 170, 60)
_RED = (40, 40, 220)
_ORANGE = (0, 200, 255)
_CYAN = (220, 200, 0)
_LINE_COLORS = ((50, 50, 50), (200, 110, 30), (130, 140, 20))  # 0 mm, 80 mm, 100 mm


def _reference_lines(spec: BoardSpec) -> list[tuple[str, float, tuple[int, int, int]]]:
    """(label, sheet y, colour) of the height lines drawn over a calibrated image."""
    if spec is V1:
        return [
            (label, y, color)
            for (label, y), color in zip(REFERENCE_LINES_Y_MM.items(), _LINE_COLORS, strict=True)
        ]
    return [  # the 0 mm line of the smaller boards is below the camera's view
        (f"{HARVEST_THRESHOLD_MM:.0f} mm", spec.height_to_y(HARVEST_THRESHOLD_MM), _LINE_COLORS[1]),
        ("100 mm", spec.height_to_y(100.0), _LINE_COLORS[2]),
    ]


def draw_calibration_overlay(image: np.ndarray, cal: BoardCalibration) -> np.ndarray:
    """Copy of `image` with detected markers, fitted geometry and status drawn on it."""
    out = image.copy()
    for i, c in cal.marker_corners_px.items():
        cv2.polylines(out, [np.round(c).astype(np.int32)], True, _GREEN, 2)
        ((x, y),) = _int_pts(c[:1] + [0, -6])
        _label(out, f"ID {i}", (x, y), _GREEN)
    if cal.homography is not None:
        H, spec = cal.homography, cal.spec
        board = sheet_to_image(H, _rect_mm(0, 0, spec.sheet_width_mm, spec.cut_y_mm))
        cv2.polylines(out, [np.round(board).astype(np.int32)], True, (180, 180, 180), 1)
        x0, x1, x_text = spec.overlay_line_x_mm  # clear of the markers
        for label, y_mm, color in _reference_lines(spec):
            a, b, text_at = _int_pts(sheet_to_image(H, [[x0, y_mm], [x1, y_mm], [x_text, y_mm]]))
            cv2.line(out, a, b, color, 2, cv2.LINE_AA)
            _label(out, label, (text_at[0], text_at[1] + 4), color)
        if spec.slot_mm is not None:  # the column the spear has to stand in
            centre, width = spec.slot_mm
            for x in (centre - width / 2, centre + width / 2):
                a, b = _int_pts(
                    sheet_to_image(H, [[x, spec.height_to_y(50)], [x, spec.height_to_y(130)]])
                )
                cv2.line(out, a, b, _CYAN, 2, cv2.LINE_AA)
        for i in spec.markers_mm:  # reprojected corners: should sit on the detected ones
            for p in _int_pts(sheet_to_image(H, spec.marker_corners(i))):
                cv2.circle(out, p, 3, _RED, 1, cv2.LINE_AA)
    if cal.swatch is not None:
        x, y, w, h = cal.swatch.roi_px
        cv2.rectangle(out, (x, y), (x + w, y + h), _ORANGE, 2)
        _label(out, "black PLA ref", (x, y - 6), _ORANGE)
    if cal.valid:
        status = f"CALIBRATION VALID  rms {cal.reprojection_rms_px:.2f} px"
    else:
        status = "CALIBRATION INVALID: " + (cal.problems[0] if cal.problems else "unknown")
    _label(out, status[:90], (12, out.shape[0] - 14), _GREEN if cal.valid else _RED, 0.6, True)
    return out


def _int_pts(points: np.ndarray) -> list[tuple[int, int]]:
    return [(int(round(u)), int(round(v))) for u, v in points]


def _label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.5,
    background: bool = False,
) -> None:
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, 1 + (scale >= 0.6)
    if background:  # dark box so status text stays readable on any scene
        (w, h), base = cv2.getTextSize(text, font, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 4, y - h - 4), (x + w + 4, y + base + 2), (20, 20, 20), -1)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def rectify_board(
    image: np.ndarray, cal: BoardCalibration, px_per_mm: float = 3.0
) -> np.ndarray | None:
    """Fronto-parallel view of the cut board (sheet top to the cut edge) with reference lines."""
    if cal.homography is None:
        return None
    spec = cal.spec
    scale = np.diag([px_per_mm, px_per_mm, 1.0])
    size = (round(spec.sheet_width_mm * px_per_mm), round(spec.cut_y_mm * px_per_mm))
    view = cv2.warpPerspective(image, scale @ np.linalg.inv(cal.homography), size)
    for _label, y_mm, color in _reference_lines(spec):
        y = round(y_mm * px_per_mm)
        cv2.line(view, (0, y), (size[0] - 1, y), color, 1)
    return view
