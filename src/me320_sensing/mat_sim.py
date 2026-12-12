"""SIMULATED camera frames of the calibration mat with a spear standing in front of it.

For tests and demo mode only. Everything is painted on one flat "world" canvas in mat
millimetres (the mat's own coordinates, extended past its edges) and then warped into a
portrait camera frame with a fixed, mildly tilted homography.

A spear nearer the camera than the mat hides a part of the mat that is k times its own
size, k = (camera-to-mat distance) / (camera-to-spear distance). So a spear of height h
is painted with its tip at mat y = LINE_Y_MM - k * (h - 80) and its stem 9 * k mm wide,
running down past the mat's bottom edge.

What a real camera will not share (see the report in mat_detection's tests): the spear is
a flat, evenly lit shape with no perspective of its own; blur is one Gaussian over the
whole frame; noise is white and Gaussian; the printed colours are exact sRGB values; the
mat is perfectly flat; there is no lens distortion and no auto-exposure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from me320_sensing import mat

FRAME_SIZE = (720, 1280)  # width, height: the camera rolled 90 degrees
SPEAR_DIAMETER_MM = 9.0
_CANVAS_PX_PER_MM = 8.0
_CANVAS_X_MM = (-34.0, 114.0)  # world canvas extent, mat mm (covers the whole frame)
_CANVAS_Y_MM = (-56.0, 196.0)

# Mat outline corners (TL, TR, BR, BL) in the frame: about 5.6 px per mat mm, turned
# under one degree, with a slight keystone, as a hand-mounted mat would be.
_OUTLINE_PX = np.array([[138.0, 255.0], [590.0, 248.0], [596.0, 925.0], [146.0, 930.0]])

# Spear colours (BGR). Near the mat's printed boxes but deliberately not equal to them:
# real PLA does not match printed ink.
SPEAR_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "black": (30, 28, 28),
    "white": (236, 240, 242),
    "yellow": (70, 200, 238),
    "green": (80, 140, 50),
    "blue": (190, 100, 40),
    "pink": (160, 120, 235),
    "dark-grey": (71, 71, 71),  # midway between black PLA and the zone's grey
}
_BACKGROUND_BGR = (86, 104, 62)  # the green cutting mat seen behind the robot

# Tip profile, spear mm below the tip -> full width in spear mm: a 3 mm nub, a cone,
# then two ribs up to the 9 mm stem (measured roughly from photos of the spears).
_TIP_PROFILE_MM = (
    (0.0, 3.0),
    (2.0, 3.0),
    (7.0, 7.0),
    (8.0, 8.0),
    (10.0, 8.0),
    (11.0, 9.0),
)


@dataclass(frozen=True)
class Truth:
    """Ground truth of a simulated scene."""

    homography: np.ndarray  # mat mm -> frame px
    height_mm: float | None  # None: no spear
    magnification: float
    x_mm: float  # spear centre, mat mm
    tip_y_mm: float | None  # mat mm


def true_homography() -> np.ndarray:
    """mat mm -> frame px of the simulated camera."""
    w, h = mat.OUTLINE_MM
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    return cv2.getPerspectiveTransform(src.astype(np.float32), _OUTLINE_PX.astype(np.float32))


def tip_y_mm(height_mm: float, magnification: float) -> float:
    return mat.LINE_Y_MM - magnification * (height_mm - mat.REFERENCE_HEIGHT_MM)


def _canvas_xy(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Canvas coordinates of a point in mat mm. Pixel centres are at whole numbers, so
    the canvas pixel with index i covers mat mm i / ppm .. (i + 1) / ppm past the origin."""
    return (
        (x_mm - _CANVAS_X_MM[0]) * _CANVAS_PX_PER_MM - 0.5,
        (y_mm - _CANVAS_Y_MM[0]) * _CANVAS_PX_PER_MM - 0.5,
    )


def _fill(canvas: np.ndarray, points_mm, colour) -> None:
    """Anti-aliased polygon given in mat mm (sub-pixel accurate)."""
    shift = 6
    pts = np.array([_canvas_xy(x, y) for x, y in points_mm], np.float64)
    cv2.fillPoly(
        canvas, [np.round(pts * (1 << shift)).astype(np.int32)], colour, cv2.LINE_AA, shift
    )


def _coverage(shape, points_mm) -> tuple[np.ndarray, slice, slice]:
    """Exact area coverage (0..1) of a polygon given in mat mm, for its bounding box.

    OpenCV's anti-aliased fill grows a shape by about half a pixel, which would bias the
    very edges the tests measure; so the polygon is filled at 4x and averaged down.
    """
    n = 4
    pts = np.array([_canvas_xy(x, y) for x, y in points_mm], np.float64)
    x0, y0 = np.maximum(np.floor(pts.min(axis=0)).astype(int) - 1, 0)
    x1 = min(int(math.ceil(pts[:, 0].max())) + 1, shape[1])
    y1 = min(int(math.ceil(pts[:, 1].max())) + 1, shape[0])
    big = np.zeros(((y1 - y0) * n, (x1 - x0) * n), np.uint8)
    shift = 6
    # Pixel centres sit at integer coordinates: sample k of a pixel is at (k + 0.5)/n - 0.5.
    local = (pts - (x0, y0) + 0.5) * n - 0.5
    cv2.fillPoly(big, [np.round(local * (1 << shift)).astype(np.int32)], 255, cv2.LINE_8, shift)
    alpha = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return alpha.astype(np.float32) / 255.0, slice(y0, y1), slice(x0, x1)


def _paint(canvas: np.ndarray, points_mm, colour) -> None:
    """Paint a polygon (mat mm) with exact edge coverage."""
    alpha, rows, cols = _coverage(canvas.shape, points_mm)
    region = canvas[rows, cols].astype(np.float32)
    region += alpha[..., None] * (np.asarray(colour, np.float32) - region)
    canvas[rows, cols] = np.round(region).astype(np.uint8)


def _rect(canvas: np.ndarray, x0, y0, x1, y1, colour) -> None:
    _fill(canvas, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], colour)


def _spear_outline_mm(x_mm: float, tip_y: float, k: float, width_scale: float) -> list:
    """Spear silhouette on the mat plane, from the tip down past the canvas bottom."""
    left, right = [], []
    for below, width in _TIP_PROFILE_MM:
        half = 0.5 * width * k * width_scale
        y = tip_y + below * k
        left.append((x_mm - half, y))
        right.append((x_mm + half, y))
    half = 0.5 * SPEAR_DIAMETER_MM * k * width_scale
    bottom = _CANVAS_Y_MM[1]
    return left + [(x_mm - half, bottom), (x_mm + half, bottom)] + right[::-1]


@lru_cache(maxsize=8)
def _static_canvas(
    clutter: bool, hide_markers: tuple[int, ...], cover_black_box: bool, show_mat: bool = True
) -> np.ndarray:
    """The world without a spear: surroundings, then the mat on top (`show_mat=False`:
    the surroundings alone, as when the mat is not in the picture)."""
    ppm = _CANVAS_PX_PER_MM
    width = int(round((_CANVAS_X_MM[1] - _CANVAS_X_MM[0]) * ppm))
    height = int(round((_CANVAS_Y_MM[1] - _CANVAS_Y_MM[0]) * ppm))
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, np.uint8)
    if clutter:
        _paint_clutter(canvas)
    if not show_mat:
        return canvas
    sheet = mat.render_mat(ppm)
    x0, y0 = (int(round(v + 0.5)) for v in _canvas_xy(0.0, 0.0))  # index of the first pixel
    canvas[y0 : y0 + sheet.shape[0], x0 : x0 + sheet.shape[1]] = sheet
    q = mat.MARKER_QUIET_MM
    for marker_id in hide_markers:  # e.g. a finger or tape over the marker
        mx, my = mat.MARKERS_MM[marker_id]
        s = mat.MARKER_SIZE_MM
        _rect(canvas, mx - q, my - q, mx + s + q, my + s + q, (150, 170, 215))
    if cover_black_box:
        bx0, by0, bx1, by1 = mat.CHIP_BOXES_MM[0]
        _rect(canvas, bx0 - 1, by0 - 1, bx1 + 1, by1 + 1, (150, 170, 215))
    return canvas


def _paint_clutter(canvas: np.ndarray) -> None:
    """Things a lab background has: bright and dark areas, coloured objects, a
    skin-coloured blob, a spear-shaped bar and a marker from another board. All of it
    lies outside the mat (the mat is pasted over the canvas afterwards)."""
    rng = np.random.default_rng(320)
    (x_lo, x_hi), (y_lo, y_hi) = _CANVAS_X_MM, _CANVAS_Y_MM
    _rect(canvas, x_lo, y_lo, x_hi, -20.0, (245, 248, 250))  # ceiling lights: clipped white
    _rect(canvas, 96.0, -20.0, x_hi, 60.0, (14, 12, 12))  # a dark doorway
    for _ in range(40):
        cx, cy = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
        w, h = rng.uniform(4, 30, size=2)
        colour = tuple(int(v) for v in rng.integers(0, 256, size=3))
        _rect(canvas, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, colour)
    centre = tuple(int(round(v)) for v in _canvas_xy(-14.0, 20.0))
    axes = (int(16 * _CANVAS_PX_PER_MM), int(26 * _CANVAS_PX_PER_MM))
    cv2.ellipse(canvas, centre, axes, 0, 0, 360, (150, 170, 215), -1, cv2.LINE_AA)  # a face
    # A black, spear-wide bar standing right beside the mat, and one below it.
    _rect(canvas, -16.0, 30.0, -7.0, y_hi, (25, 25, 25))
    _rect(canvas, 92.0, 70.0, 101.0, y_hi, (25, 25, 25))
    _rect(canvas, 10.0, 150.0, 19.0, y_hi, (30, 30, 30))
    # A marker of the old v2 board (ID 12), on white paper.
    _rect(canvas, -30.0, 96.0, -4.0, 122.0, (255, 255, 255))
    marker = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 12, 16 * 8
    )
    x0, y0 = (int(round(v + 0.5)) for v in _canvas_xy(-25.0, 101.0))
    canvas[y0 : y0 + marker.shape[0], x0 : x0 + marker.shape[1]] = marker[..., None]


def _colour(colour) -> tuple[int, int, int]:
    if isinstance(colour, str):
        return SPEAR_COLOURS_BGR[colour]
    return tuple(int(v) for v in colour)


def render_clean(
    height_mm: float | None = 85.0,
    colour="black",
    x_mm: float = 40.0,
    magnification: float = 1.25,
    *,
    clutter: bool = True,
    blur_px: float = 1.0,
    brightness: float = 1.0,
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0),  # B, G, R gains
    gradient: float = 0.0,  # brightness change from the left to the right edge
    shadow: bool = False,
    glare: bool = False,
    hide_markers: tuple[int, ...] = (),
    cover_black_box: bool = False,
    width_scale: float = 1.0,
    size: tuple[int, int] = FRAME_SIZE,
    show_mat: bool = True,
) -> np.ndarray:
    """One noise-free frame as float32 BGR (0..255, not yet clipped). `height_mm=None`
    leaves the mat empty; `show_mat=False` leaves the mat out of the picture."""
    canvas = _static_canvas(clutter, tuple(sorted(hide_markers)), cover_black_box, show_mat).copy()
    if height_mm is not None:
        k = magnification
        outline = _spear_outline_mm(x_mm, tip_y_mm(height_mm, k), k, width_scale)
        if shadow:  # the spear's soft shadow on the mat, up and to the right of it
            shade = np.zeros(canvas.shape[:2], np.float32)
            offset = 0.7 * SPEAR_DIAMETER_MM * k
            alpha, rows, cols = _coverage(
                canvas.shape, [(x + offset, y - 1.5 * k) for x, y in outline]
            )
            shade[rows, cols] = alpha
            x0, y0 = (int(round(v + 0.5)) for v in _canvas_xy(0.0, 0.0))
            x1, y1 = (int(round(v + 0.5)) for v in _canvas_xy(*mat.OUTLINE_MM))
            on_mat = np.zeros_like(shade)
            on_mat[y0:y1, x0:x1] = 1.0  # a shadow falls on the mat, not on the far wall
            shade = cv2.GaussianBlur(shade * on_mat, (0, 0), 1.0 * _CANVAS_PX_PER_MM)
            canvas = (canvas * (1.0 - 0.25 * shade[..., None])).astype(np.uint8)
        _paint(canvas, outline, _colour(colour))
        if glare:  # specular stripe down the stem
            stripe_x = x_mm - 0.18 * SPEAR_DIAMETER_MM * k
            half = 0.06 * SPEAR_DIAMETER_MM * k
            top = tip_y_mm(height_mm, k) + 12.0 * k
            _rect(canvas, stripe_x - half, top, stripe_x + half, _CANVAS_Y_MM[1], (235, 235, 235))
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.6)  # limits aliasing in the down-scaling warp
    ppm = _CANVAS_PX_PER_MM
    canvas_to_mat = np.array(  # inverse of _canvas_xy
        [
            [1 / ppm, 0, _CANVAS_X_MM[0] + 0.5 / ppm],
            [0, 1 / ppm, _CANVAS_Y_MM[0] + 0.5 / ppm],
            [0, 0, 1.0],
        ]
    )
    frame = cv2.warpPerspective(
        canvas,
        true_homography() @ canvas_to_mat,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_BACKGROUND_BGR,
    ).astype(np.float32)
    if blur_px > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur_px)
    frame *= brightness * np.asarray(white_balance, np.float32)
    if gradient:
        ramp = np.linspace(1.0 - gradient / 2, 1.0 + gradient / 2, size[0], dtype=np.float32)
        frame *= ramp[None, :, None]
    return frame


def add_noise(clean: np.ndarray, noise_sigma: float, seed: int) -> np.ndarray:
    """Sensor noise (deterministic for a seed), then 8-bit clipping."""
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        clean = clean + rng.normal(0.0, noise_sigma, clean.shape).astype(np.float32)
    return np.clip(np.round(clean), 0, 255).astype(np.uint8)


def render_scene(
    height_mm: float | None = 85.0,
    colour="black",
    x_mm: float = 40.0,
    magnification: float = 1.25,
    *,
    noise_sigma: float = 2.0,
    seed: int = 0,
    **options,
) -> np.ndarray:
    """One SIMULATED BGR camera frame. See `render_clean` for the options."""
    clean = render_clean(height_mm, colour, x_mm, magnification, **options)
    return add_noise(clean, noise_sigma, seed)


def render_burst(
    n: int = 5,
    height_mm: float | None = 85.0,
    colour="black",
    x_mm: float = 40.0,
    magnification: float = 1.25,
    *,
    noise_sigma: float = 2.0,
    seed: int = 0,
    x_step_mm: float = 0.0,  # the spear moves this far (mat mm) between frames
    **options,
) -> list[np.ndarray]:
    """A burst: the same scene with fresh noise in every frame."""
    if x_step_mm:
        return [
            render_scene(
                height_mm,
                colour,
                x_mm + i * x_step_mm,
                magnification,
                noise_sigma=noise_sigma,
                seed=seed + i,
                **options,
            )
            for i in range(n)
        ]
    clean = render_clean(height_mm, colour, x_mm, magnification, **options)
    return [add_noise(clean, noise_sigma, seed + i) for i in range(n)]


def truth(height_mm: float | None = 85.0, x_mm: float = 40.0, magnification: float = 1.25) -> Truth:
    tip = None if height_mm is None else tip_y_mm(height_mm, magnification)
    return Truth(true_homography(), height_mm, magnification, x_mm, tip)


# ------------------------------------------------------------ demo scenes

# Demo mode's scene picker (and the GUI tests' camera): name -> render_clean options.
# Each is the mat in the cluttered frame; "no-mat" is the clutter alone.
DEMO_SCENES: dict[str, dict] = {
    "black-82.5": {"height_mm": 82.5, "colour": "black"},
    "black-80": {"height_mm": 80.0, "colour": "black"},
    "black-77.5": {"height_mm": 77.5, "colour": "black"},
    "black-100": {"height_mm": 100.0, "colour": "black"},
    "black-60": {"height_mm": 60.0, "colour": "black"},
    "yellow-90": {"height_mm": 90.0, "colour": "yellow"},
    "white-90": {"height_mm": 90.0, "colour": "white"},
    "green-90": {"height_mm": 90.0, "colour": "green"},
    "blue-90": {"height_mm": 90.0, "colour": "blue"},
    "pink-90": {"height_mm": 90.0, "colour": "pink"},
    "black-90-box-hidden": {"height_mm": 90.0, "colour": "black", "cover_black_box": True},
    "empty-mat": {"height_mm": None},
    "no-mat": {"height_mm": None, "show_mat": False},
}
DEMO_DEFAULT_SCENE = "black-82.5"
_DEMO_NOISE_FRAMES = 6  # distinct noisy frames per scene, shown in turn


def stamp_simulated(frame: np.ndarray, text: str = "SIMULATED") -> np.ndarray:
    """Write `text` across the bottom of `frame` (in place), below the mat, so a saved
    demo picture can never be taken for a real one."""
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 40), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.putText(
        frame, text, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 255), 2, cv2.LINE_AA
    )
    return frame


@lru_cache(maxsize=4)
def _demo_frames(scene: str) -> tuple[np.ndarray, ...]:
    clean = render_clean(**DEMO_SCENES[scene])
    frames = tuple(add_noise(clean, 2.0, seed) for seed in range(_DEMO_NOISE_FRAMES))
    for frame in frames:
        stamp_simulated(frame, f"SIMULATED: {scene}")
        frame.setflags(write=False)
    return frames


def demo_frame(scene: str, index: int = 0) -> np.ndarray:
    """Frame `index` of a demo scene: the same picture with a little fresh noise in
    each frame, stamped SIMULATED."""
    frames = _demo_frames(scene)
    return frames[index % len(frames)].copy()
