"""SIMULATED camera frames of the calibration mat with a spear standing in front of it.

For tests and demo mode only. Everything is painted on one flat "world" canvas in mat
millimetres (the mat's own coordinates, extended past its edges) and then warped into a
portrait camera frame with a fixed, mildly tilted homography.

A spear nearer the camera than the mat hides a part of the mat that is k times its own
size, k = (camera-to-mat distance) / (camera-to-spear distance). So a spear of height h
is painted with its tip at mat y = LINE_Y_MM - k * (h - 80) and its stem 9 * k mm wide,
running down past the mat's bottom edge.

Optics act on light, so warping and blur happen in LINEAR light (`linear_light=True`, the
default); the older sRGB-space blur is kept as `linear_light=False`.

Options beyond the plain scene (all off by default): a shaded cylinder with a specular
stripe, a separate blur for the spear (nearer the camera than the mat), a shadow of any
darkness, offset and softness (also above the tip), printed-ink realism (a lighter printed
black, another grey), exposure gain and colour cast in linear light, a leaning spear and a
mat turned against the vertical.

What a real camera will still not share: noise is white and Gaussian; the mat is
perfectly flat; there is no lens distortion; the spear has no perspective of its own.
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


def _spear_outline_mm(
    x_mm: float, tip_y: float, k: float, width_scale: float, base_y: float | None = None
) -> list:
    """Spear silhouette on the mat plane, from the tip down past the canvas bottom (or
    down to mat y `base_y`)."""
    left, right = [], []
    for below, width in _TIP_PROFILE_MM:
        half = 0.5 * width * k * width_scale
        y = tip_y + below * k
        left.append((x_mm - half, y))
        right.append((x_mm + half, y))
    half = 0.5 * SPEAR_DIAMETER_MM * k * width_scale
    bottom = _CANVAS_Y_MM[1] if base_y is None else base_y
    return left + [(x_mm - half, bottom), (x_mm + half, bottom)] + right[::-1]


@lru_cache(maxsize=16)
def _static_canvas(
    clutter: bool,
    hide_markers: tuple[int, ...],
    cover_black_box: bool,
    printed_black_l: float | None = None,
    zone_grey_l: float | None = None,
    mat_rotation_deg: float = 0.0,
    black_chip_glare: float = 0.0,
    show_mat: bool = True,
) -> np.ndarray:
    """The world without a spear: surroundings, then the mat on top (turned by
    `mat_rotation_deg` about the middle of its 80 mm line). `show_mat=False`: the
    surroundings alone, as when the mat is not in the picture."""
    ppm = _CANVAS_PX_PER_MM
    width = int(round((_CANVAS_X_MM[1] - _CANVAS_X_MM[0]) * ppm))
    height = int(round((_CANVAS_Y_MM[1] - _CANVAS_Y_MM[0]) * ppm))
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, np.uint8)
    if clutter:
        _paint_clutter(canvas)
    if not show_mat:
        return canvas
    sheet = _printed(mat.render_mat(ppm), printed_black_l, zone_grey_l)
    if black_chip_glare > 0:  # a glossy black PLA chip over the black box, glare on top
        x0, y0, x1, y1 = mat.CHIP_BOXES_MM[0]
        sheet[
            int(round((y0 - 0.5) * ppm)) : int(round((y1 + 0.5) * ppm)),
            int(round((x0 - 0.5) * ppm)) : int(round((x1 + 0.5) * ppm)),
        ] = 28
        glare_y1 = y0 + (y1 - y0) * black_chip_glare
        sheet[
            int(round(y0 * ppm)) : int(round(glare_y1 * ppm)),
            int(round((x0 + 1) * ppm)) : int(round((x1 - 1) * ppm)),
        ] = 205
    x0, y0 = (int(round(v + 0.5)) for v in _canvas_xy(0.0, 0.0))  # index of the first pixel
    if mat_rotation_deg:
        placed = np.zeros_like(canvas)
        placed[y0 : y0 + sheet.shape[0], x0 : x0 + sheet.shape[1]] = sheet
        inside = np.zeros(canvas.shape[:2], np.uint8)
        inside[y0 : y0 + sheet.shape[0], x0 : x0 + sheet.shape[1]] = 255
        turn = _canvas_rotation(mat_rotation_deg)
        size = (canvas.shape[1], canvas.shape[0])
        placed = cv2.warpAffine(placed, turn, size, flags=cv2.INTER_LINEAR)
        inside = cv2.warpAffine(inside, turn, size, flags=cv2.INTER_LINEAR)[..., None] / 255.0
        canvas = np.round(placed + (1 - inside) * canvas).astype(np.uint8)
    else:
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


def _lab_to_bgr(lightness: float, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    lab = np.array([[[lightness, a, b]]], np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)[0, 0] * 255.0, 0, 255)


def _printed(sheet: np.ndarray, black_l: float | None, grey_l: float | None) -> np.ndarray:
    """Printer realism: black ink lighter than ideal (markers, line, black box) and a zone
    grey of another lightness. None keeps the exact values."""
    if black_l is None and grey_l is None:
        return sheet
    out = sheet.astype(np.float32)
    ppm = _CANVAS_PX_PER_MM
    if black_l is not None:
        ink = _lab_to_bgr(black_l)
        t = out.mean(axis=2, keepdims=True) / 255.0
        neutral = (np.ptp(out, axis=2) < 6)[..., None]  # black/white/grey, not the colour boxes
        out = np.where(neutral, ink + (255.0 - ink) * t, out)
        x0, y0, x1, y1 = mat.CHIP_BOXES_MM[0]
        i = mat.CHIP_OUTLINE_MM
        out[
            int(round((y0 + i) * ppm)) : int(round((y1 - i) * ppm)),
            int(round((x0 + i) * ppm)) : int(round((x1 - i) * ppm)),
        ] = ink
    zx0, zy0, zx1, zy1 = mat.SPEAR_ZONE_MM
    grey = (
        _lab_to_bgr(grey_l) if grey_l is not None else np.full(3, mat.SPEAR_ZONE_GREY, np.float32)
    )
    out[
        int(round(zy0 * ppm)) : int(round(zy1 * ppm)), int(round(zx0 * ppm)) : int(round(zx1 * ppm))
    ] = grey
    return np.round(out).astype(np.uint8)


def _canvas_rotation(degrees: float) -> np.ndarray:
    """2x3 canvas-pixel transform turning the world by `degrees` about the middle of the
    mat's 80 mm line (positive = clockwise on screen, y down)."""
    cx, cy = _canvas_xy(40.0, mat.LINE_Y_MM)
    return cv2.getRotationMatrix2D((cx, cy), -degrees, 1.0)


def _turn_mm(points, degrees: float, pivot: tuple[float, float]) -> list[tuple[float, float]]:
    if not degrees:
        return list(points)
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    px, py = pivot
    return [(px + c * (x - px) - s * (y - py), py + s * (x - px) + c * (y - py)) for x, y in points]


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


def _to_linear(bgr: np.ndarray) -> np.ndarray:
    v = np.asarray(bgr, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light -> sRGB 0..255 float; values above 1 stay above 255 (clipped later)."""
    v = np.maximum(linear, 0.0)
    return (
        255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    ).astype(np.float32)


def _shaded_colour(
    colour, axis_point, axis_angle_deg, tip_y, k, width_scale, shape, shading, specular, light
) -> np.ndarray:
    """Per-pixel LINEAR colour of a lit spear on the canvas: Lambert shading across it
    and a specular stripe (strength, Phong exponent), each relative to the local width
    (so the nub has its own, narrower stripe). Face-on it has the given colour."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    x_mm = (cols + 0.5) / _CANVAS_PX_PER_MM + _CANVAS_X_MM[0]
    y_mm = (rows + 0.5) / _CANVAS_PX_PER_MM + _CANVAS_Y_MM[0]
    a = math.radians(axis_angle_deg)
    # Across and along the axis (it runs up from the base point, turned by a).
    across = (x_mm - axis_point[0]) * math.cos(a) + (y_mm - axis_point[1]) * math.sin(a)
    along = -(x_mm - axis_point[0]) * math.sin(a) + (y_mm - axis_point[1]) * math.cos(a)
    below = (along - (tip_y - axis_point[1])) / k  # spear mm below the tip
    depths = [d for d, _ in _TIP_PROFILE_MM]
    widths = [w for _, w in _TIP_PROFILE_MM]
    half = 0.5 * k * width_scale * np.interp(below, depths, widths, left=widths[0], right=9.0)
    u = np.clip(across / half, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))
    to_light = np.asarray(light, np.float64)
    to_light = to_light / np.linalg.norm(to_light)
    albedo = _to_linear(np.asarray(colour, np.float32))
    shade = np.ones_like(u)
    if shading:
        amb, kd = 0.35, 0.65
        shade = (amb + kd * np.clip(u * to_light[0] + nz * to_light[2], 0, None)) / (
            amb + kd * max(to_light[2], 0.0)
        )
    out = albedo[None, None, :] * shade[..., None]
    if specular:
        strength, power = specular
        h = to_light + np.array([0.0, 0.0, 1.0])
        h /= np.linalg.norm(h)
        out = out + (strength * np.clip(u * h[0] + nz * h[2], 0, None) ** power)[..., None]
    return out.astype(np.float32)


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
    linear_light: bool = True,
    blur_spear_px: float | None = None,
    shading: bool = False,
    specular: tuple[float, float] | None = None,
    light: tuple[float, float, float] = (0.3, -0.6, 0.75),
    shadow_darkness: float | None = None,
    shadow_offset_mm: tuple[float, float] | None = None,
    shadow_softness_mm: float = 1.0,
    printed_black_l: float | None = None,
    zone_grey_l: float | None = None,
    exposure: float = 1.0,
    cast: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lean_deg: float = 0.0,
    mat_rotation_deg: float = 0.0,
    black_chip_glare: float = 0.0,
    spear_base_mm: float | None = None,
    show_mat: bool = True,
) -> np.ndarray:
    """One noise-free frame as float32 BGR (0..255, not yet clipped). `height_mm=None`
    leaves the mat empty; `show_mat=False` leaves the mat out of the picture.

    linear_light: warp and blur in linear light, as a lens does (False: in sRGB, as
    before). blur_spear_px: the spear's own blur (it is nearer the camera than the mat);
    None blurs everything with blur_px. shading / specular=(strength, exponent) / light
    (direction towards the light; x right, y down, z towards the camera): a lit
    cylinder instead of a flat shape. shadow_darkness (0..1) / shadow_offset_mm (on the
    mat; negative y = up, above the tip) / shadow_softness_mm: the spear's shadow on
    the mat (shadow=True alone keeps the old soft 25 % shadow up and to the right).
    printed_black_l / zone_grey_l: L* of the printed black and of the zone's grey.
    exposure / cast: gains in linear light (cast per B, G, R channel); brightness,
    white_balance and gradient act on the sRGB values, as before. lean_deg: the spear
    leans (positive = top to the right). mat_rotation_deg: the mat is turned against
    the vertical about the middle of its line (positive = clockwise on screen).
    black_chip_glare: a glossy black PLA chip covers the black box, this fraction of it
    (from the top) in glare. spear_base_mm: the spear ends at this mat y (None: it runs
    past the bottom of the picture).
    """
    canvas = _static_canvas(
        clutter,
        tuple(sorted(hide_markers)),
        cover_black_box,
        printed_black_l,
        zone_grey_l,
        float(mat_rotation_deg),
        float(black_chip_glare),
        show_mat,
    ).copy()
    layered = blur_spear_px is not None
    shaded = shading or specular is not None
    spear_alpha = spear_colour = None
    if height_mm is not None:
        k = magnification
        base = (x_mm, mat.OUTLINE_MM[1])
        outline = _turn_mm(
            _spear_outline_mm(x_mm, tip_y_mm(height_mm, k), k, width_scale, spear_base_mm),
            lean_deg,
            base,
        )
        darkness = shadow_darkness if shadow_darkness is not None else (0.25 if shadow else 0.0)
        if darkness > 0:  # the spear's shadow on the mat
            if shadow_offset_mm is None:  # up and to the right of it
                shadow_offset_mm = (0.7 * SPEAR_DIAMETER_MM * k, -1.5 * k)
            dx, dy = shadow_offset_mm
            shade = np.zeros(canvas.shape[:2], np.float32)
            alpha, rows, cols = _coverage(canvas.shape, [(x + dx, y + dy) for x, y in outline])
            shade[rows, cols] = alpha
            x0, y0 = (int(round(v + 0.5)) for v in _canvas_xy(0.0, 0.0))
            x1, y1 = (int(round(v + 0.5)) for v in _canvas_xy(*mat.OUTLINE_MM))
            on_mat = np.zeros_like(shade)
            on_mat[y0:y1, x0:x1] = 1.0  # a shadow falls on the mat, not on the far wall
            if shadow_softness_mm > 0:
                shade = cv2.GaussianBlur(
                    shade * on_mat, (0, 0), shadow_softness_mm * _CANVAS_PX_PER_MM
                )
            else:
                shade = shade * on_mat
            if linear_light:
                lin = _to_linear(canvas) * (1.0 - darkness * shade[..., None])
                canvas = np.clip(np.round(_to_srgb(lin)), 0, 255).astype(np.uint8)
            else:
                canvas = (canvas * (1.0 - darkness * shade[..., None])).astype(np.uint8)
        if layered or shaded:
            alpha, rows, cols = _coverage(canvas.shape, outline)
            spear_alpha = np.zeros(canvas.shape[:2], np.float32)
            spear_alpha[rows, cols] = alpha
            if shaded:
                spear_colour = _shaded_colour(
                    _colour(colour),
                    base,
                    lean_deg,
                    tip_y_mm(height_mm, k),
                    k,
                    width_scale,
                    canvas.shape[:2],
                    shading,
                    specular,
                    light,
                )
            else:
                spear_colour = np.broadcast_to(
                    _to_linear(np.asarray(_colour(colour), np.float32)), canvas.shape
                ).astype(np.float32)
            if not layered:  # paint it now, blur it with everything else
                lin = _to_linear(canvas)
                lin += spear_alpha[..., None] * (spear_colour - lin)
                canvas = np.clip(np.round(_to_srgb(lin)), 0, 255).astype(np.uint8)
                spear_alpha = None
        else:
            _paint(canvas, outline, _colour(colour))
        if glare:  # specular stripe down the stem
            stripe_x = x_mm - 0.18 * SPEAR_DIAMETER_MM * k
            half = 0.06 * SPEAR_DIAMETER_MM * k
            top = tip_y_mm(height_mm, k) + 12.0 * k
            _rect(canvas, stripe_x - half, top, stripe_x + half, _CANVAS_Y_MM[1], (235, 235, 235))
    ppm = _CANVAS_PX_PER_MM
    canvas_to_mat = np.array(  # inverse of _canvas_xy
        [
            [1 / ppm, 0, _CANVAS_X_MM[0] + 0.5 / ppm],
            [0, 1 / ppm, _CANVAS_Y_MM[0] + 0.5 / ppm],
            [0, 0, 1.0],
        ]
    )
    warp = true_homography() @ canvas_to_mat

    def to_frame(layer: np.ndarray, border) -> np.ndarray:
        layer = cv2.GaussianBlur(layer, (0, 0), 0.6)  # limits aliasing in the down-scaling warp
        return cv2.warpPerspective(
            layer,
            warp,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border,
        ).astype(np.float32)

    def blur(img: np.ndarray, sigma: float) -> np.ndarray:
        return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img

    if linear_light:
        bg = tuple(float(v) for v in _to_linear(np.asarray(_BACKGROUND_BGR, np.float32)))
        frame = blur(to_frame(_to_linear(canvas), bg), blur_px)
        if spear_alpha is not None:
            a = blur(to_frame(spear_alpha, 0.0), blur_spear_px)
            c = blur(
                to_frame(spear_colour * spear_alpha[..., None], (0.0, 0.0, 0.0)), blur_spear_px
            )
            frame = frame * (1.0 - a[..., None]) + c
        frame = frame * (exposure * np.asarray(cast, np.float32))
        frame = _to_srgb(frame)
    else:
        frame = blur(to_frame(canvas, _BACKGROUND_BGR), blur_px)
        if spear_alpha is not None:
            a = blur(to_frame(spear_alpha, 0.0), blur_spear_px)
            c8 = _to_srgb(spear_colour)
            c = blur(to_frame(c8 * spear_alpha[..., None], (0.0, 0.0, 0.0)), blur_spear_px)
            frame = frame * (1.0 - a[..., None]) + c
        frame = frame * (exposure * np.asarray(cast, np.float32))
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
