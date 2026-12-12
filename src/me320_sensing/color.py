"""Colour statistics and EXPERIMENTAL black / non-black classification.

The spear is compared with the black-PLA swatch sampled at calibration time.

Lab is used because L* separates lightness (affected by exposure and glare) from
the a*/b* colour axes, and OpenCV's 8-bit Lab is rescaled here to standard units:
L* 0-100, a*/b* centred on 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from me320_sensing.config import ColorSettings
from me320_sensing.models import ColorClass, ColorEstimate


@dataclass(frozen=True)
class PatchStats:
    pixels: int
    median_bgr: tuple[float, float, float]
    lab_median: tuple[float, float, float]  # L* 0-100, a*, b* ~ -128..127
    lightness_std: float
    chroma_median: float  # sqrt(a*^2 + b*^2): 0 = neutral grey/black
    saturated_fraction: float  # any channel >= 250 (glare / clipping)
    dark_clipped_fraction: float  # all channels <= 5 (underexposed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PatchStats:
        return cls(
            pixels=int(d["pixels"]),
            median_bgr=tuple(d["median_bgr"]),
            lab_median=tuple(d["lab_median"]),
            lightness_std=float(d["lightness_std"]),
            chroma_median=float(d["chroma_median"]),
            saturated_fraction=float(d["saturated_fraction"]),
            dark_clipped_fraction=float(d["dark_clipped_fraction"]),
        )


def lab_pixels(bgr_pixels: np.ndarray) -> np.ndarray:
    """(N, 3) BGR uint8 -> (N, 3) float Lab in standard units."""
    lab = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lab = lab.astype(np.float32)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0
    return lab


def patch_stats(bgr_pixels: np.ndarray) -> PatchStats:
    """Robust statistics of a set of BGR pixels, shape (..., 3)."""
    px = np.asarray(bgr_pixels, np.uint8).reshape(-1, 3)
    if len(px) == 0:
        raise ValueError("no pixels to sample")
    lab = lab_pixels(px)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    return PatchStats(
        pixels=len(px),
        median_bgr=tuple(float(v) for v in np.median(px, axis=0)),
        lab_median=tuple(float(v) for v in np.median(lab, axis=0)),
        lightness_std=float(np.std(lab[:, 0])),
        chroma_median=float(np.median(chroma)),
        saturated_fraction=float(np.mean(px.max(axis=1) >= 250)),
        dark_clipped_fraction=float(np.mean(px.max(axis=1) <= 5)),
    )


def spear_color_stats(bgr_pixels: np.ndarray, settings: ColorSettings) -> PatchStats | None:
    """Stats of interior stem pixels after dropping specular highlights and clipped
    pixels (the brightest tail). None if too few pixels remain."""
    px = np.asarray(bgr_pixels, np.uint8).reshape(-1, 3)
    px = px[px.max(axis=1) < 250]
    if len(px) < settings.min_sample_pixels:
        return None
    lightness = lab_pixels(px)[:, 0]
    px = px[lightness <= np.percentile(lightness, settings.glare_keep_percentile)]
    if len(px) < settings.min_sample_pixels:
        return None
    return patch_stats(px)


# sRGB decoding table: 8-bit value -> linear light 0..1.
_LINEAR_LUT = np.array(
    [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in np.arange(256) / 255.0],
    np.float32,
)


def srgb_to_linear(bgr: np.ndarray) -> np.ndarray:
    """8-bit sRGB (any shape) -> float32 linear light 0..1."""
    return _LINEAR_LUT[np.asarray(bgr, np.uint8)]


def linear_to_srgb8(linear: np.ndarray) -> np.ndarray:
    """Linear light 0..1 (any shape) -> 8-bit sRGB, clipped."""
    v = np.clip(np.asarray(linear, np.float32), 0.0, 1.0)
    s = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return np.clip(np.round(255.0 * s), 0, 255).astype(np.uint8)


def white_balanced_lab(bgr_pixels: np.ndarray, grey_linear_bgr) -> np.ndarray:
    """(N, 3) BGR -> Lab after scaling each channel so that `grey_linear_bgr` (a surface
    known to be neutral, in linear light) comes out neutral. Removes a camera colour cast."""
    px = np.asarray(bgr_pixels, np.uint8).reshape(-1, 3)
    grey = np.asarray(grey_linear_bgr, np.float32).reshape(3)
    if not np.all(np.isfinite(grey)) or grey.min() <= 0:
        return lab_pixels(px)
    gains = grey.mean() / grey
    return lab_pixels(linear_to_srgb8(srgb_to_linear(px) * gains))


def diffuse_selection(
    lightness: np.ndarray, start_percentile: float = 10.0, step: float = 6.0
) -> np.ndarray:
    """Boolean mask of the values that belong to a surface's diffuse (glare-free) part.

    Glare only ever brightens and is often most of a glossy black surface, so the median
    is no good. Start at a low percentile and keep what lies within `step` L* above the
    running median of what was kept; two rounds let a uniform patch settle on its
    median while a bright stripe or glare patch, of any size, is left out.
    """
    values = np.asarray(lightness, np.float64).ravel()
    level = float(np.percentile(values, start_percentile))
    keep = values <= level + step
    for _ in range(3):
        level = float(np.median(values[keep]))
        keep = values <= level + step
    return keep


def diffuse_patch_stats(
    bgr_pixels: np.ndarray,
    settings: ColorSettings,
    grey_linear_bgr=None,
    lightness_groups: np.ndarray | None = None,
) -> PatchStats | None:
    """Colour of a surface's diffuse part, glare left out, cast removed.

    lab_median holds the diffuse L* (see diffuse_selection) and the median a*, b* of
    the kept pixels; chroma_median is the chroma OF that median a*, b* (noise does not
    inflate it). With `lightness_groups` (an integer per pixel, e.g. the position across
    a cylinder), the selection is made on the groups' median L*, so a stripe of glare is
    dropped whole. None if fewer than settings.min_sample_pixels pixels are usable.
    """
    px = np.asarray(bgr_pixels, np.uint8).reshape(-1, 3)
    if len(px) < settings.min_sample_pixels:
        return None
    saturated = px.max(axis=1) >= 250
    groups = None if lightness_groups is None else np.asarray(lightness_groups).ravel()
    if (~saturated).sum() >= settings.min_sample_pixels:
        px = px[~saturated]
        groups = None if groups is None else groups[~saturated]
    lab = lab_pixels(px) if grey_linear_bgr is None else white_balanced_lab(px, grey_linear_bgr)
    start, step = settings.mat_dark_start_percentile, settings.mat_glare_step_l
    if groups is None:
        keep = diffuse_selection(lab[:, 0], start, step)
    else:
        ids = np.unique(groups)
        group_l = np.array([np.median(lab[groups == g, 0]) for g in ids])
        kept_ids = ids[diffuse_selection(group_l, start, step)]
        keep = np.isin(groups, kept_ids)
    if keep.sum() < max(settings.min_sample_pixels // 2, 1):
        return None
    sel = lab[keep]
    a, b = float(np.median(sel[:, 1])), float(np.median(sel[:, 2]))
    return PatchStats(
        pixels=int(keep.sum()),
        median_bgr=tuple(float(v) for v in np.median(px[keep], axis=0)),
        lab_median=(float(np.median(sel[:, 0])), a, b),
        lightness_std=float(np.std(sel[:, 0])),
        chroma_median=float(np.hypot(a, b)),
        saturated_fraction=float(np.mean(saturated)),
        dark_clipped_fraction=float(np.mean(px.max(axis=1) <= 5)),
    )


def classify_frame(
    spear: PatchStats | None, swatch: PatchStats | None, settings: ColorSettings
) -> tuple[ColorClass, float, str]:
    """Classify one frame's stem sample. Returns (class, confidence 0..1, reason).

    Between the BLACK and NON_BLACK limits there is a deliberate gap -> UNKNOWN.
    """
    if swatch is None:
        return ColorClass.UNKNOWN, 0.0, "no black-PLA swatch in calibration"
    if spear is None:
        return ColorClass.UNKNOWN, 0.0, "too few clean stem pixels"
    s = settings
    d_l = spear.lab_median[0] - swatch.lab_median[0]
    chroma = spear.chroma_median
    if d_l <= s.black_max_delta_l and chroma <= s.black_max_chroma:
        margin = min(
            (s.black_max_delta_l - d_l) / s.black_max_delta_l,
            (s.black_max_chroma - chroma) / s.black_max_chroma,
        )
        return ColorClass.BLACK, 0.6 + 0.4 * min(margin, 1.0), f"dL* {d_l:+.1f}, C* {chroma:.1f}"
    if d_l >= s.nonblack_min_delta_l or chroma >= s.nonblack_min_chroma:
        margin = max(
            (d_l - s.nonblack_min_delta_l) / s.nonblack_min_delta_l,
            (chroma - s.nonblack_min_chroma) / s.nonblack_min_chroma,
        )
        conf = 0.6 + 0.4 * min(margin, 1.0)
        return ColorClass.NON_BLACK, conf, f"dL* {d_l:+.1f}, C* {chroma:.1f}"
    return ColorClass.UNKNOWN, 0.0, f"between limits (dL* {d_l:+.1f}, C* {chroma:.1f})"


def classify_burst(
    per_frame: list[tuple[ColorClass, float, str]],
) -> ColorEstimate:
    """Majority vote; needs >= 2/3 agreement, otherwise UNKNOWN."""
    if not per_frame:
        return ColorEstimate(ColorClass.UNKNOWN, 0.0, ("no frames",))
    labels = [c for c, _, _ in per_frame]
    best = max(set(labels), key=labels.count)
    agreement = labels.count(best) / len(labels)
    if best is ColorClass.UNKNOWN or agreement < 2 / 3:
        reasons = sorted({r for _, _, r in per_frame})
        return ColorEstimate(ColorClass.UNKNOWN, 0.0, tuple(reasons[:3]))
    conf = float(np.median([p for c, p, _ in per_frame if c is best])) * agreement
    warnings = () if agreement == 1 else (f"colour agreement {agreement:.0%} across frames",)
    return ColorEstimate(best, conf, warnings)
