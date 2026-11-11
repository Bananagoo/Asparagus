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
