"""Colour statistics for the black-PLA reference swatch (spear classification: later).

Lab is used because L* separates lightness (affected by exposure and glare) from
the a*/b* colour axes, and OpenCV's 8-bit Lab is rescaled here to standard units:
L* 0-100, a*/b* centred on 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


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
