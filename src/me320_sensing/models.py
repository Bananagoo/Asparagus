"""Small typed result models shared by detection, decision, UI and serial code."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ColorClass(StrEnum):
    BLACK = "BLACK"
    NON_BLACK = "NON_BLACK"
    UNKNOWN = "UNKNOWN"


class Decision(StrEnum):
    """Classification outcome. ELIGIBLE is *not* a harvest command."""

    ELIGIBLE = "ELIGIBLE"
    REJECT = "REJECT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class HeightEstimate:
    """Spear height above the base junction, from a multi-frame burst."""

    height_mm: float
    uncertainty_mm: float  # conservative half-width, not a standard deviation
    confidence: float  # 0..1 segmentation/geometry quality
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColorEstimate:
    color: ColorClass
    confidence: float  # 0..1
    warnings: tuple[str, ...] = ()
    # Nearest colour reference on the calibration mat ("yellow", ...). For display only:
    # it never changes `color`. None when there are no named references.
    name: str | None = None


@dataclass(frozen=True)
class DecisionResult:
    decision: Decision
    reasons: tuple[str, ...]
    height_mm: float | None = None
    uncertainty_mm: float | None = None
    color: ColorClass = ColorClass.UNKNOWN
    confidence: float = 0.0
    warnings: tuple[str, ...] = field(default=())
