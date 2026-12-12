"""Rule-based harvest-eligibility decision (docs/PROJECT_SPEC.md §5 truth table).

The policy is deliberately conservative:
* no valid calibration, no spear, or uncertain colour -> UNKNOWN (never harvest)
* confident non-black -> REJECT
* black and (height - uncertainty) > threshold -> ELIGIBLE, otherwise REJECT

ELIGIBLE is a classification only. Whether a physical harvest may be *requested*
is a separate question answered by harvest_permitted().
"""

from __future__ import annotations

import math

from me320_sensing.config import DecisionSettings
from me320_sensing.models import (
    ColorClass,
    ColorEstimate,
    Decision,
    DecisionResult,
    HeightEstimate,
)


def _finite(*values: float) -> bool:
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


def decide(
    calibration_valid: bool,
    height: HeightEstimate | None,
    color: ColorEstimate | None,
    settings: DecisionSettings | None = None,
) -> DecisionResult:
    s = settings or DecisionSettings()
    warnings = tuple((height.warnings if height else ()) + (color.warnings if color else ()))
    h_mm = height.height_mm if height and _finite(height.height_mm) else None
    u_mm = height.uncertainty_mm if height and _finite(height.uncertainty_mm) else None
    col = color.color if color else ColorClass.UNKNOWN

    def result(decision: Decision, *reasons: str, confidence: float = 0.0) -> DecisionResult:
        return DecisionResult(decision, reasons, h_mm, u_mm, col, confidence, warnings)

    if not calibration_valid:
        return result(Decision.UNKNOWN, "calibration missing or invalid")
    if height is None:
        return result(Decision.UNKNOWN, "no spear detected")
    if not _finite(height.confidence) or height.confidence < s.min_height_confidence:
        return result(Decision.UNKNOWN, "spear segmentation confidence too low")

    if (
        color is None
        or color.color is ColorClass.UNKNOWN
        or not _finite(color.confidence)
        or color.confidence < s.min_color_confidence
    ):
        return result(Decision.UNKNOWN, "colour uncertain")
    if color.color is ColorClass.NON_BLACK:
        return result(Decision.REJECT, "not black (diseased)", confidence=color.confidence)

    # Black: the height decides.
    if h_mm is None or u_mm is None or u_mm < 0:
        return result(Decision.UNKNOWN, "height measurement invalid")
    if u_mm > s.max_uncertainty_mm:
        return result(
            Decision.UNKNOWN,
            f"height uncertainty ±{u_mm:.1f} mm exceeds limit ±{s.max_uncertainty_mm:.1f} mm",
        )
    confidence = min(color.confidence, height.confidence)
    lower = h_mm - u_mm
    if lower > s.threshold_mm:
        return result(
            Decision.ELIGIBLE,
            f"black and lower bound {lower:.1f} mm > {s.threshold_mm:.1f} mm",
            confidence=confidence,
        )
    if h_mm > s.threshold_mm:
        reason = f"within uncertainty of threshold (lower bound {lower:.1f} mm), conservative"
    else:
        reason = f"too short ({h_mm:.1f} mm, must be > {s.threshold_mm:.1f} mm)"
    return result(Decision.REJECT, reason, confidence=confidence)


def decide_on_mat(
    height: HeightEstimate | None,
    color: ColorEstimate | None,
    settings: DecisionSettings | None = None,
) -> DecisionResult:
    """The pass rule of the calibration-mat pipeline (config.PASS_LINE_MM).

    Spears come in 2.5 mm steps, 80.0 is rejected and 82.5 is picked, so the best
    estimate is compared with one line midway (81.25 mm) instead of demanding that the
    whole uncertainty band clears 80 mm. A measurement too uncertain to tell the two
    apart, or an uncertain colour, is UNKNOWN: such a spear is never picked.
    """
    s = settings or DecisionSettings()
    warnings = tuple((height.warnings if height else ()) + (color.warnings if color else ()))
    h_mm = height.height_mm if height and _finite(height.height_mm) else None
    u_mm = height.uncertainty_mm if height and _finite(height.uncertainty_mm) else None
    col = color.color if color else ColorClass.UNKNOWN

    def result(decision: Decision, *reasons: str, confidence: float = 0.0) -> DecisionResult:
        return DecisionResult(decision, reasons, h_mm, u_mm, col, confidence, warnings)

    if height is None:
        return result(Decision.UNKNOWN, "no spear detected")
    if color is not None and color.color is ColorClass.NON_BLACK:
        name = f" ({color.name})" if color.name else ""
        return result(Decision.REJECT, f"not black{name}", confidence=color.confidence)
    if (
        color is None
        or color.color is ColorClass.UNKNOWN
        or not _finite(color.confidence)
        or color.confidence < s.min_color_confidence
    ):
        return result(Decision.UNKNOWN, "colour uncertain")
    if h_mm is None or u_mm is None or u_mm < 0:
        return result(Decision.UNKNOWN, "height measurement invalid")
    if u_mm > s.max_mat_uncertainty_mm:
        return result(
            Decision.UNKNOWN,
            f"measurement too uncertain to tell 80 from 82.5 (±{u_mm:.1f} mm, "
            f"limit ±{s.max_mat_uncertainty_mm:.2f} mm)",
        )
    confidence = min(color.confidence, height.confidence)
    if h_mm > s.pass_line_mm:
        return result(
            Decision.ELIGIBLE,
            f"black and taller than 80 mm ({h_mm:.1f} mm, pass line {s.pass_line_mm:.2f} mm)",
            confidence=confidence,
        )
    return result(
        Decision.REJECT,
        f"not taller than 80 mm ({h_mm:.1f} mm, pass line {s.pass_line_mm:.2f} mm)",
        confidence=confidence,
    )


def harvest_permitted(
    result: DecisionResult, actuators_enabled: bool, operator_triggered: bool
) -> bool:
    """A harvest may be requested only for ELIGIBLE, with actuators explicitly
    enabled and an explicit per-attempt operator trigger. All default to no."""
    return result.decision is Decision.ELIGIBLE and actuators_enabled and operator_triggered
