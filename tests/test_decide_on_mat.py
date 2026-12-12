"""The pass rule of the calibration-mat pipeline: one line at 81.25 mm, black only."""

import pytest

from me320_sensing import mat_sim
from me320_sensing.config import PASS_LINE_MM, DecisionSettings
from me320_sensing.decision import decide_on_mat
from me320_sensing.mat_detection import analyze_burst_on_mat
from me320_sensing.models import ColorClass, ColorEstimate, Decision, HeightEstimate


def height(mm: float, uncertainty: float = 0.3) -> HeightEstimate:
    return HeightEstimate(mm, uncertainty, 1.0)


BLACK = ColorEstimate(ColorClass.BLACK, 0.9, name="black")


def test_the_pass_line_is_midway_between_80_and_82_5():
    assert PASS_LINE_MM == 81.25 == (80.0 + 82.5) / 2
    assert DecisionSettings().pass_line_mm == PASS_LINE_MM
    assert DecisionSettings().max_mat_uncertainty_mm == 1.25


@pytest.mark.parametrize(
    ("mm", "expected"),
    [
        (60.0, Decision.REJECT),
        (77.5, Decision.REJECT),
        (80.0, Decision.REJECT),  # exactly 80 is not taller than 80
        (81.25, Decision.REJECT),  # on the line: not above it
        (81.3, Decision.ELIGIBLE),
        (82.5, Decision.ELIGIBLE),  # the shortest spear that is picked
        (100.0, Decision.ELIGIBLE),
    ],
)
def test_a_black_spear_is_judged_by_its_best_estimate_against_the_line(mm, expected):
    result = decide_on_mat(height(mm), BLACK)
    assert result.decision is expected
    if expected is Decision.REJECT:
        assert "not taller than 80 mm" in result.reasons[0]


def test_an_82_5_spear_passes_although_its_lower_bound_is_under_the_line():
    # The old rule (lower bound above the threshold) would have refused this one.
    assert decide_on_mat(height(82.5, 1.25), BLACK).decision is Decision.ELIGIBLE


def test_no_spear_is_unknown():
    result = decide_on_mat(None, None)
    assert result.decision is Decision.UNKNOWN and result.reasons == ("no spear detected",)


@pytest.mark.parametrize("mm", [60.0, 90.0])
def test_a_non_black_spear_is_rejected_whatever_its_height(mm):
    yellow = ColorEstimate(ColorClass.NON_BLACK, 0.9, name="yellow")
    result = decide_on_mat(height(mm), yellow)
    assert result.decision is Decision.REJECT
    assert result.reasons[0] == "not black (yellow)"


def test_a_non_black_spear_is_rejected_even_when_the_height_is_uncertain():
    yellow = ColorEstimate(ColorClass.NON_BLACK, 0.9)
    assert decide_on_mat(height(90.0, 4.0), yellow).decision is Decision.REJECT


@pytest.mark.parametrize(
    "colour",
    [ColorEstimate(ColorClass.UNKNOWN, 0.9), ColorEstimate(ColorClass.BLACK, 0.5), None],
)
def test_an_uncertain_colour_is_unknown(colour):
    result = decide_on_mat(height(90.0), colour)
    assert result.decision is Decision.UNKNOWN and result.reasons == ("colour uncertain",)


def test_a_height_too_uncertain_to_tell_80_from_82_5_is_unknown():
    result = decide_on_mat(height(90.0, 1.3), BLACK)
    assert result.decision is Decision.UNKNOWN
    assert "too uncertain to tell 80 from 82.5" in result.reasons[0]
    assert decide_on_mat(height(90.0, 1.25), BLACK).decision is Decision.ELIGIBLE


def test_the_gates_follow_their_settings():
    s = DecisionSettings(pass_line_mm=95.0, max_mat_uncertainty_mm=0.1)
    assert decide_on_mat(height(90.0, 0.05), BLACK, s).decision is Decision.REJECT
    assert decide_on_mat(height(99.0, 0.3), BLACK, s).decision is Decision.UNKNOWN


@pytest.mark.parametrize(
    ("mm", "expected"),
    [(77.5, Decision.REJECT), (80.0, Decision.REJECT), (82.5, Decision.ELIGIBLE)],
)
def test_the_mat_pipeline_uses_this_rule(mm, expected):
    result = analyze_burst_on_mat(mat_sim.render_burst(5, mm, "black"))
    assert result.decision.decision is expected
    assert ("taller than 80 mm" in result.decision.reasons[0]) is True
