import math

import pytest

from me320_sensing.config import DecisionSettings
from me320_sensing.decision import decide, harvest_permitted
from me320_sensing.models import ColorClass, ColorEstimate, Decision, HeightEstimate

BLACK = ColorEstimate(ColorClass.BLACK, 0.9)
NON_BLACK = ColorEstimate(ColorClass.NON_BLACK, 0.9)


def h(height: float, unc: float = 1.0, conf: float = 0.9) -> HeightEstimate:
    return HeightEstimate(height, unc, conf)


@pytest.mark.parametrize(
    ("height", "unc", "expected"),
    [
        (77.5, 1.0, Decision.REJECT),
        (80.0, 0.0, Decision.REJECT),  # exactly 80.0 is NOT eligible
        (80.0, 1.0, Decision.REJECT),
        (80.5, 1.0, Decision.REJECT),  # lower bound 79.5: conservative reject
        (81.0, 1.0, Decision.REJECT),  # lower bound exactly 80.0: still not > 80
        (82.5, 1.0, Decision.ELIGIBLE),
        (82.5, 2.5, Decision.REJECT),  # lower bound 80.0
        (100.0, 2.0, Decision.ELIGIBLE),
    ],
)
def test_black_height_boundary(height, unc, expected):
    assert decide(True, h(height, unc), BLACK).decision is expected


def test_eligible_reports_reason_and_confidence():
    r = decide(True, h(82.5, 1.0, conf=0.7), BLACK)
    assert r.decision is Decision.ELIGIBLE
    assert r.confidence == pytest.approx(0.7)
    assert r.height_mm == 82.5 and r.uncertainty_mm == 1.0
    assert "81.5" in r.reasons[0]


@pytest.mark.parametrize("height", [60.0, 82.5, 100.0])
def test_non_black_always_rejected(height):
    assert decide(True, h(height), NON_BLACK).decision is Decision.REJECT


def test_non_black_rejected_even_when_height_uncertain():
    assert decide(True, h(90.0, unc=20.0), NON_BLACK).decision is Decision.REJECT


@pytest.mark.parametrize("color", [None, ColorEstimate(ColorClass.UNKNOWN, 0.99)])
def test_unknown_color_is_unknown(color):
    assert decide(True, h(95.0), color).decision is Decision.UNKNOWN


def test_low_confidence_color_is_unknown():
    weak = ColorEstimate(ColorClass.BLACK, 0.3)
    assert decide(True, h(95.0), weak).decision is Decision.UNKNOWN


def test_invalid_calibration_is_unknown_regardless_of_result():
    r = decide(False, h(95.0), BLACK)
    assert r.decision is Decision.UNKNOWN
    assert "calibration" in r.reasons[0]


def test_no_spear_is_unknown():
    assert decide(True, None, BLACK).decision is Decision.UNKNOWN


def test_low_segmentation_confidence_is_unknown():
    assert decide(True, h(95.0, conf=0.2), BLACK).decision is Decision.UNKNOWN


def test_excessive_uncertainty_is_unknown():
    s = DecisionSettings(max_uncertainty_mm=3.0)
    assert decide(True, h(95.0, unc=3.5), BLACK, s).decision is Decision.UNKNOWN


@pytest.mark.parametrize(
    "bad",
    [
        HeightEstimate(math.nan, 1.0, 0.9),
        HeightEstimate(95.0, math.nan, 0.9),
        HeightEstimate(math.inf, 1.0, 0.9),
        HeightEstimate(95.0, -1.0, 0.9),
        HeightEstimate(95.0, 1.0, math.nan),
    ],
)
def test_non_finite_or_negative_values_never_eligible(bad):
    assert decide(True, bad, BLACK).decision is Decision.UNKNOWN


def test_warnings_are_carried_through():
    r = decide(
        True,
        HeightEstimate(95.0, 1.0, 0.9, ("glare",)),
        ColorEstimate(ColorClass.BLACK, 0.9, ("exposure changed",)),
    )
    assert r.warnings == ("glare", "exposure changed")


def test_harvest_requires_eligible_enabled_and_trigger():
    eligible = decide(True, h(90.0), BLACK)
    reject = decide(True, h(70.0), BLACK)
    assert harvest_permitted(eligible, actuators_enabled=True, operator_triggered=True)
    assert not harvest_permitted(eligible, actuators_enabled=False, operator_triggered=True)
    assert not harvest_permitted(eligible, actuators_enabled=True, operator_triggered=False)
    assert not harvest_permitted(reject, actuators_enabled=True, operator_triggered=True)
