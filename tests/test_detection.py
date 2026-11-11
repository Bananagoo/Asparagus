"""Detection / colour / pipeline tests on SIMULATED frames (no camera needed).

Passing these shows the code is wired correctly against known ground truth; it is
NOT evidence of real-world accuracy (no lens distortion, ideal lighting, spears
exactly in the board plane)."""

from dataclasses import replace

import numpy as np
import pytest

from me320_sensing import calibration as cal_mod
from me320_sensing import detection
from me320_sensing.color import PatchStats, classify_burst, classify_frame
from me320_sensing.config import ColorSettings, DetectionSettings
from me320_sensing.demo import DEMO_SCENES, render, sheet_mm_to_sim_px
from me320_sensing.detection import analyze_burst, capture_backdrop_reference
from me320_sensing.models import ColorClass, Decision


def burst(scene, n=5):
    return [render(scene, i) for i in range(n)]


def spear(height, x=105.0, neck=0.8, **kw):
    return replace(
        DEMO_SCENES["dark-healthy-long"],
        name=f"t{height}-{x}-{neck}-{kw}",
        height_mm=height,
        x_mm=x,
        neck_mm=neck,
        **kw,
    )


@pytest.fixture(scope="module")
def cal_board():
    board = render("board")
    cal = cal_mod.calibrate_board(board, simulated=True)
    (u0, v0), (u1, v1) = sheet_mm_to_sim_px([[95, 85], [115, 101]])
    roi = (round(u0), round(v0), round(u1 - u0), round(v1 - v0))
    swatch, problems = cal_mod.select_swatch(cal, board, roi)
    assert not problems
    return cal_mod.with_swatch(cal, swatch)


@pytest.fixture(scope="module")
def cal(cal_board):
    ref, problems = capture_backdrop_reference(burst("backdrop", 3), cal_board)
    assert not problems
    return replace(cal_board, backdrop_reference=ref)


def test_cal_fixture_has_no_missing_steps(cal):
    assert cal.missing_steps == []


# ------------------------------------------------------------ height


@pytest.mark.parametrize("x", [40.0, 105.0, 170.0])
@pytest.mark.parametrize(
    ("height", "expected"),
    [(77.5, Decision.REJECT), (80.0, Decision.REJECT), (82.5, Decision.ELIGIBLE)],
)
def test_boundary_heights_at_several_x_positions(cal, height, expected, x):
    a = analyze_burst(burst(spear(height, x)), cal)
    assert a.height is not None
    assert a.height.height_mm == pytest.approx(height, abs=0.5)
    assert a.x_mm == pytest.approx(x, abs=1.0)
    assert a.base_source.startswith("joint")
    assert a.color.color is ColorClass.BLACK
    assert a.decision.decision is expected, a.decision.reasons


def test_eighty_is_never_eligible_even_if_measured_slightly_high(cal):
    a = analyze_burst(burst(spear(80.0)), cal)
    assert a.decision.decision is not Decision.ELIGIBLE
    assert a.height.height_mm - a.height.uncertainty_mm <= 80.0


def test_flush_joint_falls_back_to_datum(cal):
    a = analyze_burst(burst(spear(92.5, neck=0.0)), cal)
    assert a.base_source == "37 mm datum"
    assert a.uncertainty_terms["base"] == DetectionSettings().datum_uncertainty_mm
    assert any("0 mm line" in w for w in a.height.warnings)
    assert a.height.height_mm == pytest.approx(92.5, abs=0.5)


def test_joint_inside_band_is_found(cal):
    # Base 1.5 mm taller than nominal: joint is inside the +/-2 mm band.
    a = analyze_burst(burst(spear(85.0, base_offset_mm=1.5)), cal)
    assert a.base_source.startswith("joint")
    assert a.height.height_mm == pytest.approx(85.0, abs=0.5)


def test_joint_outside_band_is_ignored(cal):
    """Documents the limitation of the +/-2 mm band: a joint 3 mm off is ignored,
    the 37 mm datum is used, and the height is wrong by ~3 mm without any way for
    the software to know. Guarded only by checking the board/base alignment."""
    a = analyze_burst(burst(spear(85.0, base_offset_mm=3.0)), cal)
    assert a.base_source == "37 mm datum"
    assert a.height.height_mm == pytest.approx(88.0, abs=0.5)


def test_uncertainty_is_sum_of_terms(cal):
    a = analyze_burst(burst(spear(90.0)), cal)
    assert a.height.uncertainty_mm == pytest.approx(sum(a.uncertainty_terms.values()))
    assert set(a.uncertainty_terms) == {
        "tip edge",
        "base",
        "calibration",
        "depth (board plane)",
        "frame spread",
    }


def test_depth_settings_widen_uncertainty(cal):
    near = analyze_burst(burst(spear(90.0)), cal, DetectionSettings(depth_variation_mm=1.0))
    far = analyze_burst(burst(spear(90.0)), cal, DetectionSettings(depth_variation_mm=8.0))
    assert far.height.uncertainty_mm > near.height.uncertainty_mm + 2.0


def test_width_warning_is_warning_only(cal):
    a = analyze_burst(burst(spear(90.0)), cal, DetectionSettings(width_warn_tolerance_mm=0.0))
    assert any("apparent width" in w for w in a.height.warnings)
    assert a.height.height_mm == pytest.approx(90.0, abs=0.5)  # not rescaled


# ------------------------------------------------------------ failure modes


def test_no_spear_is_unknown(cal):
    a = analyze_burst(burst("backdrop"), cal)
    assert a.decision.decision is Decision.UNKNOWN
    assert a.height is None
    assert "no spear-like object" in a.decision.reasons[0]


def test_spear_moving_during_burst_is_unknown(cal):
    frames = [render(spear(90.0, x=100.0 + 2 * i), 0) for i in range(5)]
    a = analyze_burst(frames, cal)
    assert a.decision.decision is Decision.UNKNOWN
    assert "moved" in a.decision.reasons[0]


def test_some_missing_frames_tolerated_too_many_unknown(cal):
    good, empty = burst(spear(90.0)), burst("backdrop")
    a = analyze_burst(good[:3] + empty[:2], cal)
    assert a.height is not None
    assert any("missed in 2/5" in w for w in a.height.warnings)
    b = analyze_burst(good[:2] + empty[:3], cal)
    assert b.decision.decision is Decision.UNKNOWN


def test_two_spears_measures_most_central_with_warning(cal):
    frames = [
        np.minimum(render(spear(90.0, 105.0), i), render(spear(70.0, 30.0), i)) for i in range(5)
    ]
    a = analyze_burst(frames, cal)
    assert a.x_mm == pytest.approx(105.0, abs=1.0)
    assert a.height.height_mm == pytest.approx(90.0, abs=0.5)
    assert any("several" in w for w in a.height.warnings)


def test_x_search_range_restricts_detection(cal):
    a = analyze_burst(burst(spear(90.0, x=105.0)), cal, DetectionSettings(search_x_min_mm=130.0))
    assert a.decision.decision is Decision.UNKNOWN


def test_invalid_calibration_is_unknown(cal):
    bad = cal_mod.calibrate_board(render(replace(DEMO_SCENES["board"], marker_ids=(0, 1, 2, None))))
    a = analyze_burst(burst(spear(90.0)), bad)
    assert a.decision.decision is Decision.UNKNOWN


def test_resolution_mismatch_is_unknown(cal):
    a = analyze_burst(burst(spear(90.0)), replace(cal, image_width=1920, image_height=1080))
    assert a.decision.decision is Decision.UNKNOWN
    assert any("recalibrate" in r for r in a.decision.reasons)


def test_empty_burst_is_unknown(cal):
    assert analyze_burst([], cal).decision.decision is Decision.UNKNOWN


def test_uncertain_demo_scene_is_never_eligible(cal):
    a = analyze_burst(burst("uncertain"), cal)
    assert a.decision.decision is not Decision.ELIGIBLE


# ------------------------------------------------------------ colour


def test_green_spear_rejected(cal):
    a = analyze_burst(burst("nonblack-long"), cal)
    assert a.color.color is ColorClass.NON_BLACK
    assert a.decision.decision is Decision.REJECT


@pytest.mark.parametrize("brightness", [1.0, 0.75, 0.55, 0.35])
@pytest.mark.parametrize(
    "color", [(60, 150, 40), (40, 40, 170), (110, 40, 20), (60, 60, 60), (30, 50, 80)]
)
def test_coloured_or_grey_spears_never_black(cal, color, brightness):
    """Dim light or dark-grey PLA must never turn into BLACK (a -10 harvest)."""
    a = analyze_burst(burst(spear(92.5, color=color, brightness=brightness), n=3), cal)
    assert a.color.color is not ColorClass.BLACK
    assert a.decision.decision is not Decision.ELIGIBLE


def test_moderate_dimming_is_compensated(cal):
    a = analyze_burst(burst(spear(92.5, brightness=0.75)), cal)
    assert a.color.color is ColorClass.BLACK
    assert any("compensated" in w for w in a.color.warnings)


def test_large_lighting_change_is_unknown(cal):
    a = analyze_burst(burst(spear(92.5, brightness=0.55)), cal)
    assert a.color.color is ColorClass.UNKNOWN
    assert "lighting changed" in a.color.warnings[0]


def test_missing_swatch_or_reference_is_unknown(cal, cal_board):
    no_ref = analyze_burst(burst(spear(92.5)), cal_board)
    assert no_ref.color.color is ColorClass.UNKNOWN
    assert "backdrop" in no_ref.color.warnings[0]
    no_swatch = analyze_burst(burst(spear(92.5)), replace(cal, swatch=None))
    assert no_swatch.color.color is ColorClass.UNKNOWN


def test_backdrop_reference_rejects_board_in_view(cal_board):
    ref, problems = capture_backdrop_reference(burst("board", 2), cal_board)
    assert ref is None and problems


def _stats(lightness: float, chroma: float) -> PatchStats:
    return PatchStats(100, (0, 0, 0), (lightness, chroma, 0.0), 1.0, chroma, 0.0, 0.0)


@pytest.mark.parametrize(
    ("d_l", "chroma", "expected"),
    [
        (0.0, 2.0, ColorClass.BLACK),
        (8.0, 2.0, ColorClass.BLACK),  # at the limit
        (8.1, 2.0, ColorClass.UNKNOWN),  # in the deliberate gap
        (14.9, 2.0, ColorClass.UNKNOWN),
        (15.0, 2.0, ColorClass.NON_BLACK),
        (0.0, 12.0, ColorClass.BLACK),
        (0.0, 15.0, ColorClass.UNKNOWN),
        (0.0, 20.0, ColorClass.NON_BLACK),
    ],
)
def test_classify_frame_limits(d_l, chroma, expected):
    swatch = _stats(10.0, 0.0)
    label, conf, _ = classify_frame(_stats(10.0 + d_l, chroma), swatch, ColorSettings())
    assert label is expected
    assert (conf > 0) == (expected is not ColorClass.UNKNOWN)


def test_classify_burst_needs_two_thirds_agreement():
    b, n = (ColorClass.BLACK, 0.9, ""), (ColorClass.NON_BLACK, 0.9, "")
    assert classify_burst([b, b, n]).color is ColorClass.BLACK
    assert classify_burst([b, n]).color is ColorClass.UNKNOWN
    assert classify_burst([]).color is ColorClass.UNKNOWN


# ------------------------------------------------------------ plumbing


def test_pipeline_uses_shared_decision_function(cal, monkeypatch):
    calls = []
    real = detection.decide

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(detection, "decide", spy)
    analyze_burst(burst(spear(90.0)), cal)
    assert len(calls) == 1


def test_timings_and_overlay(cal):
    frames = burst(spear(90.0))
    a = analyze_burst(frames, cal)
    assert a.timings_ms["total"] > 0 and a.timings_ms["per_frame"] > 0
    out = detection.draw_detection_overlay(frames[-1], a, cal)
    assert out.shape == frames[-1].shape and not np.array_equal(out, frames[-1])
    assert any("EXPERIMENTAL" in n for n in a.notes)


def test_demo_calibration_and_analyze_demo_cli(capsys):
    from me320_sensing.demo import demo_calibration
    from me320_sensing.main import main

    assert demo_calibration().missing_steps == []
    assert main(["--analyze-demo"]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "boundary-80" in out
