"""Measuring a spear against the calibration mat, on SIMULATED frames (mat_sim).

The simulator is idealised (see its docstring): these tests show the method and its
arithmetic work, not that the numbers hold on the real camera.
"""

from functools import lru_cache

import cv2
import numpy as np
import pytest

from me320_sensing import mat, mat_sim
from me320_sensing import mat_detection as md
from me320_sensing.calibration import sheet_to_image
from me320_sensing.config import AppSettings
from me320_sensing.harvest import verdict
from me320_sensing.models import ColorClass, Decision

PASS_LINE_MM = 81.25  # midway between a rejected 80.0 and the shortest picked 82.5


@lru_cache(maxsize=1)
def mat_roi():
    """The automatic rectangle around the mat, from an empty cluttered scene."""
    frame = mat_sim.render_scene(None)
    return md.default_roi(md.find_mat(frame), frame.shape)


def analyse(height_mm=85.0, colour="black", x_mm=40.0, k=1.25, *, n=3, settings=None, **scene):
    roi = scene.pop("roi", mat_roi())
    frames = mat_sim.render_burst(n, height_mm, colour, x_mm, k, **scene)
    return md.analyze_mat(frames, settings or AppSettings(), roi)


def measured(result) -> float:
    assert result.analysis.height is not None, result.analysis.decision.reasons
    return result.analysis.height.height_mm


# ------------------------------------------------------------ finding the mat


def test_fit_recovers_the_mat_from_all_six_markers():
    fit = md.find_mat(mat_sim.render_scene(None))
    assert fit.valid and fit.problems == ()
    assert sorted(fit.marker_corners_px) == [20, 21, 22, 23, 24, 25]
    w, h = mat.OUTLINE_MM
    corners = sheet_to_image(mat_sim.true_homography(), [[0, 0], [w, 0], [w, h], [0, h]])
    assert np.abs(fit.outline_px - corners).max() < 0.5
    assert 5.0 < fit.px_per_mat_mm < 6.5
    assert (fit.image_width, fit.image_height) == mat_sim.FRAME_SIZE


@pytest.mark.parametrize("hidden", [(20, 21), (22, 25), (20, 24), (23, 25), (24, 25)])
def test_fit_survives_two_hidden_markers_when_both_columns_are_seen(hidden):
    fit = md.find_mat(mat_sim.render_scene(None, hide_markers=hidden))
    assert fit.valid, fit.problems
    assert any("not visible" in w for w in fit.warnings)
    w, h = mat.OUTLINE_MM
    corners = sheet_to_image(mat_sim.true_homography(), [[0, 0], [w, 0], [w, h], [0, h]])
    assert np.abs(fit.outline_px - corners).max() < 1.0


def test_fit_needs_markers_on_both_sides_of_the_spear_zone():
    # One whole column hidden: only three markers are left, which is never enough.
    fit = md.find_mat(mat_sim.render_scene(None, hide_markers=(21, 23, 25)))
    assert not fit.valid and fit.homography is None
    assert "need 4" in fit.problems[0]
    # Each column has three markers, so any four always include both sides.
    assert len(md.LEFT_MARKER_IDS) == len(md.RIGHT_MARKER_IDS) == 3 < md.MIN_MARKERS
    fit = md.find_mat(mat_sim.render_scene(None, hide_markers=(21, 23)))
    assert fit.valid  # 20, 22, 24 on the left and 25 on the right


def test_fit_refuses_fewer_than_four_markers():
    fit = md.find_mat(mat_sim.render_scene(None, hide_markers=(20, 21, 22)))
    assert not fit.valid
    assert "3 of its 6 markers" in fit.problems[0]


def test_markers_of_other_boards_are_ignored():
    fit = md.find_mat(mat_sim.render_scene(None, clutter=True))  # the scene holds a v2 marker
    assert fit.valid
    assert any("[12]" in w for w in fit.warnings)
    assert 12 not in fit.marker_corners_px


def test_a_rectangle_that_misses_the_mat_finds_nothing():
    frame = mat_sim.render_scene(None)
    fit = md.find_mat(frame, roi=(0, 960, 720, 1280))  # below the mat
    assert not fit.valid and fit.homography is None
    assert "not found" in fit.problems[0]
    assert md.default_roi(fit, frame.shape) is None


def test_a_second_copy_of_a_marker_outside_the_rectangle_does_not_matter():
    frame = mat_sim.render_scene(None)
    fit = md.find_mat(frame)
    quad = fit.marker_corners_px[20]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int) - 6
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 6
    patch = frame[y0:y1, x0:x1].copy()
    frame[1000 : 1000 + patch.shape[0], 420 : 420 + patch.shape[1]] = patch  # below the mat
    assert not md.find_mat(frame).valid  # the whole picture: marker 20 is seen twice
    assert md.find_mat(frame, mat_roi()).valid


def test_default_rectangle_holds_the_whole_mat_and_stays_inside_the_image():
    frame = mat_sim.render_scene(None)
    fit = md.find_mat(frame)
    x0, y0, x1, y1 = md.default_roi(fit, frame.shape)
    assert 0 <= x0 < x1 <= frame.shape[1] and 0 <= y0 < y1 <= frame.shape[0]
    assert (fit.outline_px[:, 0] > x0).all() and (fit.outline_px[:, 0] < x1).all()
    assert (fit.outline_px[:, 1] > y0).all() and (fit.outline_px[:, 1] < y1).all()
    assert x1 - x0 < 0.8 * frame.shape[1]  # a rectangle around the mat, not the whole view
    # A huge margin is clipped to the picture.
    assert md.default_roi(fit, frame.shape, margin_mm=500) == (0, 0, 720, 1280)


# ------------------------------------------------------------ background


@pytest.mark.parametrize("colour", ["black", "yellow"])
def test_the_background_outside_the_rectangle_changes_nothing(colour):
    busy = analyse(82.5, colour, clutter=True, seed=5)
    plain = analyse(82.5, colour, clutter=False, seed=5)
    assert measured(busy) == pytest.approx(measured(plain), abs=0.05)
    assert busy.analysis.color.color is plain.analysis.color.color
    assert busy.analysis.decision.decision is plain.analysis.decision.decision


def test_a_spear_shaped_bar_beside_the_mat_is_never_measured():
    # The cluttered scene has black, spear-wide bars beside and below the mat.
    result = analyse(None, clutter=True)
    assert result.fit.valid
    assert result.analysis.height is None
    assert result.analysis.decision.decision is Decision.UNKNOWN
    assert "no spear" in result.analysis.decision.reasons[0]
    # Even with the whole picture analysed, only the mat's spear zone is measured.
    assert analyse(None, clutter=True, roi=None).analysis.height is None


# ------------------------------------------------------------ height


@pytest.mark.parametrize("k", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("height", [60.0, 77.5, 80.0, 82.5, 85.0, 100.0])
def test_height_is_measured_at_every_magnification(k, height):
    result = analyse(height, "black", k=k, n=5, blur_px=1.2, noise_sigma=3.0)
    h = measured(result)
    error = abs(h - height)
    assert error < 0.6
    assert result.analysis.height.uncertainty_mm >= error
    assert result.magnification == pytest.approx(k, rel=0.02)
    assert (h > PASS_LINE_MM) == (height >= 82.5)


@pytest.mark.parametrize("colour", ["black", "white", "yellow"])
@pytest.mark.parametrize("x_mm", [26.5, 40.0, 53.5])  # near the left edge, centre, right edge
@pytest.mark.parametrize("height", [77.5, 80.0, 82.5])
def test_the_pass_line_holds_anywhere_on_the_mat_and_for_any_colour(colour, x_mm, height):
    result = analyse(height, colour, x_mm, blur_px=1.2, noise_sigma=3.0)
    h = measured(result)
    assert abs(h - height) < 0.6
    assert (h > PASS_LINE_MM) == (height >= 82.5)
    assert result.analysis.x_mm == pytest.approx(x_mm, abs=0.3)


@pytest.mark.parametrize("k", [1.0, 1.5])
def test_a_thin_blurred_tip_still_separates_80_from_82_5(k):
    short = measured(analyse(80.0, k=k, blur_px=1.5, noise_sigma=3.0))
    tall = measured(analyse(82.5, k=k, blur_px=1.5, noise_sigma=3.0))
    assert short < PASS_LINE_MM - 0.8 and tall > PASS_LINE_MM + 0.8
    assert tall - short == pytest.approx(2.5, abs=0.3)


@pytest.mark.parametrize("options", [{}, {"blur_px": 1.5, "noise_sigma": 4.0}, {"gradient": 0.3}])
def test_an_empty_mat_is_never_a_spear(options):
    result = analyse(None, **options)
    assert result.fit.valid
    assert result.analysis.height is None
    assert all(not m.found for m in result.analysis.frames)


def test_a_fixed_magnification_does_not_depend_on_the_stem_width():
    settings = AppSettings()
    settings.mat.mat_magnification = 1.25
    for width_scale in (0.9, 1.1):  # a spear printed thinner or thicker than 9 mm
        fixed = analyse(100.0, k=1.25, width_scale=width_scale, settings=settings)
        assert measured(fixed) == pytest.approx(100.0, abs=0.4)
        assert fixed.magnification == 1.25
        # Measured from the width instead, the same spear reads wrong by the width error.
        auto = analyse(100.0, k=1.25, width_scale=width_scale)
        assert abs(measured(auto) - 100.0) > 1.0


def test_the_line_offset_shifts_the_height_by_offset_over_magnification():
    base = measured(analyse(85.0, k=1.25))
    settings = AppSettings()
    settings.mat.line_offset_mm = 2.0  # the line is taken 2 mm further down the mat
    moved = measured(analyse(85.0, k=1.25, settings=settings))
    assert moved - base == pytest.approx(2.0 / 1.25, abs=0.05)


def test_a_lighting_gradient_across_the_mat_does_not_move_the_height():
    assert measured(analyse(82.5, gradient=0.3)) == pytest.approx(82.5, abs=0.3)
    assert measured(analyse(82.5, "white", gradient=-0.3)) == pytest.approx(82.5, abs=0.3)


def test_a_glare_stripe_down_the_stem_does_not_split_the_spear():
    result = analyse(85.0, "black", glare=True)
    assert measured(result) == pytest.approx(85.0, abs=0.4)
    assert result.magnification == pytest.approx(1.25, rel=0.03)
    assert result.analysis.color.color is ColorClass.BLACK


def test_uncertainty_terms_are_reported_and_add_up():
    result = analyse(100.0, k=1.25, n=5).analysis
    terms = result.uncertainty_terms
    # "alignment" and "mat level" were added: systematic terms a single burst cannot see.
    assert set(terms) == {
        "tip edge",
        "frame spread",
        "magnification",
        "mat fit",
        "alignment",
        "mat level",
    }
    assert terms["alignment"] == AppSettings().mat.alignment_uncertainty_mm
    assert result.height.uncertainty_mm == pytest.approx(sum(terms.values()))
    # At least 2 % of the distance from the line.
    assert terms["magnification"] >= 0.02 * abs(result.height.height_mm - 80.0) > 0.3
    assert result.base_source == md.BASE_SOURCE and result.base_y_mm == mat.LINE_Y_MM


# ------------------------------------------------------------ colour

LIGHTING = [
    {},
    {"brightness": 0.7, "white_balance": (1.05, 1.0, 0.95)},
    {"brightness": 1.3, "white_balance": (0.95, 1.0, 1.06)},
]


@pytest.mark.parametrize("lighting", LIGHTING)
def test_a_black_spear_is_black_in_any_lighting(lighting):
    result = analyse(85.0, "black", **lighting).analysis
    assert result.color.color is ColorClass.BLACK
    assert result.color.confidence >= 0.6
    assert result.decision.decision is Decision.ELIGIBLE


@pytest.mark.parametrize("lighting", LIGHTING)
@pytest.mark.parametrize("colour", ["white", "pink", "yellow", "green", "blue"])
def test_every_other_colour_is_not_black_in_any_lighting(colour, lighting):
    result = analyse(85.0, colour, **lighting).analysis
    assert result.color.color is ColorClass.NON_BLACK
    assert result.decision.decision is Decision.REJECT
    assert result.height is not None  # still measured, so the height LED is right


def test_a_dark_grey_spear_is_not_called_black():
    result = analyse(85.0, "dark-grey").analysis
    assert result.color.color is not ColorClass.BLACK
    assert result.decision.decision is not Decision.ELIGIBLE


def test_a_covered_black_box_gives_unknown_colour_with_a_reason():
    result = analyse(85.0, "black", cover_black_box=True).analysis
    assert result.color.color is ColorClass.UNKNOWN
    assert "black box" in result.color.warnings[0]
    assert result.decision.decision is Decision.UNKNOWN
    assert result.height is not None  # the height does not need the box


def test_a_rectangle_that_cuts_off_the_black_box_gives_unknown_colour():
    x0, y0, x1, y1 = mat_roi()
    result = analyse(85.0, "black", roi=(x0, y0 + 90, x1, y1)).analysis  # chip row left out
    assert result.color.color is ColorClass.UNKNOWN
    assert "not in view" in result.color.warnings[0]


@pytest.mark.parametrize("colour", ["black", "white", "yellow", "green", "blue", "pink"])
def test_the_nearest_reference_names_the_colour(colour):
    result = analyse(85.0, colour)
    assert result.analysis.color.name == colour
    assert set(result.references) == {"black", "white", "yellow", "green", "blue", "pink"}


def test_classify_on_mat_limits():
    from me320_sensing.color import patch_stats
    from me320_sensing.config import ColorSettings

    def grey(level):
        return patch_stats(np.full((100, 3), level, np.uint8))

    cs = ColorSettings()
    black, zone_l = grey(20), grey(128).lab_median[0]
    assert md.classify_on_mat(grey(25), black, zone_l, cs)[0] is ColorClass.BLACK
    assert md.classify_on_mat(grey(10), black, zone_l, cs)[0] is ColorClass.BLACK  # darker
    assert md.classify_on_mat(grey(75), black, zone_l, cs)[0] is ColorClass.UNKNOWN
    assert md.classify_on_mat(grey(110), black, zone_l, cs)[0] is ColorClass.NON_BLACK
    dark_blue = patch_stats(np.tile(np.uint8([[90, 30, 20]]), (100, 1)))
    assert md.classify_on_mat(dark_blue, black, zone_l, cs)[0] is ColorClass.NON_BLACK
    assert md.classify_on_mat(None, black, zone_l, cs)[0] is ColorClass.UNKNOWN
    assert md.classify_on_mat(grey(25), None, zone_l, cs)[0] is ColorClass.UNKNOWN
    washed_out = md.classify_on_mat(grey(25), grey(110), zone_l, cs)
    assert washed_out[0] is ColorClass.UNKNOWN and "black box" in washed_out[2]


# ------------------------------------------------------------ robustness


def test_a_spear_that_moves_during_the_burst_is_unknown():
    result = analyse(85.0, n=5, x_step_mm=2.5).analysis
    assert result.decision.decision is Decision.UNKNOWN
    assert "moved" in result.decision.reasons[0]
    assert result.height is None


def test_too_few_frames_with_a_spear_is_unknown():
    frames = mat_sim.render_burst(2, 85.0) + mat_sim.render_burst(3, None)
    result = md.analyze_mat(frames, AppSettings(), mat_roi()).analysis
    assert result.height is None
    assert "only 2/5 frames" in result.decision.reasons[0]
    assert md.analyze_burst_on_mat([], AppSettings()).decision.reasons == ("no frames captured",)


def test_no_mat_in_view_is_unknown_with_no_height():
    frame = np.full((1280, 720, 3), (86, 104, 62), np.uint8)
    result = md.analyze_mat([frame] * 3, AppSettings())
    assert not result.fit.valid
    assert result.analysis.height is None
    assert result.analysis.decision.decision is Decision.UNKNOWN
    assert "not found" in result.analysis.decision.reasons[0]
    assert verdict(result.analysis).top_led == "OFF"


@pytest.mark.parametrize("colour", ["black", "white"])
def test_a_shadow_beside_the_spear_does_not_move_the_height(colour):
    lit = analyse(82.5, colour, shadow=False)
    shaded = analyse(82.5, colour, shadow=True)
    assert measured(shaded) == pytest.approx(measured(lit), abs=0.6)
    assert measured(shaded) == pytest.approx(82.5, abs=0.6)
    assert shaded.magnification == pytest.approx(1.25, rel=0.05)
    assert shaded.analysis.color.color is lit.analysis.color.color


@pytest.mark.parametrize(("brightness", "word"), [(0.4, "dark"), (1.7, "bright")])
def test_a_badly_exposed_picture_says_so_instead_of_just_no_spear(brightness, word):
    # Known limit: this far off, a white spear no longer stands out from the grey.
    result = analyse(85.0, "white", brightness=brightness).analysis
    assert result.height is None
    assert f"very {word}" in result.decision.reasons[0]


def test_a_width_that_cannot_be_a_spear_is_refused():
    # 9 mm at "magnification 2.4" is 21.6 mm on the mat: a spear-like object, wrong size.
    result = analyse(85.0, k=1.2, width_scale=2.0).analysis
    assert result.height is None
    assert "wide on the mat" in result.decision.reasons[0]


def test_little_stem_in_view_is_measured_with_a_warning():
    # A 60 mm spear at magnification 2: the tip is 30 mm above the zone's bottom edge,
    # all of it inside the tapered part plus a few millimetres.
    result = analyse(60.0, k=2.0).analysis
    assert result.height.height_mm == pytest.approx(60.0, abs=0.8)
    assert any("lowest part" in w for w in result.height.warnings)


# ------------------------------------------------------------ results fit the rest of the app


def test_results_work_with_the_led_verdict():
    tall_black = md.analyze_burst_on_mat(mat_sim.render_burst(3, 85.0, "black"), roi=mat_roi())
    short_black = md.analyze_burst_on_mat(mat_sim.render_burst(3, 80.0, "black"), roi=mat_roi())
    tall_yellow = md.analyze_burst_on_mat(mat_sim.render_burst(3, 85.0, "yellow"), roi=mat_roi())
    v = verdict(tall_black, PASS_LINE_MM)
    assert (v.top_led, v.bottom_led, v.harvest) == ("G", "G", True)
    v = verdict(short_black, PASS_LINE_MM)
    assert (v.top_led, v.bottom_led, v.harvest) == ("R", "G", False)
    v = verdict(tall_yellow, PASS_LINE_MM)
    assert (v.top_led, v.bottom_led, v.harvest) == ("G", "R", False)
    assert tall_black.geometry is not None and tall_black.debug_view is not None
    assert tall_black.debug_mask is not None and tall_black.timings_ms["total"] > 0


def test_overlay_draws_on_a_copy():
    frames = mat_sim.render_burst(3, 82.5)
    result = md.analyze_mat(frames, AppSettings(), mat_roi())
    before = frames[0].copy()
    drawn = md.draw_mat_overlay(frames[0], result.fit, result)
    assert (frames[0] == before).all()
    assert drawn.shape == before.shape and (drawn != before).any()
    # Without an analysis, and with no mat at all, it still draws.
    assert (md.draw_mat_overlay(frames[0], result.fit, roi=mat_roi()) != before).any()
    blank = np.zeros_like(before)
    assert (md.draw_mat_overlay(blank, md.find_mat(blank)) != blank).any()


def test_simulated_spear_geometry_matches_its_ground_truth():
    truth = mat_sim.truth(82.5, 40.0, 1.5)
    assert truth.tip_y_mm == mat.LINE_Y_MM - 1.5 * 2.5
    frame = mat_sim.render_scene(82.5, "white", 40.0, 1.5, clutter=False, noise_sigma=0)
    # Just above the tip the zone is grey; just below it the nub is white.
    above, below = sheet_to_image(
        truth.homography, [[40.0, truth.tip_y_mm - 1.0], [40.0, truth.tip_y_mm + 1.0]]
    )
    grey = frame[int(round(above[1])), int(round(above[0]))]
    white = frame[int(round(below[1])), int(round(below[0]))]
    assert abs(int(grey[0]) - 128) < 12 and white.min() > 200
    assert cv2.absdiff(frame, mat_sim.render_scene(82.5, "white", 40.0, 1.5, clutter=False)).max()
