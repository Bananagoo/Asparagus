"""Robustness of the mat pipeline against what a real scene adds (SIMULATED, mat_sim).

Each test is a case the independent review found broken: shadows at the tip, glare
stripes, blur, cut-off tips, near-black colours, unreadable markers, a turned mat.
The rule applied here is the one the robot uses: pick only a BLACK spear measured above
81.25 mm with an uncertainty of at most 1.25 mm.
"""

from functools import lru_cache

import cv2
import numpy as np
import pytest

from me320_sensing import mat_detection as md
from me320_sensing import mat_sim
from me320_sensing.color import patch_stats
from me320_sensing.config import AppSettings, ColorSettings
from me320_sensing.models import ColorClass

PASS_LINE_MM = 81.25
MAX_UNCERTAINTY_MM = 1.25
PRINTED_BLACK_L = 25.0  # a real print's black is far lighter than sRGB 20


@lru_cache(maxsize=1)
def mat_roi():
    frame = mat_sim.render_scene(None)
    return md.default_roi(md.find_mat(frame), frame.shape)


def analyse(height_mm, colour="black", x_mm=40.0, k=1.25, *, n=3, settings=None, **scene):
    roi = scene.pop("roi", mat_roi())
    scene = {"blur_px": 1.2, "noise_sigma": 3.0, **scene}
    frames = mat_sim.render_burst(n, height_mm, colour, x_mm, k, **scene)
    return md.analyze_mat(frames, settings or AppSettings(), roi)


def picked(result) -> bool:
    a = result.analysis
    return (
        a.color.color is ColorClass.BLACK
        and a.height is not None
        and a.height.height_mm > PASS_LINE_MM
        and a.height.uncertainty_mm <= MAX_UNCERTAINTY_MM
    )


def lab_bgr(lightness, chroma=0.0, hue_deg=0.0):
    a = chroma * np.cos(np.radians(hue_deg))
    b = chroma * np.sin(np.radians(hue_deg))
    bgr = cv2.cvtColor(np.array([[[lightness, a, b]]], np.float32), cv2.COLOR_Lab2BGR)[0, 0]
    return tuple(int(round(v)) for v in np.clip(bgr * 255, 0, 255))


def assert_honest(result, true_mm, tolerance_mm):
    """No height, or one within tolerance whose uncertainty covers the error."""
    h = result.analysis.height
    if h is None:
        return
    error = abs(h.height_mm - true_mm)
    assert error < tolerance_mm, (h, result.analysis.decision.reasons)
    assert h.uncertainty_mm >= error


# ------------------------------------------------------------ shadows (review finding 1)


@pytest.mark.parametrize("darkness", [0.7, 0.8])
@pytest.mark.parametrize("above_mm", [2.0, 4.0])
def test_a_dark_shadow_above_the_tip_never_makes_an_80_mm_spear_tall(darkness, above_mm):
    # Light from below the tip throws the spear's shadow up the mat, above its tip. As
    # dark as this it cannot be told from the spear, so: no height, never a pick.
    result = analyse(
        80.0,
        shadow_darkness=darkness,
        shadow_offset_mm=(0.0, -above_mm),
        shadow_softness_mm=0.3,
    )
    assert not picked(result)
    assert_honest(result, 80.0, 0.4)
    if result.analysis.height is None:
        assert "shadow" in result.analysis.decision.reasons[0]


def test_a_dark_shadow_along_the_stem_does_not_move_the_height():
    result = analyse(82.5, shadow_darkness=0.7, shadow_offset_mm=(6.0, 0.0), shadow_softness_mm=0.3)
    assert_honest(result, 82.5, 0.4)
    assert result.analysis.height is not None
    assert result.magnification == pytest.approx(1.25, rel=0.03)  # the shadow is not stem


# ------------------------------------------------------------ glare (review finding 2)

GLARE = {
    "broad stripe": {"shading": True, "specular": (0.35, 12.0)},
    "side light": {"shading": True, "specular": (0.8, 40.0), "light": (0.75, -0.35, 0.55)},
    "steep top light": {
        "shading": True,
        "specular": (1.5, 12.0),
        "light": (0.1, -0.9, 0.42),
    },
}


@pytest.mark.parametrize("glare", GLARE)
def test_a_glare_stripe_does_not_hide_a_black_spear(glare):
    result = analyse(82.5, printed_black_l=PRINTED_BLACK_L, **GLARE[glare])
    assert result.analysis.height is not None, result.analysis.decision.reasons
    assert abs(result.analysis.height.height_mm - 82.5) < 0.4
    assert result.analysis.color.color is ColorClass.BLACK
    assert picked(result)


@pytest.mark.parametrize("height", [80.0, 82.5])
def test_glare_covering_the_tip_is_not_taken_for_the_tip(height):
    # Lamp straight in front: the shine covers the nub, so the top of the dark spear is
    # lower than the real tip. It must not be measured there.
    result = analyse(
        height,
        k=1.3,
        printed_black_l=PRINTED_BLACK_L,
        shading=True,
        specular=(0.8, 12.0),
        light=(0.0, 0.0, 1.0),
    )
    assert_honest(result, height, 0.4)
    if result.analysis.height is None:
        assert "glare on the spear's tip" in result.analysis.decision.reasons[0]


# ------------------------------------------------------------ cut-off tips (finding 7)


def test_a_tip_above_the_grey_zone_gives_no_height():
    # k 1.8: a 100 mm tip lands at mat y 14, above the zone (which starts at y 18).
    result = analyse(100.0, k=1.8)
    assert result.analysis.height is None
    assert "top edge" in result.analysis.decision.reasons[0]


def test_a_rectangle_cutting_through_the_spear_gives_no_height():
    x0, y0, x1, y1 = mat_roi()
    top = int(round(md.find_mat(mat_sim.render_scene(None)).outline_px[0, 1] + 60 * 5.6))
    for height in (85.0, 95.0):  # tips at mat y 43.75 and 31.25, rectangle from y ~60
        result = analyse(height, roi=(x0, top, x1, y1))
        assert result.analysis.height is None
        assert "top edge" in result.analysis.decision.reasons[0]


# ------------------------------------------------------------ blur (finding 3)


@pytest.mark.parametrize("colour", ["black", "white"])
def test_a_blurred_spear_is_measured_without_bias(colour):
    # Lens blur acts on light: the half-way crossing is taken in linear light, so a
    # black and a white spear blurred by 3 px both read true, and so does their width.
    for x_mm in (30.0, 50.0):
        result = analyse(82.5, colour, x_mm, blur_spear_px=3.0, noise_sigma=2.0)
        assert result.analysis.height.height_mm == pytest.approx(82.5, abs=0.05)
        assert result.magnification == pytest.approx(1.25, rel=0.015)


# ------------------------------------------------------------ colour (finding 5)

SHADED = {"shading": True, "specular": (0.6, 40.0), "printed_black_l": PRINTED_BLACK_L}


@pytest.mark.parametrize(
    ("lightness", "hue"), [(20.0, 270.0), (24.0, 60.0), (18.0, 150.0), (24.0, 150.0)]
)
def test_a_dark_coloured_spear_is_not_black(lightness, hue):
    # Navy, dark brown, dark green with chroma 18: the shading darkens them, but the
    # chroma of their median colour stays clear of neutral.
    result = analyse(85.0, lab_bgr(lightness, 18.0, hue), **SHADED)
    assert result.analysis.color.color is not ColorClass.BLACK
    assert not picked(result)


def test_a_dark_grey_spear_clearly_lighter_than_the_black_box_is_not_black():
    # Printed black L* 20, spear L* 30: neutral and dark, but 10 L* lighter than black.
    result = analyse(85.0, lab_bgr(30.0), printed_black_l=20.0)
    assert result.analysis.height is not None
    assert result.analysis.color.color is not ColorClass.BLACK


@pytest.mark.parametrize("lightness", [9.0, 15.0, 22.0])
def test_a_black_spear_with_a_glare_stripe_is_black(lightness):
    result = analyse(85.0, lab_bgr(lightness, 3.0, 200.0), **SHADED)
    assert result.analysis.color.color is ColorClass.BLACK
    assert picked(result)


def test_glare_on_a_glossy_black_chip_over_the_box_is_left_out():
    result = analyse(85.0, black_chip_glare=0.5)
    assert result.analysis.color.color is ColorClass.BLACK


@pytest.mark.parametrize(
    "colour",
    [
        "white",
        "pink",
        "yellow",
        "green",
        "blue",
        (150, 225, 240),  # pale yellow
        (45, 85, 30),  # dark green
        (75, 40, 30),  # navy
        (130, 40, 200),  # magenta
        (200, 228, 240),  # cream
    ],
)
def test_no_other_colour_is_black(colour):
    result = analyse(90.0, colour, printed_black_l=PRINTED_BLACK_L, **{"shading": True})
    assert result.analysis.color.color is not ColorClass.BLACK


def test_classify_on_mat_needs_the_spear_about_as_dark_as_the_black_box():
    cs = ColorSettings()

    def grey(level):
        return patch_stats(np.full((100, 3), level, np.uint8))

    black, zone = grey(60), grey(128).lab_median[0]  # printed black, L* about 25
    assert md.classify_on_mat(grey(55), black, zone, cs)[0] is ColorClass.BLACK
    assert md.classify_on_mat(grey(30), black, zone, cs)[0] is ColorClass.BLACK  # darker
    lighter = grey(int(60 * 1.45))  # about 10 L* lighter than the box
    assert md.classify_on_mat(lighter, black, zone, cs)[0] is not ColorClass.BLACK
    washed = md.classify_on_mat(grey(55), grey(110), zone, cs)
    assert washed[0] is ColorClass.UNKNOWN and "glue a matte black PLA chip" in washed[2]


def test_exposure_changing_during_the_burst_keeps_every_frame_black():
    # Auto-exposure still settling: the black box is read again in every frame, so each
    # frame compares the spear with the box under the same exposure.
    clean = [
        mat_sim.render_clean(85.0, lab_bgr(15.0), brightness=b, blur_px=1.2, printed_black_l=25.0)
        for b in (0.7, 1.0, 1.3)
    ]
    frames = [mat_sim.add_noise(c, 3.0, i) for i, c in enumerate(clean)]
    result = md.analyze_mat(frames, AppSettings(), mat_roi())
    assert result.analysis.color.color is ColorClass.BLACK
    assert not any("agreement" in w for w in result.analysis.color.warnings)


# ------------------------------------------------------------ honest uncertainty, zeroing


def test_the_uncertainty_includes_the_alignment_allowance():
    settings = AppSettings()
    settings.mat.alignment_uncertainty_mm = 0.0
    without = analyse(85.0, settings=settings).analysis.height.uncertainty_mm
    with_it = analyse(85.0).analysis.height.uncertainty_mm
    assert with_it - without == pytest.approx(AppSettings().mat.alignment_uncertainty_mm)


def test_zeroing_on_a_known_spear_makes_it_read_true():
    settings = AppSettings()
    settings.mat.line_offset_mm = 1.5  # the line glued 1.5 mat mm off
    before = analyse(80.0, settings=settings)
    assert before.analysis.height.height_mm == pytest.approx(80.0 + 1.5 / 1.25, abs=0.1)
    settings.mat.line_offset_mm = md.line_offset_from_reference(
        before.analysis.height.height_mm, 80.0, before.magnification, 1.5
    )
    assert settings.mat.line_offset_mm == pytest.approx(0.0, abs=0.1)
    after = analyse(80.0, settings=settings)
    assert after.analysis.height.height_mm == pytest.approx(80.0, abs=0.05)
    with pytest.raises(ValueError):
        md.line_offset_from_reference(80.0, 80.0, 0.0)


# ------------------------------------------------------------ markers (finding 4)


def test_a_soft_overexposed_mat_is_still_found():
    # Clipped paper and a soft focus: the default ArUco settings lose most markers.
    frame = mat_sim.render_scene(85.0, exposure=1.3, blur_px=2.5, noise_sigma=2.0)
    fit = md.find_mat(frame)
    assert fit.valid, fit.problems


@lru_cache(maxsize=1)
def reference_fit():
    return md.find_mat(mat_sim.render_scene(None, noise_sigma=2.0))


def test_the_find_mat_fit_is_used_when_too_few_markers_are_readable():
    hidden = (20, 22, 24)  # one whole column covered: three markers is never enough
    alone = analyse(85.0, hide_markers=hidden)
    assert alone.analysis.height is None
    result = md.analyze_mat(
        mat_sim.render_burst(3, 85.0, hide_markers=hidden, blur_px=1.2, noise_sigma=3.0),
        AppSettings(),
        mat_roi(),
        reference_fit=reference_fit(),
    )
    assert result.analysis.height.height_mm == pytest.approx(85.0, abs=0.3)
    assert any("Find mat fit" in w for w in result.fit.warnings)


def test_the_find_mat_fit_is_never_used_for_a_mat_that_moved():
    shift = np.float32([[1, 0, 5], [0, 1, 0]])  # mat (or camera) moved 5 px
    frames = [
        cv2.warpAffine(f, shift, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        for f in mat_sim.render_burst(3, 85.0, blur_px=1.2, noise_sigma=3.0)
    ]
    result = md.analyze_mat(frames, AppSettings(), reference_fit=reference_fit())
    assert result.analysis.height is None
    assert "Find mat again" in result.analysis.decision.reasons[0]
    # The same with too few markers to fit: the ones still seen do not match either.
    covered = [
        cv2.warpAffine(f, shift, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        for f in mat_sim.render_burst(3, 85.0, hide_markers=(20, 22, 24), noise_sigma=3.0)
    ]
    result = md.analyze_mat(covered, AppSettings(), reference_fit=reference_fit())
    assert result.analysis.height is None
    assert "moved" in result.analysis.decision.reasons[0]


def test_a_fresh_fit_that_agrees_with_the_reference_is_used():
    result = analyse(85.0, n=3)
    with_ref = md.analyze_mat(
        mat_sim.render_burst(3, 85.0, blur_px=1.2, noise_sigma=3.0),
        AppSettings(),
        mat_roi(),
        reference_fit=reference_fit(),
    )
    assert with_ref.fit.warnings == result.fit.warnings  # its own fit, no fallback note
    assert with_ref.analysis.height.height_mm == pytest.approx(85.0, abs=0.1)


# ------------------------------------------------------------ placement (finding 12)


@pytest.mark.parametrize(
    ("scene", "true_mm"),
    [
        ({"mat_rotation_deg": 5.0, "x_mm": 46.0}, 82.5),
        ({"mat_rotation_deg": -5.0, "x_mm": 34.0}, 82.5),
        ({"lean_deg": 4.0}, 82.5),
        ({"lean_deg": -4.0, "x_mm": 30.0}, 82.5),
    ],
)
def test_a_turned_mat_or_a_leaning_spear_is_measured_honestly(scene, true_mm):
    x_mm = scene.pop("x_mm", 40.0)
    result = analyse(true_mm, "black", x_mm, **scene)
    assert result.analysis.height is not None, result.analysis.decision.reasons
    assert_honest(result, true_mm, 0.6)


def test_a_mat_turned_8_degrees_is_measured_honestly_or_refused_with_a_reason():
    result = analyse(82.5, "black", 50.0, mat_rotation_deg=8.0)
    if result.analysis.height is None:
        assert result.analysis.decision.reasons[0]
    else:
        assert_honest(result, 82.5, 1.5)
        assert any("degrees" in w for w in result.analysis.height.warnings)


def test_a_spear_partly_off_the_grey_zone_says_so():
    result = analyse(85.0, x_mm=21.0)
    assert result.analysis.height is None
    assert "partly outside the grey zone" in result.analysis.decision.reasons[0]


def test_a_spear_standing_above_the_zone_bottom_says_so():
    result = analyse(85.0, spear_base_mm=114.0)  # base 6 mm above the zone's bottom edge
    assert result.analysis.height is None
    assert "does not reach the bottom" in result.analysis.decision.reasons[0]
