import cv2
import numpy as np
import pytest

from me320_sensing.calibration import marker_corners_mm, spear_height_to_sheet_y
from me320_sensing.demo import DEMO_SCENES, FRAME_SIZE, render, sheet_mm_to_sim_px


def test_frames_are_720p_bgr():
    for scene in DEMO_SCENES:
        img = render(scene)
        assert img.shape == (FRAME_SIZE[1], FRAME_SIZE[0], 3)
        assert img.dtype == np.uint8


def test_rendering_is_deterministic_but_noise_varies_per_frame():
    a, b = render("dark-healthy-long", 3), render("dark-healthy-long", 3)
    c = render("dark-healthy-long", 4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    # Only noise differs between frames, not the scene.
    assert np.mean(np.abs(a.astype(int) - c.astype(int))) < 5


def test_required_example_scenes_exist():
    for name in ("board", "dark-healthy-long", "black-short", "nonblack-long", "uncertain"):
        assert name in DEMO_SCENES


def test_board_markers_detected_at_ground_truth_corners():
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(render("board"))
    assert ids is not None and sorted(ids.ravel().tolist()) == [0, 1, 2, 3]
    for c, marker_id in zip(corners, ids.ravel(), strict=True):
        expected = sheet_mm_to_sim_px(marker_corners_mm(int(marker_id)))
        # Same corner order as marker_corners_mm, within ~1 px.
        np.testing.assert_allclose(c.reshape(4, 2), expected, atol=1.5)


def _pixel(img: np.ndarray, x_mm: float, y_mm: float) -> np.ndarray:
    u, v = sheet_mm_to_sim_px(np.array([[x_mm, y_mm]]))[0]
    return img[round(v), round(u)].astype(int)


@pytest.mark.parametrize("name", ["dark-healthy-long", "black-short", "boundary-80"])
def test_black_spear_has_ground_truth_extent(name):
    scene = DEMO_SCENES[name]
    img = render(scene)
    tip_y = spear_height_to_sheet_y(scene.height_mm)
    x = scene.x_mm + 2.5  # right of the glare stripe
    assert _pixel(img, x, tip_y + 2).max() < 80  # just below the tip: dark spear
    assert _pixel(img, x, tip_y - 2).min() > 150  # just above the tip: light backdrop


def test_nonblack_spear_is_green():
    scene = DEMO_SCENES["nonblack-long"]
    b, g, r = _pixel(render(scene), scene.x_mm + 2.5, spear_height_to_sheet_y(50))
    assert g > b + 40 and g > r + 40


def test_spears_appear_at_their_x_position():
    short, long_ = DEMO_SCENES["black-short"], DEMO_SCENES["dark-healthy-long"]
    assert short.x_mm != long_.x_mm
    y = spear_height_to_sheet_y(40)
    assert _pixel(render(short), short.x_mm + 2.5, y).max() < 80
    assert _pixel(render(short), long_.x_mm + 2.5, y).min() > 150  # nothing there
