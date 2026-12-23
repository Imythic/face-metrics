import numpy as np
import pytest

import metrics


def symmetric_face(seed=0):
    """Random 478 points where every mirrored pair and the midline are exactly symmetric."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-50, 50, size=(478, 3))
    for a, b in sum(metrics.PAIRS.values(), []):
        pts[a, 0] = -abs(pts[a, 0])
        pts[b] = pts[a] * [-1, 1, 1]
    pts[metrics.MIDLINE, 0] = 0
    pts[metrics.IRIS_RIGHT] = [-30, 0, 0]
    pts[metrics.IRIS_LEFT] = [30, 0, 0]
    # Image axes: y points down, z points away from the camera. Forehead up, nose forward.
    pts[10] = [0, -100, 0]
    pts[152] = [0, 100, 0]
    pts[1] = [0, 0, -80]
    return pts


def rotation_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_perfectly_symmetric_face_scores_100():
    r = metrics.symmetry(symmetric_face())
    assert r["overall_asymmetry_pct"] == pytest.approx(0, abs=1e-9)
    assert r["symmetry_index"] == pytest.approx(100)


def test_turned_head_is_not_counted_as_asymmetry():
    pts = symmetric_face() @ rotation_y(15).T + [200, 100, 0]
    r = metrics.symmetry(pts)
    assert r["overall_asymmetry_pct"] == pytest.approx(0, abs=1e-9)
    assert r["head_turn_deg"] == pytest.approx(15, abs=0.01)


def test_moving_one_mouth_corner_shows_up_in_mouth_region():
    pts = symmetric_face()
    pts[291, 1] += 6  # 10% of the 60-unit pupil distance
    r = metrics.symmetry(pts)
    assert max(r["regions_pct"], key=r["regions_pct"].get) == "mouth"
    assert r["symmetry_index"] < 100


def test_jaw_lengths_equal_on_symmetric_face():
    r = metrics.jawline(symmetric_face())
    assert r["jaw_length_difference_pct"] == pytest.approx(0, abs=1e-9)
    assert r["jaw_corner_angle_right_deg"] == pytest.approx(r["jaw_corner_angle_left_deg"])


def test_jaw_lengths_unaffected_by_head_turn():
    r = metrics.jawline(symmetric_face() @ rotation_y(15).T)
    assert r["jaw_length_difference_pct"] == pytest.approx(0, abs=1e-9)


def test_head_yaw_matches_rotation():
    assert metrics.head_yaw(symmetric_face()) == pytest.approx(0, abs=1e-6)
    for deg in (30, 60, 80):
        assert metrics.head_yaw(symmetric_face() @ rotation_y(deg).T) == pytest.approx(deg)


def test_profile_same_from_front_and_side():
    front = metrics.profile(symmetric_face())
    side = metrics.profile(symmetric_face() @ rotation_y(70).T + [300, 50, 10])
    for key in front:
        assert side[key] == pytest.approx(front[key])


def test_jaw_angle_in_side_view():
    pts = symmetric_face()
    # Forward is -z and up is -y in image axes.
    pts[list(metrics.RAMUS)] = [[-40, -20, 20], [40, -20, 20]]
    pts[list(metrics.GONION)] = [[-40, 40, 20], [40, 40, 20]]
    pts[152] = [0, 100, 0]
    ramus, chin = np.array([0, 60]), np.array([20, -60])  # from the jaw corner, (forward, up)
    expected = np.degrees(np.arccos(ramus @ chin / np.linalg.norm(ramus) / np.linalg.norm(chin)))
    assert metrics.profile(pts)["jaw_angle_deg"] == pytest.approx(expected)


def project(height_cm, distance_cm, camera_cm, f=1000, cy=540):
    return cy + f * (camera_cm - height_cm) / distance_cm


def test_height_recovered_for_any_distance_and_focal_length():
    for distance, f in [(250, 900), (400, 1500)]:
        y_head = project(178, distance, 100, f)
        y_feet = project(0, distance, 100, f)
        assert metrics.height_from_level_camera(y_head, y_feet, 1080, 100) == pytest.approx(178)


def test_height_rejects_feet_above_centre():
    with pytest.raises(ValueError):
        metrics.height_from_level_camera(100, 500, 1080, 100)
