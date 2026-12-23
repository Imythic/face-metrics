"""Pure geometry for facial symmetry, jawline and height. No camera or MediaPipe code here."""
import numpy as np

# Mirrored landmark pairs in MediaPipe's 478-point face mesh: (person's right, person's left).
PAIRS = {
    "eyes": [(33, 263), (133, 362), (159, 386), (145, 374), (468, 473)],
    "brows": [(70, 300), (105, 334), (107, 336)],
    "nose": [(98, 327), (129, 358)],
    "mouth": [(61, 291), (37, 267), (84, 314)],
    "cheeks": [(234, 454), (93, 323)],
    "jaw": [(132, 361), (58, 288), (172, 397), (136, 365), (150, 379),
            (149, 378), (176, 400), (148, 377)],
}
# Landmarks that sit on the face's vertical centre line.
MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 18, 200, 199, 175, 152]

# Jaw contour from the jaw corner down to the chin (152), for each side.
JAW_RIGHT = [172, 136, 150, 149, 176, 148, 152]
JAW_LEFT = [397, 365, 379, 378, 400, 377, 152]

IRIS_RIGHT, IRIS_LEFT = 468, 473
IRIS_RING_RIGHT = [469, 470, 471, 472]  # right, top, left, bottom edge of the right iris
IRIS_MM = 11.7  # adult iris diameter varies little between people, so it sets the scale
CHIN = 152

# Midline candidates for profile points; the most forward one in side view is used.
NOSE_TIP = [1, 4]
UPPER_LIP = [0, 11, 12, 13]
LOWER_LIP = [14, 15, 16, 17]
SOFT_CHIN = [18, 200, 199, 175, 152]
GLABELLA, SUBNASALE = 9, 2
# Jaw corner and a point in front of the ear (top of the jaw's back edge), each side.
# The face mesh rounds off the jaw corner, so angles from it read wider than true bone angles.
GONION = (172, 397)
RAMUS = (127, 356)


def _kabsch(src, dst):
    """Rotation R and translation t that best map src onto dst (R @ p + t)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0] * (src.shape[1] - 1) + [d]) @ u.T
    return r, cd - r @ cs


def symmetry(pts):
    """Compare the face with its own mirror image.

    pts: (478, 3) landmarks in pixel units (x, y, z all scaled by image width/height).
    The mirrored face is rigidly aligned onto the original, so a turned head does not
    count as asymmetry. Distances are reported as % of the distance between the pupils.
    """
    pts = np.asarray(pts, dtype=float)
    rows, partners, groups = [], [], []
    for name, pairs in PAIRS.items():
        for a, b in pairs:
            rows += [a, b]
            partners += [b, a]
            groups += [name, name]
    rows += MIDLINE
    partners += MIDLINE
    groups += ["midline"] * len(MIDLINE)

    original = pts[rows]
    mirrored = pts[partners] * np.array([-1.0, 1.0, 1.0])
    r, t = _kabsch(mirrored, original)
    residual = np.linalg.norm(mirrored @ r.T + t - original, axis=1)

    ipd = np.linalg.norm(pts[IRIS_RIGHT] - pts[IRIS_LEFT])
    pct = residual / ipd * 100
    groups = np.array(groups)
    by_region = {name: float(pct[groups == name].mean()) for name in PAIRS}
    overall = float(pct[groups != "midline"].mean())
    # Mirroring and re-aligning a face turned by angle a needs a rotation of about 2a.
    turn_deg = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))) / 2)
    return {
        "overall_asymmetry_pct": overall,
        # 0% asymmetry -> 100; 10% of pupil distance or more -> 0.
        "symmetry_index": float(np.clip(100 - overall * 10, 0, 100)),
        "regions_pct": by_region,
        "head_turn_deg": turn_deg,
    }


def _angle(at, a, b):
    v1, v2 = a - at, b - at
    cos = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _path_length(pts, idx):
    return float(np.linalg.norm(np.diff(pts[idx], axis=0), axis=1).sum())


def jawline(pts):
    """Jaw measurements. Angles and widths are in the image plane after removing head tilt;
    jaw lengths are 3D so a slightly turned head does not make one side look shorter."""
    pts3d = np.asarray(pts, dtype=float)
    right_len = _path_length(pts3d, JAW_RIGHT)
    left_len = _path_length(pts3d, JAW_LEFT)

    pts = pts3d[:, :2]
    # Rotate so the eye line is horizontal.
    dx, dy = pts[IRIS_LEFT] - pts[IRIS_RIGHT]
    c, s = np.cos(-np.arctan2(dy, dx)), np.sin(-np.arctan2(dy, dx))
    pts = pts @ np.array([[c, -s], [s, c]]).T

    cheek_w = np.linalg.norm(pts[234] - pts[454])
    jaw_w = np.linalg.norm(pts[172] - pts[397])
    return {
        "jaw_to_cheek_width_ratio": float(jaw_w / cheek_w),
        "chin_angle_deg": _angle(pts[CHIN], pts[172], pts[397]),
        "jaw_corner_angle_right_deg": _angle(pts[172], pts[93], pts[148]),
        "jaw_corner_angle_left_deg": _angle(pts[397], pts[323], pts[377]),
        "jaw_length_difference_pct": float(abs(right_len - left_len) / max(right_len, left_len) * 100),
    }


def face_axes(pts):
    """Unit axes fixed to the head: across the face, up the face, and out of the face."""
    right = [a for pairs in PAIRS.values() for a, _ in pairs]
    left = [b for pairs in PAIRS.values() for _, b in pairs]
    across = (pts[left] - pts[right]).mean(axis=0)
    across /= np.linalg.norm(across)
    up = pts[10] - pts[CHIN]
    up -= (up @ across) * across
    up /= np.linalg.norm(up)
    out = np.cross(across, up)
    if (pts[NOSE_TIP[0]] - pts.mean(axis=0)) @ out < 0:
        out = -out
    return across, up, out


def head_yaw(pts):
    """Degrees the head is turned away from the camera (0 = facing it, 90 = side on).

    MediaPipe's z grows away from the camera, so "towards the camera" is -z.
    """
    _, _, out = face_axes(np.asarray(pts, dtype=float))
    return float(np.degrees(np.arctan2(abs(out[0]), -out[2])))


def _signed_distance(a, b, p):
    """Distance of p from line a->b in side view; positive means in front of the line."""
    d = b - a
    return float((d[0] * (p - a)[1] - d[1] * (p - a)[0]) / np.linalg.norm(d))


def profile_points(pts):
    """Side-view (forward, up) coordinates and the landmark chosen for each profile point."""
    pts = np.asarray(pts, dtype=float)
    _, up, out = face_axes(pts)
    centred = pts - pts.mean(axis=0)
    side = np.stack([centred @ out, centred @ up], axis=1)

    def most_forward(idx):
        return idx[int(np.argmax(side[idx, 0]))]

    chosen = {
        "nose_tip": most_forward(NOSE_TIP),
        "upper_lip": most_forward(UPPER_LIP),
        "lower_lip": most_forward(LOWER_LIP),
        "chin": most_forward(SOFT_CHIN),
        "glabella": GLABELLA,
        "subnasale": SUBNASALE,
    }
    return side, chosen


def profile(pts):
    """Side-profile measurements from the 3D landmarks, turned to a true side view.

    Jaw angle: angle at the jaw corner between the back of the jaw and the chin bottom.
    Facial convexity: angle at the base of the nose between brow and chin (180 = flat).
    E-line: distance of each lip from the line nose tip -> chin, in mm (negative = behind).
    """
    pts = np.asarray(pts, dtype=float)
    side, p = profile_points(pts)
    ring = pts[IRIS_RING_RIGHT]
    iris = (np.linalg.norm(ring[0] - ring[2]) + np.linalg.norm(ring[1] - ring[3])) / 2
    mm = IRIS_MM / iris

    gonion = side[list(GONION)].mean(axis=0)
    ramus = side[list(RAMUS)].mean(axis=0)
    nose, chin = side[p["nose_tip"]], side[p["chin"]]
    return {
        "jaw_angle_deg": _angle(gonion, ramus, side[CHIN]),
        "facial_convexity_deg": _angle(side[p["subnasale"]], side[p["glabella"]], chin),
        "upper_lip_to_eline_mm": _signed_distance(nose, chin, side[p["upper_lip"]]) * mm,
        "lower_lip_to_eline_mm": _signed_distance(nose, chin, side[p["lower_lip"]]) * mm,
    }


def height_from_level_camera(y_head, y_feet, image_h, camera_height_cm, cy=None):
    """Height of a person standing upright, seen by a level (not tilted) camera.

    For a level pinhole camera at height h, a point at height Y and distance Z appears at
    row cy + f(h - Y)/Z. Taking feet (Y=0) and head (Y=H) gives
    H = h * (y_feet - y_head) / (y_feet - cy), with no need to know f or Z.
    """
    cy = image_h / 2 if cy is None else cy
    if y_feet <= cy:
        raise ValueError("Feet must be below the middle of the image: lower the camera "
                         "or step back.")
    return camera_height_cm * (y_feet - y_head) / (y_feet - cy)


def summarize(results):
    """Median of each numeric field across frames (nested one level for regions)."""
    out = {}
    for key, val in results[0].items():
        if isinstance(val, dict):
            out[key] = {k: float(np.median([r[key][k] for r in results])) for k in val}
        else:
            out[key] = float(np.median([r[key] for r in results]))
    return out
