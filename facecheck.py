"""Measure facial symmetry, jawline shape and height from a webcam or a photo.

    python facecheck.py face                              # webcam: front, then turn to the side
    python facecheck.py face --image me.jpg --profile-image me_side.jpg
    python facecheck.py height --camera-height-cm 100     # webcam, stand back, full body in view
    python facecheck.py height --camera-height-cm 100 --image me_full.jpg

Results appear in a window next to the annotated picture. Press q, Esc or close the
window to exit.
"""
import argparse
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import metrics

HERE = Path(__file__).parent
WINDOW = "facecheck"
FONT = cv2.FONT_HERSHEY_SIMPLEX
MODELS = {
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
    "pose": ("pose_landmarker_heavy.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"),
}
# Pose landmarks for heels and toes (both feet).
FEET = [29, 30, 31, 32]
# Minimum head turn for a side-profile frame. The face model loses track near 90 degrees,
# so the landmarks are turned to a true side view in metrics.profile.
SIDE_MIN_TURN = 45
# Text styles for the results panel: font scale, BGR colour, thickness, line spacing.
STYLES = {
    "title": (0.9, (255, 255, 255), 2, 42),
    "head": (0.65, (0, 200, 255), 2, 36),
    "text": (0.55, (230, 230, 230), 1, 26),
    "note": (0.48, (160, 160, 160), 1, 24),
    "warn": (0.55, (80, 80, 255), 1, 26),
}


def model_path(kind):
    name, url = MODELS[kind]
    path = HERE / "models" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return str(path)


def frames(image, camera):
    """Yield BGR frames: the photo once, or webcam frames until the caller stops."""
    if image:
        frame = cv2.imread(image)
        if frame is None:
            raise SystemExit(f"Could not read image {image}")
        yield frame
        return
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera stopped sending frames")
            yield cv2.flip(frame, 1)
    finally:
        cap.release()


def to_mp(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def show_live(frame, text, live, hint="q to quit"):
    """Show a webcam frame with a status line. Returns the key pressed, if any."""
    if not live:
        return None
    cv2.putText(frame, text, (10, 30), FONT, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, hint, (10, 60), FONT, 0.6, (0, 255, 255), 1)
    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1) & 0xFF
    return chr(key) if key != 255 else None


def report_image(pictures, lines, panel_w=470, picture_h=640):
    """The annotated pictures side by side with a results panel on their right."""
    pictures = [cv2.resize(p, (round(p.shape[1] * picture_h / p.shape[0]), picture_h))
                for p in pictures]
    h = max(picture_h, 40 + sum(STYLES[s][3] for _, s in lines))
    panel = np.full((h, panel_w, 3), 32, np.uint8)
    y = 40
    for text, style in lines:
        size, colour, thick, step = STYLES[style]
        cv2.putText(panel, text, (18, y), FONT, size, colour, thick, cv2.LINE_AA)
        y += step
    picture = np.zeros((h, sum(p.shape[1] for p in pictures), 3), np.uint8)
    picture[:picture_h] = np.hstack(pictures)
    return np.hstack([picture, panel])


def show_until_closed(img):
    # Shrink to fit a laptop screen; the saved report keeps full size.
    scale = min(1.0, 1400 / img.shape[1], 800 / img.shape[0])
    img = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    cv2.imshow(WINDOW, img)
    while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def capture(detector, source, live, side, needed, min_turn, max_turn):
    """Collect measurements from frames where the head is turned between min and max degrees.

    Returns (results, (frame, landmarks) of the last used frame, last frame seen, key pressed).
    """
    results, shot, seen, key = [], None, None, None
    prompt = "Turn your head to the side" if side else "Look straight at the camera"
    for frame in source:
        seen = frame.copy()
        h, w = frame.shape[:2]
        found = detector.detect(to_mp(frame)).face_landmarks
        if found:
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in found[0]])
            yaw = metrics.head_yaw(pts)
            if min_turn <= yaw <= max_turn:
                if side:
                    results.append({**metrics.profile(pts), "turn_deg": yaw})
                else:
                    results.append({**metrics.symmetry(pts), **metrics.jawline(pts), "turn_deg": yaw})
                shot = (frame.copy(), pts)
            status = f"{prompt}: {len(results)}/{needed}  (turn {yaw:.0f} deg)"
            for i in sum(map(list, sum(metrics.PAIRS.values(), [])), []):
                cv2.circle(frame, tuple(pts[i, :2].astype(int)), 2, (0, 255, 0), -1)
        else:
            status = f"{prompt}: no face found"
        key = show_live(frame, status, live, "s to skip, q to quit" if side else "q to quit")
        if key in ("q", "s") or len(results) >= needed:
            break
    return results, shot, seen, key


def run_face(args):
    detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face")), num_faces=1))
    live = not args.image
    webcam = frames(None, args.camera) if live else None

    any_turn = 0, 180
    front_turn = any_turn if args.image else (0, args.max_turn)
    results, front_shot, seen, key = capture(
        detector, webcam or frames(args.image, None), live, False, args.frames, *front_turn)
    if not results:
        return [seen], [("No usable face found", "title"),
                        ("Face the camera straight on", "text"),
                        ("in even light, then try again.", "text")]

    side_results, side_shot = [], None
    if live and key != "q" and not args.no_profile:
        side_results, side_shot, _, _ = capture(
            detector, webcam, live, True, args.frames, SIDE_MIN_TURN, 180)
    elif args.profile_image:
        side_results, side_shot, _, _ = capture(
            detector, frames(args.profile_image, None), False, True, 1, *any_turn)
    if webcam:
        webcam.close()

    r = metrics.summarize(results)
    draw_face(*front_shot)
    pictures = [front_shot[0]]
    lines = [("Face report", "title"),
             (f"Frames used: {len(results)} front, {len(side_results)} side", "note")]
    if r["turn_deg"] > args.max_turn:
        lines.append((f"Head turned ~{r['turn_deg']:.0f} deg: less reliable", "warn"))
    lines += [("Symmetry", "head"),
              (f"Symmetry index   {r['symmetry_index']:.0f} / 100", "text"),
              (f"Avg asymmetry    {r['overall_asymmetry_pct']:.1f}% of pupil gap", "text")]
    for name, pct in sorted(r["regions_pct"].items(), key=lambda kv: -kv[1]):
        lines.append((f"   {name:<8} {pct:5.1f}%", "text"))
    lines += [("Jawline (front view)", "head"),
              (f"Jaw / cheekbone width   {r['jaw_to_cheek_width_ratio']:.2f}", "text"),
              (f"Chin angle              {r['chin_angle_deg']:.0f} deg", "text"),
              ("   smaller = more V-shaped", "note"),
              (f"Jaw corner angle R/L    {r['jaw_corner_angle_right_deg']:.0f} / "
               f"{r['jaw_corner_angle_left_deg']:.0f} deg", "text"),
              (f"Jaw length diff L/R     {r['jaw_length_difference_pct']:.1f}%", "text")]

    if side_results:
        s = metrics.summarize(side_results)
        draw_profile(*side_shot)
        pictures.append(side_shot[0])
        lines += [("Side profile", "head"),
                  (f"Head turn captured      {s['turn_deg']:.0f} deg", "note"),
                  (f"Jaw angle (approx.)     {s['jaw_angle_deg']:.0f} deg", "text"),
                  ("   smaller = sharper corner; reads", "note"),
                  ("   wider than a true bone angle", "note"),
                  (f"Facial convexity        {s['facial_convexity_deg']:.0f} deg", "text"),
                  ("   180 = straight brow-nose-chin", "note"),
                  (f"Upper lip to E-line     {s['upper_lip_to_eline_mm']:+.1f} mm", "text"),
                  (f"Lower lip to E-line     {s['lower_lip_to_eline_mm']:+.1f} mm", "text"),
                  ("   E-line runs nose tip to chin;", "note"),
                  ("   negative = lip behind it", "note")]
    elif live and not args.no_profile:
        lines.append(("Side profile skipped", "warn"))
    lines.append(("Geometry only, varies 1-2% per run.", "note"))
    return pictures, lines


def draw_face(frame, pts):
    xy = pts[:, :2].astype(int)
    mid = xy[metrics.MIDLINE]
    cv2.polylines(frame, [mid], False, (255, 255, 0), 1)
    for side in (metrics.JAW_RIGHT, metrics.JAW_LEFT):
        cv2.polylines(frame, [xy[side]], False, (0, 165, 255), 2)
    for a, b in sum(metrics.PAIRS.values(), []):
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (0, 255, 0), 1)


def draw_profile(frame, pts):
    """Mark the jaw angle on the side nearer the camera, and the E-line."""
    xy = pts[:, :2].astype(int)
    near = 0 if pts[metrics.GONION[0], 2] < pts[metrics.GONION[1], 2] else 1
    jaw = [metrics.RAMUS[near], metrics.GONION[near], metrics.CHIN]
    cv2.polylines(frame, [xy[jaw]], False, (0, 165, 255), 2)
    _, p = metrics.profile_points(pts)
    cv2.line(frame, tuple(xy[p["nose_tip"]]), tuple(xy[p["chin"]]), (255, 255, 0), 2)
    for name in ("upper_lip", "lower_lip", "glabella", "subnasale"):
        cv2.circle(frame, tuple(xy[p[name]]), 4, (0, 255, 0), -1)


def run_height(args):
    detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("pose")),
        num_poses=1, output_segmentation_masks=True))
    heights, seen, last = [], None, None
    for frame in frames(args.image, args.camera):
        seen = frame.copy()
        h, w = frame.shape[:2]
        res = detector.detect(to_mp(frame))
        status = "step back until your whole body is visible"
        if res.pose_landmarks:
            lms = res.pose_landmarks[0]
            if min(lms[i].visibility for i in FEET) > 0.5:
                y_feet = max(lms[i].y for i in FEET) * h
                # The person mask includes hair, which landmarks stop short of.
                rows = np.where((res.segmentation_masks[0].numpy_view() > 0.5).any(axis=1))[0]
                if len(rows):
                    y_head = float(rows.min())
                    try:
                        heights.append(metrics.height_from_level_camera(
                            y_head, y_feet, h, args.camera_height_cm))
                        last = (frame.copy(), y_head, y_feet)
                        status = f"captured {len(heights)}/{args.frames}  {heights[-1]:.0f} cm"
                    except ValueError as e:
                        status = str(e)
        if show_live(frame, status, not args.image) == "q" or len(heights) >= args.frames:
            break
    if not heights:
        return [seen], [("Could not measure", "title"), *wrap(status[0].upper() + status[1:] + ".")]

    cm = float(np.median(heights))
    feet, inches = divmod(cm / 2.54, 12)
    frame, y_head, y_feet = last
    w = frame.shape[1]
    for y, colour in ((y_head, (0, 255, 0)), (y_feet, (0, 0, 255)), (frame.shape[0] / 2, (255, 255, 0))):
        cv2.line(frame, (0, int(y)), (w, int(y)), colour, 2)
    return [frame], [("Height report", "title"),
                   (f"Frames used: {len(heights)}", "note"),
                   ("Estimated height", "head"),
                   (f"{cm:.0f} cm   ({int(feet)} ft {inches:.1f} in)", "title"),
                   ("Lines on the picture", "head"),
                   ("green  top of head (incl. hair)", "text"),
                   ("red    feet", "text"),
                   ("cyan   image centre", "text"),
                   ("Includes hair and shoes. Needs a level", "note"),
                   ("camera and its lens height measured", "note"),
                   ("from the floor.", "note")]


def wrap(text, width=36):
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append((line, "text"))
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [(line, "text")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["face", "height"])
    p.add_argument("--image", help="use a photo instead of the webcam")
    p.add_argument("--profile-image", help="side-profile photo to go with --image (face mode)")
    p.add_argument("--no-profile", action="store_true", help="skip the webcam side-profile step")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--frames", type=int, default=30, help="webcam frames to average (default 30)")
    p.add_argument("--max-turn", type=float, default=8,
                   help="ignore frames with the head turned more than this many degrees")
    p.add_argument("--camera-height-cm", type=float,
                   help="height of the camera lens above the floor (needed for height)")
    p.add_argument("--no-window", action="store_true", help="only save the report image")
    args = p.parse_args()
    if args.mode == "height" and not args.camera_height_cm:
        p.error("height mode needs --camera-height-cm")

    pictures, lines = (run_height if args.mode == "height" else run_face)(args)
    img = report_image(pictures, lines)
    out = HERE / f"{args.mode}_report.png"
    cv2.imwrite(str(out), img)
    print(f"Saved {out}")
    if not args.no_window:
        show_until_closed(img)


if __name__ == "__main__":
    main()
