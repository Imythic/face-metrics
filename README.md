# face-metrics

Measures facial symmetry, jawline shape and height from a webcam or a photo, using
OpenCV and MediaPipe.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The MediaPipe models download into `models/` on first run.

## Usage

```
.venv\Scripts\python facecheck.py face                              # webcam
.venv\Scripts\python facecheck.py face --image me.jpg --profile-image me_side.jpg
.venv\Scripts\python facecheck.py height --camera-height-cm 100     # webcam
.venv\Scripts\python facecheck.py height --camera-height-cm 100 --image full_body.jpg
```

With a webcam, each mode averages 30 frames (median). Press `q` to stop early. In face
mode you look straight at the camera first. When the counter finishes, turn your head
to the side until it starts counting again; it needs at least a 45-degree turn. Press
`s` to skip the profile, or pass `--no-profile`. The
results then appear in a window next to the annotated picture. The window stays open
until you press `q` or Esc, or close it. The same view is saved as `face_report.png`
or `height_report.png` next to the script. Add `--no-window` to only save the image.

## How it works

**Symmetry.** MediaPipe's face landmarker gives 478 3D points. The face is mirrored,
with each landmark swapped for its left/right partner, and the mirror image is rigidly
aligned onto the original (Kabsch). A turned head therefore doesn't count as
asymmetry. What's left over is reported per region as a % of the distance between the
pupils. The symmetry index is `100 - 10 x average %`, so 10% or more scores 0. Webcam
frames with the head turned more than 8 degrees are skipped (`--max-turn`).

**Jawline.** Measured from the front:
- jaw width divided by cheekbone width
- chin angle (the angle at the chin between the two jaw corners)
- jaw corner angle on each side
- left/right jaw length difference, measured in 3D

The jaw corner angle is a front-view angle, not the gonial angle used in profile
photos.

**Side profile.** The face model loses track of a face turned a full 90 degrees, so
the app doesn't need you to turn that far. It works out the head's own up, forward and
across directions from the 3D landmarks and turns the face into a true side view. The
iris (about 11.7 mm across in adults) sets the scale in mm. It reports:
- **Jaw angle:** at the jaw corner, between a point in front of the ear and the bottom
  of the chin. The face mesh rounds off the jaw corner, so this reads wider than a true
  bone angle. Use it to compare your own runs, not against published norms.
- **Facial convexity:** the angle at the base of the nose between the brow and the
  chin. 180 degrees is a straight profile.
- **E-line distances:** how far each lip sits from the line between the nose tip and
  the chin, in mm. Negative means behind the line.

**Height.** For a level camera at a known height `h`, an upright person's height is
`h x (y_feet - y_head) / (y_feet - image_centre_row)`. Focal length and distance cancel
out. Feet come from MediaPipe's heel and toe landmarks. The top of the head comes from
the person segmentation mask, so it includes hair.

## Getting accurate results

- **Face:** look straight at the camera in even, front-facing light. Hard shadows
  across the face add false asymmetry.
- **Height:**
  - Put the camera on something stable and level. Any tilt biases the result.
  - Measure `--camera-height-cm` from the floor to the lens.
  - Stand straight with your whole body in frame, feet on the same floor as the
    camera stand.
  - Shoes and hair are included in the result.

The numbers describe landmark geometry only. Landmark noise moves them by a percent or
two between frames, and they say nothing about attractiveness or health.
