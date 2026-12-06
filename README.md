# CSE455 Project

CSE 455 AU 26 course project: a small classical computer vision baseline for
counting visible red and black cubes in images with a light background.

## Setup and run

Install Python dependencies (a virtual environment is recommended):

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install opencv-python numpy
```

Run the counter with an image path. The image argument is required; all options
are optional:

```bash
python cube_counter.py path/to/image.png \\
  --out annotated.png \\
  --masks debug-masks
```

The program prints a count and one line of measurements for each accepted
region, for example:

```text
red=5 black=3 total=8
red   bbox=(420, 570, 100, 84) area=4210 confidence=0.90
```

`bbox` is `(x, y, width, height)` in pixels. `area` is the number of pixels in
the color region. The hand-built `confidence` value is a rough shape score, not
a probability and is not currently used to accept or reject detections.

## Command-line options

| Option | Default | Purpose |
| --- | ---: | --- |
| `--min-area` | `350` | Discard connected regions smaller than this many pixels. Increase to filter specks; lower it for smaller/farther cubes. |
| `--red-saturation` | `70` | Minimum HSV saturation for red pixels. Increase to reject pale regions; lower for muted red under dim or washed-out lighting. |
| `--red-value` | `45` | Minimum HSV brightness for red pixels. Helps ignore very dark red pixels and shadows. |
| `--black-value` | `90` | Maximum HSV brightness for black pixels. Lower it to reject gray shadows; increase it if black cubes are too dim to pass. |
| `--out PATH` | no file | Save an image with a rectangle and color label for each detection. |
| `--masks DIR` | no files | Save `red_mask.png` and `black_mask.png` in this directory. White pixels passed the color threshold; black pixels did not. |

Red hue is also used, but its range is currently fixed in the code: OpenCV hue
values from `0` through `12` or `170` through `179`. Red wraps around zero in
HSV, so two ranges are needed. Black is selected mainly by low brightness;
hue is unreliable for nearly gray/black pixels. Thresholds are applied per
pixel before morphology and region filtering.

Example for the sample image:

```bash
python cube_counter.py sample-image.png \\
  --min-area 350 --black-value 90 \\
  --out annotated-sample.png --masks sample-masks
```

Inspect the annotated image and masks after changing thresholds. A color mask
can reveal which pixel rule caused a false detection. The `.gitignore` excludes
the local sample images, generated annotated images, mask folders, and common
Python/editor clutter so debug artifacts do not get committed by accident.

## How the heuristic works

1. OpenCV reads the image as BGR. A 5-pixel median filter suppresses isolated
   noise while retaining many boundaries.
2. The image is converted to HSV. Red pixels need a red hue, enough saturation,
   and a minimum brightness. Black pixels need low brightness.
3. Binary masks are cleaned using morphological closing (fill small gaps) and
   opening (remove small specks).
4. Connected-component analysis groups adjacent matching pixels. Components
   smaller than `--min-area` or with an extremely elongated bounding box are
   dropped.
5. Remaining components are counted by color and returned with bounding boxes,
   areas, and the rough confidence-like score.

This draws on low-level vision ideas in the course notes: color spaces and
thresholding, image filtering, morphology, and connected regions. See the
[lecture notes index](https://courses.cs.washington.edu/courses/cse455/26au/notes.html),
[Color and Texture](https://courses.cs.washington.edu/courses/cse455/26au/notes/2_Color_Texture_FIN_26.pdf),
and [Filters](https://courses.cs.washington.edu/courses/cse455/26au/notes/4_Filters_26.pdf).

## Assumptions and limitations

- Captures have a mostly light background, reasonably stable lighting, and
  cubes large enough to exceed the pixel-area threshold.
- Thresholds depend on camera exposure, white balance, resolution, and distance.
  `--min-area` is measured in pixels, so it must be revisited when scale changes.
- Dark shadows, tape, and other dark objects can pass the black mask. The current
  sample setup demonstrates this: inspect the black mask and use a consistent
  crop or region of interest to keep irrelevant edges out.
- Touching cubes of the same color may merge into one component. This baseline
  does not split merged regions or reason about object shape in 3D.
- A single view cannot count hidden cubes in a stack. For stacked arrangements,
  use another calibrated view or add explicit geometry/occlusion reasoning.

This is a starting point for experimentation, not a robust counter for arbitrary
scenes. Check the debug outputs against known counts when changing the setup.
