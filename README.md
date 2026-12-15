# CSE 455 Cube Counting Project

A classical computer vision project for counting red and black cubes in images
against a light background. The current workflow uses a
heuristic cube counting algorithm implemented in the `cube_counter.py` script, and evaluates it across our
dataset using the `evaluate_heuristic.py` script.

## Current workflow

There are currently two ways to use the current heuristic.

### Count cubes in one image

`cube_counter.py` accepts one image path and prints the detected red and black
region counts. OpenCV reads the image in BGR channel order. It will also store the
input image, the annotated image, the masks created of the original image (for red and 
black cube counting) and the edge outline diagrams of the cubes in the original image. 

```bash
cv-venv/bin/python cube_counter.py path/to/image.png
```

Optional outputs can help inspect the heuristic:

```bash
mkdir -p results
cv-venv/bin/python cube_counter.py path/to/image.png \
  --out results/annotated.png \
  --masks results/masks \
  --edges results/edges
```

The command-line options are:

| Option | Default | Purpose |
| --- | ---: | --- |
| `--min-area` | `350` | Reject color-mask components smaller than this many pixels. |
| `--red-saturation` | `70` | Minimum HSV saturation for a pixel to pass the red mask. |
| `--red-value` | `45` | Minimum HSV brightness for a pixel to pass the red mask. |
| `--black-value` | `90` | Maximum HSV brightness for a pixel to pass the black mask. |
| `--out PATH` | none | Save a copy of the image with boxes drawn around accepted regions. |
| `--masks DIR` | none | Save the red and black binary color masks. White pixels passed that color mask. |
| `--edges DIR` | none | Save edge-detection crops for accepted candidate regions. |

Red hue uses OpenCV HSV values from `0` through `12` or `170` through `179`,
because red wraps around zero in HSV. Black is selected mainly by low value
(brightness); hue is not very useful for nearly gray or black pixels.

### Evaluate the heuristic on the dataset

The dataset is expected locally at
`cube_dataset/cubes-counting-database/data/` as Parquet shards. Run:

```bash
cv-venv/bin/python evaluate_heuristic.py
```

`evaluate_heuristic.py` loads each dataset image, converts RGB to BGR, and calls
`cube_counter.count_cubes()` once with its default settings. It compares the
returned red and black counts against the dataset labels. 

The run evaluates all 276 images currently in the local dataset and writes:

- `results/cube-counter-direct/cumulative-exact-counts.png` — cumulative exact
  **red-count** matches split by camera view and layout. The dashed “Target
  correct” line is the number of images evaluated so far; the solid “Heuristic
  correct” line is the number of exact red-count matches so far. X-axis tick
  labels show each image's ground-truth red and black counts as `red|black`.
- `results/cube-counter-direct/predictions.csv` — one row per image with true
  and predicted red/black counts and its camera, layout, noise, and replicate.
- `results/cube-counter-direct/summary.txt` — overall red exact-match rate and
  red mean absolute count error.

The cumulative plot orders images within each panel by true red count, noise
ratio, replicate, and image UID. All noise levels are included. 

## How the heuristic works

`count_cubes()` uses the following steps:

1. Apply a median blur and convert the BGR image to HSV.
2. Threshold pixels into red and black masks. 
3. Clean each mask with morphological closing and opening.
4. Find connected components and reject regions that are too small, touch the
   image border, or have a very elongated bounding box.
5. By default, check candidate regions for straight edges and line
   intersections using Canny edge detection and the Hough line
   transform. Reject components with fewer than two line segments. Moderately
   elongated boxes also need at least two line intersections; very elongated
   boxes were already rejected in step 4. A black component whose center lies
   inside a padded red candidate box is rejected as a likely shadow.
6. When a color has at least three remaining candidates, remove candidates
   smaller than 20% of that color's median candidate area. Count each remaining
   connected component as one candidate region.

The algorithm uses hand-built computer vision rules rather than a trained
classifier. Its color segmentation, filtering, morphology, connected
components, edge detection, and Hough lines connect to classical CV topics in
the [CSE 455 lecture notes](https://courses.cs.washington.edu/courses/cse455/26au/notes.html).

## Dataset

The local dataset contains red and black count labels and images with spread,
clustered, and stacked layouts from nadir and side camera views. Dataset
Parquet shards are ignored by Git because they are downloaded data files; keep
them in the expected local directory to run the evaluation. The dataset source
is the [Cubes Counting Database on Hugging Face](https://huggingface.co/datasets/szymmon/cubes-counting-database).
Download the dataset from there.

## Dependencies

The current scripts use Python, OpenCV, NumPy, Matplotlib, and Hugging Face
`datasets`. Create the local project environment and install them with:

```bash
python3 -m venv cv-venv
cv-venv/bin/python -m pip install opencv-python numpy matplotlib datasets
```

## Synthetic cube images

The Blender file recreates train rows 6 and 7, the overhead and side photos of the same toss with five red cubes and three black cubes. One scene holds the cubes, tabletop, lights, and both cameras. Set the timeline to frame 1 for **Overhead (Nadir)** or frame 100 for **Side**. Press `F12` to render the selected view. Dimensions are relative to a unit cube body and estimated from the photographs. [Source dataset](https://huggingface.co/datasets/szymmon/cubes-counting-database)

[Blender file](synthetic_cubes/cube-counting.blend) · [Overhead render](synthetic_cubes/nadir-render.png) · [Side render](synthetic_cubes/side-render.png)

Both views and batch renders use the **Camera Red and Bloom** scene effect in Blender 5.3. In the Properties editor, open **Compositor → Scene Effects** to adjust **Bloom**, **Image Softness**, **Red Gain**, **Red Saturation**, or **Edge Sharpening**. **Image Softness** applies Gaussian blur to the full frame independently of the red bloom. Its radius is expressed in pixels at 1080p and scales with render height. The overhead camera uses a small amount of edge sharpening. Use **Color Management → Exposure** to adjust brightness. These settings are keyed at the camera markers. Hover over a setting and press `I` at its marker frame to save the adjustment for that camera.

Both cameras share the **Diffuse key** area light and the tabletop materials. Adjust the light’s size to change the shadow softness and the foam material’s roughness to change its sheen. In the red plastic material, **First Diffuse Bounce Gain** controls the strength of the red bounce aimed toward the cast shadows.

Use `--layout spread` for cubes scattered across the table, `--layout clustered` for a compact group on the table, or `--layout stacked` for a pile with upright towers, connected rows lying sideways, and shorter, loose stacks. The upright towers and sideways rows can each contain up to five cubes, and either can rest on a loose cube when there is room. `--layout mixed` cycles through the three patterns. Spread is the default.

Run this command from the repository root to render 20 layouts from both cameras with count labels.

```sh
blender --background synthetic_cubes/cube-counting.blend \
  --python-exit-code 1 --python synthetic_cubes/generate_dataset.py -- \
  --out synthetic-output --images 20 --seed 455 --layout mixed --view both
```

On macOS, use `/Applications/Blender.app/Contents/MacOS/Blender` if `blender` is unavailable in your shell. The output directory must be new or empty. Each image has an entry in `labels.csv` with its layout, red count, black count, and camera position. With `--view both`, each pair shares a `scene_id` so you can keep the pair together when splitting the dataset. Use `--view side` for side images only or omit `--view` for overhead images. Use `--red 5 --black 3` to fix the counts or `--percent 50` for a faster preview.

Use `--cache-refresh-scenes 25` to reuse Cycles render data within groups of 25 layouts. The cache resets before each group, keeping both views of a layout together. Caching is off by default. On Blender builds affected by a Cycles material bug, smaller groups limit how long the cache is reused, and the failure can still occur within a group. [Blender issue #166795](https://projects.blender.org/blender/blender/issues/166795)

The camera optics are fitted to the 1920 × 1080 reference pair using the C920's 3.67 mm lens and effective sensor widths estimated from each view. The stored reference pair uses lossless PNG, which is the default output. Add `--format viewer-jpeg` for the Hugging Face preview compression settings, JPEG quality 75 with 4:2:0 chroma subsampling.

Add `--exposure-ev -0.5 1.7` to vary exposure by −0.5 to +1.7 stops relative to each camera’s saved exposure. Each camera samples its own offset for each toss using the batch seed. The `exposure_ev` column in `labels.csv` records the final exposure setting. Pass the same value twice for a fixed offset.

To generate positions without Blender, run the same script in Python.

```sh
python3 synthetic_cubes/generate_dataset.py --positions-only \
  --out synthetic-positions --images 20 --seed 455 --layout mixed
```

`layouts.jsonl` is written in either mode. Each line describes one toss and gives the color, world position `[x, y, z]`, and rotation quaternion `[w, x, y, z]` of every cube. A cube body edge is one Blender unit. Using the same seed and layout options produces the same poses in both modes.

To get camera-relative positions and pixel centers from an existing layout file, run Blender with the same scene and render scale used for the images.

```sh
blender --background synthetic_cubes/cube-counting.blend \
  --python-exit-code 1 --python synthetic_cubes/project_positions.py -- \
  --layouts synthetic-output/layouts.jsonl --out cube-positions.jsonl
```

Each row describes one `scene_id` and `camera_position`. Cube indices are zero-based and shared across views. Camera axes point right, down, and forward in Blender units. Pixel coordinates are measured from the top-left corner. Use `--view nadir` or `--view side` for a single camera and pass the generator's `--percent` if the images were rendered at a reduced scale.

## Vision-language cube counting

Qwen3-VL 8B Instruct counts red cubes independently in each image, ignoring black
cubes. Evaluation covers all 276 real benchmark photos, with unrestricted and
label-restricted output modes and no task-specific training.

Use the [Colab notebook](notebooks/red_cube_counting.ipynb) with a T4 GPU.
See [setup, command-line usage, and outputs](frontier/README.md).
