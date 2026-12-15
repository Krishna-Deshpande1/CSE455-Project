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
