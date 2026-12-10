# CSE 455 Cube Counting Project

A classical computer vision project for counting red and black cubes in images
with a mostly light background. The current workflow uses the hand-built
heuristic in `cube_counter.py` and evaluates it across the local cube-counting
dataset with `evaluate_heuristic.py`.

## Current workflow

There are two ways to use the current heuristic.

### Count cubes in one image

`cube_counter.py` accepts one image path and prints the detected red and black
region counts. OpenCV reads the image in BGR channel order.

```bash
cv-venv/bin/python cube_counter.py path/to/image.png
```

Optional outputs can help inspect the heuristic:

```bash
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
returned red and black counts against the dataset labels. It does not apply
area correction, calibration, model training, or cross-validation.

The run evaluates all 276 images currently in the local dataset and writes:

- `results/cube-counter-direct/cumulative-exact-counts.png` — cumulative exact
  matches split by camera view, layout, and cube color. The dashed “Possible”
  line is the number of images evaluated so far; the solid “Correct” line is
  the number of exact count matches so far.
- `results/cube-counter-direct/predictions.csv` — one row per image with true
  and predicted red/black counts and its camera, layout, noise, and replicate.
- `results/cube-counter-direct/summary.txt` — overall exact-match rates and
  mean absolute count error for red and black.

The cumulative plot orders images within each panel by true color count, noise
ratio, replicate, and image UID. All noise levels are included. Since the
heuristic is run directly on every image and is not trained or calibrated on a
separate split, these results describe performance on this dataset; they are
not a held-out estimate of generalization.

## How the heuristic works

`count_cubes()` uses the following steps:

1. Apply a median blur and convert the BGR image to HSV.
2. Threshold pixels into red and black masks. Red uses hue, saturation, and
   brightness; black uses low brightness and a saturation limit.
3. Clean each mask with morphological closing and opening.
4. Find connected components and reject regions that are too small, touch the
   image border, or have a very elongated bounding box.
5. By default, check candidate regions for straight edges and line
   intersections using Canny edge detection and the probabilistic Hough line
   transform. Reject components with insufficient geometric evidence. A
   nearby black component whose center lies inside a red region is also
   rejected as a likely shadow.
6. Filter very small outlier components when several components of the same
   color are present, then count each remaining component as one cube region.

The algorithm uses hand-built computer vision rules rather than a trained
classifier. Its color segmentation, filtering, morphology, connected
components, edge detection, and Hough lines connect to classical CV topics in
the [CSE 455 lecture notes](https://courses.cs.washington.edu/courses/cse455/26au/notes.html).

## Dataset and limitations

The local dataset contains red and black count labels and images with spread,
clustered, and stacked layouts from nadir and side camera views. Dataset
Parquet shards are ignored by Git because they are downloaded data files; keep
them in the expected local directory to run the evaluation. The dataset source
is the [Cubes Counting Database on Hugging Face](https://huggingface.co/datasets/szymmon/cubes-counting-database).

The heuristic assumes reasonably consistent lighting, camera setup, and image
scale. Thresholds and minimum area are sensitive to exposure, white balance,
resolution, and cube distance. Shadows can pass the black mask, and touching
cubes can merge into a single color component. This version counts visible
components and does not infer fully hidden cubes in a stack. Inspect masks,
boxes, and edge crops when diagnosing errors. The current full-dataset results
are a baseline for further experiments, not a claim of robust performance on
arbitrary images.

## Dependencies

The current scripts use Python, OpenCV, NumPy, Matplotlib, and Hugging Face
`datasets`. With the project virtual environment activated, install them with:

```bash
python -m pip install opencv-python numpy matplotlib datasets
```
