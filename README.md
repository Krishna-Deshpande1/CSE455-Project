# CSE455-Project
CSE 455 AU 26 Course Project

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
