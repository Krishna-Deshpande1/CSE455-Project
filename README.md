# CSE455-Project
CSE 455 AU 26 Course Project

## Synthetic cube images

The Blender file recreates train rows 6 and 7, the overhead and side photos of the same toss with five red cubes and three black cubes. Use Blender's scene selector to switch between **Cube Counting — Nadir** and **Cube Counting — Side**. Both scenes share the same editable cubes and their positions. Dimensions are relative to a unit cube body and estimated from the photographs. [Source dataset](https://huggingface.co/datasets/szymmon/cubes-counting-database)

[Blender file](synthetic_cubes/cube-counting.blend) · [Overhead render](synthetic_cubes/nadir-render.png) · [Side render](synthetic_cubes/side-render.png)

Both views and batch renders use the **Camera Red and Bloom** scene effect in Blender 5.3. In the Properties editor, open **Compositor → Scene Effects** to change **Bloom**, **Red Gain**, or **Red Saturation** for the selected scene. The effect adds a soft red halo around the cubes and strengthens their red color.

Use `--layout spread` for cubes scattered across the table, `--layout clustered` for a compact group on the table, or `--layout stacked` for a pile with short stacks. `--layout mixed` cycles through the three patterns. Spread is the default.

Run this command from the repository root to render 20 layouts from both cameras with count labels.

```sh
blender --background synthetic_cubes/cube-counting.blend \
  --python-exit-code 1 --python synthetic_cubes/generate_dataset.py -- \
  --out synthetic-output --images 20 --seed 455 --layout mixed --view both
```

On macOS, use `/Applications/Blender.app/Contents/MacOS/Blender` if `blender` is unavailable in your shell. The output directory must be new or empty. Each PNG has an entry in `labels.csv` with its layout, red count, black count, and camera position. With `--view both`, each pair shares a `scene_id` so you can keep the pair together when splitting the dataset. Use `--view side` for side images only or omit `--view` for overhead images. Use `--red 5 --black 3` to fix the counts or `--percent 50` for a faster preview.

To generate positions without Blender, run the same script in Python.

```sh
python3 synthetic_cubes/generate_dataset.py --positions-only \
  --out synthetic-positions --images 20 --seed 455 --layout mixed
```

`layouts.jsonl` is written in either mode. Each line describes one toss and gives the color, world position `[x, y, z]`, and rotation quaternion `[w, x, y, z]` of every cube. A cube body edge is one Blender unit. Using the same seed and layout options produces the same poses in both modes.
