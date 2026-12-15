# Counting Red Cubes

CSE 455 Computer Vision · University of Washington

Krishna Deshpande, Szymon Mazurek, Aditya Gollamudi, and Eric Ye

Given a single photo, predict how many red cubes are physically present among black distractor cubes. We compare five approaches on the same real-image benchmark, including models trained on Blender renders and models evaluated using pretrained weights.

[Datasets](#datasets) · [Results](#benchmark-results) · [Run the methods](#run-the-methods) · [Render synthetic scenes](#render-synthetic-scenes)

## Datasets

| Dataset | Contents | Role |
| --- | --- | --- |
| [Cubes Counting Database](https://huggingface.co/datasets/szymmon/cubes-counting-database) | 276 photos of 138 physical tosses. Each toss has an overhead (`nadir`) and a `side` view. The photos cover spread, clustered, and stacked layouts, with 1–50 red cubes and varying numbers of black cubes. | Shared real-image evaluation for all five methods. See the [dataset card](dataset/DATASET_CARD.md) for collection details and the schema. |
| [Synthetic Cubes Counting Database](https://huggingface.co/datasets/ericye/synthetic-cubes-counting-database) | 2,000 Blender renders of 1,000 scenes, with paired views, counts, and cube geometry. | CubeDETR training, validation, and synthetic testing. Also supplies SmolVLM training images and prompt examples and FamNet exemplars. |

The benchmark scores red counts. The real dataset also includes black-count labels, and the heuristic can predict both colors. When splitting either dataset, group rows by `scene_id` to keep the two views of each toss together.

## Benchmark results

Results from the course writeup on all 276 real photos. Exact accuracy is the percentage of images with the correct red count. MAE and RMSE are measured in cubes.

| Method | Exact accuracy | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-VL-8B-Instruct](#qwen3-vl), label-restricted | **63.4%** | 3.03 | 7.36 | 14.32% |
| [SmolVLM-Instruct](#smolvlm), LoRA fine-tuned | 59.06% | 2.66 | 5.53 | 13.03% |
| [CubeDETR](#cubedetr), MobileNetV3-Small | 45.70% | **1.41** | **2.55** | **10.52%** |
| [OpenCV heuristic](#opencv-heuristic) | 25.36% | 10.37 | 16.48 | 51.98% |
| [FamNet](#famnet), synthetic exemplars | 3.99% | 7.61 | 11.45 | 82.29% |

Restricting Qwen to the benchmark's 12 red-count labels raised exact accuracy from 38.4% to 63.4%. CubeDETR had the lowest count errors and landed within one cube on 69.2% of photos. CubeDETR and SmolVLM's LoRA adapter were trained on synthetic images, and CubeDETR's score threshold was calibrated on synthetic validation scenes.

## Run the methods

Run shell commands from the repository root. Use a Python 3.11 or newer environment supported by the dependencies of the method you want to run.

### OpenCV heuristic

Try the bundled sample.

```bash
python3 -m venv cv-venv
source cv-venv/bin/activate
python -m pip install opencv-python numpy
python cube_counter.py results/cube-counter-single-image/input.png
```

Pass `--out`, `--masks`, and `--edges` to save an annotated image, binary masks, and edge crops. See [sample outputs](results/cube-counter-single-image) or run `python cube_counter.py --help` for threshold controls.

To evaluate the real benchmark, download the pinned Parquet shards into the evaluator's expected directory. The download command uses `curl`.

```bash
python -m pip install matplotlib datasets Pillow
python detr_model/prepare.py download real --sources detr_model/sources.json \
  --parquet cube_dataset/cubes-counting-database/data
python evaluate_heuristic.py
```

The [heuristic results](results/cube-counter-direct) include per-image predictions, a summary, and cumulative exact-match plots by layout and view.

<details>
<summary>How the heuristic works</summary>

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

</details>

### CubeDETR

A MobileNetV3-Small backbone feeds a DETR decoder that predicts red-cube centers and boxes. The count is the number of queries that pass the score threshold. The [training launcher](detr_model/run.sh) downloads and prepares both pinned datasets. The detector trains on synthetic scenes and evaluates the real photos after checkpoint and threshold selection.

Install `torch`, `torchvision`, `numpy`, `scipy`, `pyarrow`, and `Pillow` in your Python environment. The reported backbone starts from TorchVision MobileNetV3-Small ImageNet-1K weights. Supply the weights as a local file and use a CUDA environment for this example.

```bash
PYTHON=python bash detr_model/run.sh cuda --backbone mobilenet_v3_small \
  --imagenet-weights /absolute/path/to/mobilenet_v3_small-047dcff4.pth \
  --predict-boxes --epochs 40
python detr_model/predict.py detr_model/results-cuda/model.pt path/to/image.png
```

The example trains for 40 epochs. The report selected its checkpoint at epoch 38. The run writes `model.pt`, `split.json`, and `metrics.json` under `detr_model/results-cuda/` by default.

### FamNet

FamNet estimates a density map from three pre-embedded synthetic red-cube exemplars per camera view. The [included FamNet checkpoint](famnet/weights/README.md) supplies the density regressor, and TorchVision supplies the pretrained ResNet50-FPN backbone.

Install `torch`, `torchvision`, `pyarrow`, `Pillow`, `numpy`, `opencv-python`, and `matplotlib`. Fetch the real photos and one synthetic shard, then extract the photos, embed the exemplars, and evaluate.

```bash
python famnet/fetch_datasets.py
python famnet/extract_real.py --parquet famnet/data/real/parquet \
  --output famnet/data/real/extracted
python famnet/embed_rendered_exemplars.py --synthetic famnet/data/synthetic/parquet \
  --output famnet/data/exemplars.pt
python famnet/evaluate_embedded.py --real famnet/data/real/extracted \
  --embeddings famnet/data/exemplars.pt --output famnet/data/evaluation
```

The evaluation saves `predictions.csv` and `metrics.json`. Choose a new output directory for each run, or add `--limit 5` for a short check.

### SmolVLM

The experiments compare few-shot prompting, label-restricted decoding, and LoRA fine-tuning on the synthetic dataset.

- [Inference notebook](SmolVLM/running_model.ipynb)
- [Evaluation notebook](SmolVLM/evaluation.ipynb) and [saved predictions](SmolVLM/results). Run the evaluation notebook from `SmolVLM/` so it can find the local helpers and `results/`.
- [LoRA training notebook](SmolVLM/Smol_VLM_fine_tuning.ipynb) and [published adapter](https://huggingface.co/szymmon/SmolVLM-Instruct-vqav2)

### Qwen3-VL

Qwen uses one image per prompt in Ollama. The two inference modes allow either any nonnegative integer or only the dataset's known red-count labels. See the [Qwen workflow](frontier/README.md) for installation, CLI commands, and analysis, or use the [Colab notebook](notebooks/red_cube_counting.ipynb) with a T4 GPU.

## Render synthetic scenes

Open the [Blender scene](synthetic_cubes/cube-counting.blend) in Blender 5.3. It recreates a reference toss with five red and three black cubes. Render frame 1 for the [overhead view](synthetic_cubes/nadir-render.png) or frame 100 for the [side view](synthetic_cubes/side-render.png).

This command renders 20 layouts from both cameras.

```bash
blender --background synthetic_cubes/cube-counting.blend \
  --python-exit-code 1 --python synthetic_cubes/generate_dataset.py -- \
  --out synthetic-output --images 20 --seed 455 --layout mixed --view both
```

Use a new or empty output directory. The generator writes `labels.csv` with one row per image and `layouts.jsonl` with the cube poses for each toss. The paired images share a `scene_id`. Use `--layout spread`, `clustered`, or `stacked` for one layout, or `--red 5 --black 3` for fixed counts. On macOS, the Blender executable is typically at `/Applications/Blender.app/Contents/MacOS/Blender`.

<details>
<summary>Render settings, pose generation, and camera projection</summary>

Both views and batch renders use the **Camera Red and Bloom** scene effect in Blender 5.3. In the Properties editor, open **Compositor → Scene Effects** to adjust **Bloom**, **Image Softness**, **Red Gain**, **Red Saturation**, or **Edge Sharpening**. **Image Softness** applies Gaussian blur to the full frame independently of the red bloom. Its radius is expressed in pixels at 1080p and scales with render height. The overhead camera uses a small amount of edge sharpening. Use **Color Management → Exposure** to adjust brightness. These settings are keyed at the camera markers. Hover over a setting and press `I` at its marker frame to save the adjustment for that camera.

Both cameras share the **Diffuse key** area light and the tabletop materials. Adjust the light’s size to change the shadow softness and the foam material’s roughness to change its sheen. In the red plastic material, **First Diffuse Bounce Gain** controls the strength of the red bounce aimed toward the cast shadows.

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

</details>
