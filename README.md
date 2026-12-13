# CSE455-Project

Adi's CSE 455 method evaluates pretrained **Qwen3-VL 8B Instruct** through
Ollama. Each independent request contains one image and asks for the total red
cube count. Black cubes are distractors. There is no training, fine-tuning,
few-shot example, or ground-truth information in the prompt.

The group benchmark is `szymmon/cubes-counting-database`, pinned to revision
`238bd0dd6bb9666b3200955f55280d80cfb249ec`: **276 real photos of 138 scenes**.
Each scene has overhead (`nadir`) and side views. Each of the six layout/view
combinations has 46 red/black count combinations. All photos are evaluated;
these are whole-dataset results, not a held-out test. Two views of one scene
are related observations. The model is an open-weight vision-language model,
not GPT. Existing synthetic-data results remain a separate experiment.

## Classification versus the saved counting baseline

`regression` allows any nonnegative integer. `classification` derives the
complete red-count vocabulary from the manifest and adds it as an integer
`enum` to Ollama's JSON output schema. This is constrained decoding, not
nearest-label rounding or a prompt-only fallback. The original prompt is
unchanged, isolating the output restriction. The global class vocabulary is a
declared benchmark prior; the per-image ground truth and black count never
enter the request. No model is trained or fine-tuned.

The pinned real dataset yields 12 classes, discovered at runtime. The model,
weights digest, Ollama version, image bytes, dataset, prompt, and generation
settings must match the baseline. The classification run stores its mode,
class list, schema and baseline configuration hash. Invalid/out-of-class
responses are recorded, not rounded or retried for a better answer.

## Run classification in Colab

1. Upload [notebooks/red_cube_counting.ipynb](notebooks/red_cube_counting.ipynb)
   to Colab, select a T4 GPU, and run cells in order.
2. `BASELINE_NAME` defaults to `qwen3-vl-8b-real-238bd0dd`, the existing completed
   unrestricted run on Drive. Set it to your actual baseline folder if different.
3. The new `RUN_NAME` adds `-classification`. Upload the updated
   [frontier/experiment.py](frontier/experiment.py) when prompted. The baseline
   is read-only; no unrestricted inference is repeated.
4. Keep the new run name unchanged when resuming. Model/dataset downloads may
   repeat on a new VM, but completed classification attempts are skipped.
5. The final cell generates a fresh timestamped comparison and downloads results.
   Set `RUN_INFERENCE = False` to regenerate analyses only, without a GPU.

The notebook uses Ollama 0.40.21, checks GPU placement and configures longer HF
network timeouts. Scene files are cached on the VM. Generation retains
`temperature=0`, `seed=455`, `num_ctx=4096`, and `num_predict=512`. Do not point
the new implementation at an old run for more inference: source/configuration
hashes deliberately prevent mixing implementations. Completed old runs are
fully supported as read-only references and report inputs.

## Command-line use

Install dependencies and test locally:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-frontier.txt
.venv/bin/python -m unittest discover -s tests
```

On a GPU host with Ollama running and `qwen3-vl:8b-instruct` available, use the
existing baseline manifest and save new inference separately:

```sh
python -m frontier.experiment run --mode classification \
  --manifest /path/to/regression/manifest.jsonl \
  --reference /path/to/regression \
  --results /path/to/classification
```

No inference or GPU is needed for analysis:

```sh
.venv/bin/python -m frontier.experiment compare \
  --regression /Users/adig/Desktop/qwen3-vl-8b-real-238bd0dd-results \
  --classification /path/to/downloaded-classification \
  --output frontier-results/real-comparison-v1
```

For a standalone report of either mode:

```sh
.venv/bin/python -m frontier.experiment report \
  --manifest /path/to/run/manifest.jsonl --results /path/to/run \
  --output frontier-results/new-analysis
```

Outputs must be new/empty directories; existing plots and results are never
overwritten. Comparison requires matching complete runs by default.
`--allow-partial` explicitly enables provisional analysis with missing images
retained in denominators. It does not select a best group for incomplete modes.

## Comparison outputs and metrics

`cumulative-comparison.png/.pdf` contains the requested 3×2 camera/layout figure:
gray dashed all-correct, blue unrestricted counting, orange classification.
Every image appears in the same order in both curves: red count, black count,
replicate, then image ID. All `red | black` tick labels are retained. Each panel
shows correct/total and exact accuracy; all panels share the same y limits.

`summary.csv` includes each camera/layout/mode and overall rows: number of
images, attempts, valid/invalid/missing predictions, exact matches, exact
accuracy, MAE and MAPE. `comparison.json` includes overall metrics and the best
observed camera/layout per mode, ranked by exact accuracy then MAE. This is a
descriptive subgroup result, not a held-out model selection claim. Error
metrics on the common set of valid images are also supplied for paired analysis.

`per-image.csv` and `cumulative-exact-counts.csv` include both modes and image
IDs so partners can filter a configuration and merge it into shared figures.
Per-mode subdirectories contain the original seven figure types plus relative
error/MAPE plots and CSV tables. The previous implementation did not calculate
MAPE; it is added here without changing old outputs.

MAPE is `100 * mean(abs(predicted - actual) / actual)` over valid responses.
Signed relative error is `(predicted - actual) / actual`. All actual red counts
are positive; zero ground truths are rejected rather than silently omitted.
MAE/MAPE/RMSE use valid responses, with their denominator reported. Exact
accuracy always uses all images in the group, including invalid/missing
predictions as unsuccessful. Coverage and invalid counts remain explicit.

## Interpret the figures

| Figure | What it shows |
| --- | --- |
| `cumulative-exact-counts` | Six layout/view panels matching the team’s presentation. Sorted by red count, black count and replicate; each exact match adds one. Dashed line is all-correct. Endpoint correct/46 gives exact accuracy per panel. |
| `relative-error-analysis` | Signed percentage-error histogram and MAPE by true red count; generated for each mode. |
| `actual-vs-predicted` | The diagonal is perfect counting. Above it means overcounting; below means undercounting. Color and size show repeated count pairs. |
| `performance-by-count` | MAE and exact-count accuracy at each true red count. Shows where performance deteriorates as count changes. |
| `performance-by-condition` | MAE by layout and camera view. Bar labels give the number of images in each group. |
| `error-by-distractors` | Red-count error versus black-cube count. This is an association: red count and layout may also differ between groups. |
| `signed-error-distribution` | Predicted minus actual red count. Negative errors undercount; positive errors overcount. Tails show large mistakes. |
| `layout-view-heatmap` | MAE for each layout/view combination; identifies whether one camera struggles particularly with stacks or clusters. |

MAE is the average absolute error in cubes. RMSE gives more weight to large
mistakes. Bias is the average signed error. Exact accuracy requires the correct
integer, not merely a close estimate. The real-photo evaluation, synthetic evaluation and earlier dual-color pilot
use different inputs or tasks and must be labeled separately.

To share results, retain the final configuration, metrics, per-image predictions
and selected figures. Keep model weights, images, virtual environments, caches,
source bundles and pilot debugging artifacts out of Git. The tests cover
validation, interrupted-run recovery, metrics, configuration guards and plots.
