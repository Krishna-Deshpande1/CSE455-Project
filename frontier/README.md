# Qwen red-cube counting

Zero-shot evaluation of `qwen3-vl:8b-instruct` through Ollama 0.40.21. Each
request contains one image and a fixed prompt asking for the red-cube count;
black cubes are distractors. There is no task-specific training or fine-tuning.

The benchmark is [szymmon/cubes-counting-database](https://huggingface.co/datasets/szymmon/cubes-counting-database),
revision `238bd0dd6bb9666b3200955f55280d80cfb249ec`: 276 photos of 138 scenes,
with overhead and side views across clustered, spread, and stacked layouts.
All images are evaluated; this is not a held-out generalization estimate.

## Colab

Open [red_cube_counting.ipynb](../notebooks/red_cube_counting.ipynb), select a
T4 GPU, and run cells in order. The notebook runs classification and compares
it with an existing unrestricted baseline on Google Drive.

- Set `BASELINE_NAME` to the completed unrestricted run under
  `MyDrive/CSE455-Frontier/runs/`.
- Use a separate `RUN_NAME` for classification and upload `experiment.py` when
  prompted. Keep the same run name when resuming; saved attempts are skipped.
- Set `RUN_INFERENCE = False` to regenerate analyses without model requests or
  a GPU. The final cell downloads the results ZIP.

## Command line

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-frontier.txt
.venv/bin/python -m unittest discover -s tests
```

For inference, start Ollama 0.40.21 (`ollama serve`) and pull the model:

```sh
ollama pull qwen3-vl:8b-instruct
.venv/bin/python -m frontier.experiment prepare
.venv/bin/python -m frontier.experiment run --mode regression \
  --results frontier-results/unrestricted
.venv/bin/python -m frontier.experiment run --mode classification \
  --reference frontier-results/unrestricted \
  --results frontier-results/classification
```

If the unrestricted run already exists, reuse its directory and manifest instead
of running it again. For classification, pass
`--manifest /path/to/unrestricted/manifest.jsonl` and
`--reference /path/to/unrestricted`. Use a new results directory whenever source,
model, prompt, or settings change; configuration checks prevent mixing runs.

Generate a comparison from completed runs without inference:

```sh
.venv/bin/python -m frontier.experiment compare \
  --regression frontier-results/unrestricted \
  --classification frontier-results/classification \
  --output frontier-results/comparison
```

The output directory must be new or empty. Outputs include cumulative
exact-match plots, per-mode error plots, `summary.csv`, `comparison.json`,
`per-image.csv`, and `cumulative-exact-counts.csv`. Original results are preserved.

## Inference and evaluation

`regression` permits any nonnegative integer. `classification` derives the
allowed red-count labels from the manifest and restricts Ollama's JSON schema
with an integer `enum`. This is constrained decoding, not rounding. The prompt,
model, image bytes, and generation settings are identical between modes:
temperature 0, seed 455, context 4096, and generation limit 512 tokens.

The same global count vocabulary is used for every image. Per-image ground
truth and black counts are never model inputs. Invalid responses are recorded.
Exact accuracy includes all images in its denominator; MAE, RMSE, and MAPE use
valid predictions, with coverage and invalid counts reported separately. MAPE
is `100 * mean(abs(predicted - actual) / actual)`; all true red counts are positive.

Comparison curves use the same ordering in both modes: true red count, black
count, replicate, then image ID. Each exact red-count match adds one, and
`red | black` axis labels are used only for analysis. Comparisons require complete
runs unless `--allow-partial` is explicitly supplied. Report any best condition
as a descriptive subgroup result, not model selection on unseen data.
