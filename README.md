# CSE455-Project

Adi's CSE 455 method evaluates pretrained **Qwen3-VL 8B Instruct** through
Ollama. Each independent request contains one image and asks for the total red
cube count. Black cubes are distractors. There is no training, fine-tuning,
few-shot example, or ground-truth information in the prompt.

The dataset is `ericye/synthetic-cubes-counting-database`, pinned to revision
`b4bfbf8cc58e77a0cd12bf2ad873f24bcbae639c`: 2,000 images of 1,000 scenes,
with overhead (`nadir`) and side views. All images are evaluated; these are
whole-dataset results, not a held-out test. Two views of one scene are related
observations. The model is an open-weight vision-language model, not GPT.

## Run in Colab

1. Upload [notebooks/red_cube_counting.ipynb](notebooks/red_cube_counting.ipynb)
   to [Google Colab](https://colab.research.google.com/).
2. Choose **Runtime → Change runtime type → T4 GPU** and run the cells in order.
3. Mount Drive. On the first run, upload [frontier/experiment.py](frontier/experiment.py)
   when prompted. No bundle or GitHub push is required.
4. Leave `RUN_NAME` unchanged when resuming. Completed attempts are skipped;
   source, configuration, manifests, responses and results persist on Drive.
5. Download the ZIP from the final cell. Set `RUN_INFERENCE = False` for report
   generation only; that does not require a GPU.

The notebook pins Ollama 0.40.21 and Python dependencies, checks GPU placement,
and allows longer Hugging Face network timeouts. Images stream from the pinned
20 Parquet files. Generation uses temperature 0, seed 455, context 4096 and a
512-token output limit. The exact prompt, model digest, dataset revision and
source hash are recorded in `config.json`. Incorrect counts are not retried;
transport failures receive bounded retries. Coverage includes failed attempts.

The cleaned notebook uses a new default Drive folder,
`CSE455-Frontier/runs/qwen3-vl-8b-red-b4bfbf8c`. Existing full results remain under
`qwen3-vl-full-red-v2-b4bfbf8c/qwen3-vl-8b-instruct`. To resume an old interrupted
run, use its original notebook/bundle; source hashes intentionally prevent
mixing changed implementations. The original source is archived locally at
`frontier-results/legacy-source-before-cleanup.zip` and is excluded from Git.

## Analyze saved predictions locally

No model or GPU is needed to regenerate figures:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-frontier.txt
.venv/bin/python -m frontier.experiment report \
  --manifest /path/to/model-results/manifest.jsonl \
  --results /path/to/model-results
.venv/bin/python -m unittest discover -s tests
```

`report/` contains per-image and grouped CSV tables, `report.json`, and six
figures in PNG and PDF. Reporting validates saved configuration and manifest
hashes. `complete`, `valid`, and `coverage` distinguish completed evaluations
from partial runs. MAE, RMSE and bias use valid predictions; exact accuracy over
all images also counts failed/missing responses as unsuccessful.

## Interpret the figures

| Figure | What it shows |
| --- | --- |
| `actual-vs-predicted` | The diagonal is perfect counting. Above it means overcounting; below means undercounting. Color and size show repeated count pairs. |
| `performance-by-count` | MAE and exact-count accuracy at each true red count. Shows where performance deteriorates as count changes. |
| `performance-by-condition` | MAE by layout and camera view. Bar labels give the number of images in each group. |
| `error-by-distractors` | Red-count error versus black-cube count. This is an association: red count and layout may also differ between groups. |
| `signed-error-distribution` | Predicted minus actual red count. Negative errors undercount; positive errors overcount. Tails show large mistakes. |
| `layout-view-heatmap` | MAE for each layout/view combination; identifies whether one camera struggles particularly with stacks or clusters. |

MAE is the average absolute error in cubes. RMSE gives more weight to large
mistakes. Bias is the average signed error. Exact accuracy requires the correct
integer, not merely a close estimate. Do not compare the earlier 12-image,
dual-color 2B pilot directly with the full red-only 8B evaluation. No full 2B
run was requested after the experiment was narrowed to 8B.

To share results, retain the final configuration, metrics, per-image predictions
and selected figures. Keep model weights, images, virtual environments, caches,
source bundles and pilot debugging artifacts out of Git. The tests cover
validation, interrupted-run recovery, metrics, configuration guards and plots.
