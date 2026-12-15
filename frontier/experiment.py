"""Full-dataset, red-only evaluation with resumable predictions and report figures."""

import argparse
import base64
from collections import Counter
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATASET = "szymmon/cubes-counting-database"

REVISION = "238bd0dd6bb9666b3200955f55280d80cfb249ec"
DEFAULT_MANIFEST = Path("frontier-data/real-238bd0dd/manifest.jsonl")
METADATA_COLUMNS = ["scene_id", "camera_position", "layout", "n_red", "n_black",
                    "noise_ratio", "replicate", "lighting", "uid"]


@lru_cache(maxsize=1)
def cached_files():
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=REVISION,
                                  allow_patterns="data/*.parquet", max_workers=4))
    files = tuple(sorted(root.glob("data/*.parquet")))
    if len(files) != EXPECTED_IMAGES // 2:
        raise ValueError(f"Expected {EXPECTED_IMAGES // 2} scene files, found {len(files)}")
    return files


def parquet_urls():
    return [f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{path.name}"
            for path in cached_files()]

PROMPT = (
    "Count the total number of red cubes in this image. Ignore black cubes. "
    "Count each red cube once, including partially visible cubes identifiable "
    "from their edges or faces. Count cubes, not individual faces or connectors. "
    "Return only JSON with one nonnegative integer field: red_count."
)
SCHEMA = {"type": "object", "properties": {"red_count": {"type": "integer", "minimum": 0}},
          "required": ["red_count"], "additionalProperties": False}
OPTIONS = {"temperature": 0, "seed": 455, "num_ctx": 4096, "num_predict": 512}
EXPECTED_IMAGES = 276


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recover_incomplete_tail(path):
    """Preserve and remove only an interrupted final JSONL record before resuming."""
    if not path.exists():
        return
    content = path.read_bytes()
    if not content or content.endswith(b"\n"):
        return
    lines = content.splitlines(keepends=True)
    try:
        json.loads(lines[-1])
    except (ValueError, UnicodeDecodeError):
        # Do not mask corrupt earlier records or newline-terminated invalid JSON.
        for line in lines[:-1]:
            json.loads(line)
        backup = path.with_name(path.name + ".interrupted")
        if backup.exists():
            backup = path.with_name(path.name + f".interrupted-{time.time_ns()}")
        with backup.open("xb") as handle:
            handle.write(content)
        path.write_bytes(b"".join(lines[:-1]))
        print(f"Recovered incomplete final record; original preserved at {backup}")
    else:
        # A complete final JSON object still needs its separator before appending.
        with path.open("ab") as handle:
            handle.write(b"\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def request_json(base_url, route, body=None):
    request = Request(
        base_url.rstrip("/") + route,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def inference_schema(rows, mode):
    if mode not in {"regression", "classification"}:
        raise ValueError("Mode must be regression or classification")
    schema = json.loads(json.dumps(SCHEMA))
    labels = sorted({row["n_red"] for row in rows}) if mode == "classification" else None
    if labels is not None:
        schema["properties"]["red_count"]["enum"] = labels
    return schema, labels


def validate_red(value, allowed_counts=None):
    if (not isinstance(value, dict) or set(value) != {"red_count"}
            or type(value["red_count"]) is not int or value["red_count"] < 0):
        raise ValueError("Expected exactly one nonnegative integer field: red_count")
    if allowed_counts is not None and value["red_count"] not in allowed_counts:
        raise ValueError(f"Count is outside the allowed labels: {value['red_count']}")
    return value


def validate_manifest(rows, expected_images=None):
    expected_images = EXPECTED_IMAGES if expected_images is None else expected_images
    if len(rows) != expected_images or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected {expected_images} unique images")
    scenes = {}
    for row in rows:
        if row["dataset"] != DATASET or row["revision"] != REVISION:
            raise ValueError("Unexpected dataset or revision")
        if (row["layout"] not in {"spread", "clustered", "stacked"}
                or type(row["n_red"]) is not int or not 1 <= row["n_red"] <= 50
                or type(row["n_black"]) is not int or not 0 <= row["n_black"] <= 50
                or not math.isfinite(row["noise_ratio"]) or row["noise_ratio"] not in {0, 0.5, 1, 2}
                or row["replicate"] not in {1, 2, 3}):
            raise ValueError("Invalid scene metadata")
        scenes.setdefault(row["scene_id"], []).append(row)
    for pair in scenes.values():
        if (len(pair) != 2 or {r["camera_position"] for r in pair} != {"nadir", "side"}
                or len({(r["n_red"], r["n_black"], r["layout"]) for r in pair}) != 1):
            raise ValueError("Scene views or labels disagree")
    if expected_images == 276:
        for layout in ("spread", "clustered", "stacked"):
            for view in ("nadir", "side"):
                group = [r for r in rows if r["layout"] == layout and r["camera_position"] == view]
                if len(group) != 46 or len({(r["n_red"], r["n_black"]) for r in group}) != 46:
                    raise ValueError("Expected 46 distinct count combinations per layout/view")
    return rows


def dataset_rows(include_images=True):
    import pyarrow.parquet as pq
    for path in cached_files():
        columns = METADATA_COLUMNS + (["image"] if include_images else [])
        yield from pq.read_table(path, columns=columns).to_pylist()


def prepare_manifest(output, sources=None):
    rows = []
    for source in (dataset_rows(False) if sources is None else sources):
        rows.append({
            "image_id": f'{source["scene_id"]}_{source["camera_position"]}',
            "scene_id": source["scene_id"], "camera_position": source["camera_position"],
            "layout": source["layout"], "n_red": int(source["n_red"]),
            "n_black": int(source["n_black"]), "noise_ratio": float(source["noise_ratio"]),
            "replicate": int(source["replicate"]), "lighting": source["lighting"], "uid": source["uid"],
            "dataset": DATASET, "revision": REVISION,
            "evaluation_scope": "full_real_photo_dataset",
        })
    validate_manifest(rows)
    output = Path(output)
    content = "".join(json.dumps(row) + "\n" for row in rows)
    if output.exists() and output.read_text() != content:
        raise FileExistsError("An existing manifest differs; choose a new path")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    print(f"Verified {len(rows)} images / {len(rows) // 2} scenes at revision {REVISION}")
    return rows


def stream_images():
    return dataset_rows(True)


def collect(rows, predictions, allowed_counts=None):
    """Join by ID, retain failures/missing rows, and reject incompatible results."""
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate manifest image IDs")
    indexed = {}
    configurations = {p.get("config_hash") for p in predictions}
    if len(configurations) > 1:
        raise ValueError("Mixed prediction configurations")
    for prediction in predictions:
        key = prediction["image_id"]
        if key not in by_id or key in indexed:
            raise ValueError("Unknown or duplicate prediction ID")
        if "image_sha256" in by_id[key] and prediction["image_sha256"] != by_id[key]["image_sha256"]:
            raise ValueError("Image checksum mismatch")
        indexed[key] = prediction
    joined = []
    for row in rows:
        if type(row["n_red"]) is not int or row["n_red"] <= 0:
            raise ValueError("MAPE requires a positive ground-truth red count")
        prediction = indexed.get(row["image_id"])
        item = dict(row)
        item.update({"status": "missing", "predicted_red": None, "error": None,
                     "absolute_error": None, "relative_error": None,
                     "absolute_percentage_error": None, "invalid_reason": None, "wall_seconds": None})
        if prediction is not None:
            item["status"] = prediction["status"]
            item["wall_seconds"] = prediction["wall_seconds"]
            if prediction["status"] == "ok":
                try:
                    count = validate_red(prediction.get("prediction"), allowed_counts)["red_count"]
                except ValueError as exc:
                    item["status"] = "error"
                    item["invalid_reason"] = str(exc)
                    joined.append(item)
                    continue
                item["predicted_red"] = count
                item["error"] = count - row["n_red"]
                item["absolute_error"] = abs(item["error"])
                item["relative_error"] = item["error"] / row["n_red"]
                item["absolute_percentage_error"] = 100 * abs(item["relative_error"])
            elif prediction["status"] != "error":
                raise ValueError("Unknown prediction status")
            else:
                item["invalid_reason"] = prediction.get("error", "Invalid or failed response")
        joined.append(item)
    return joined


def metrics(joined):
    valid = [r for r in joined if r["status"] == "ok"]
    n, total = len(valid), len(joined)
    exact = sum(r["error"] == 0 for r in valid)
    errors = [r["error"] for r in valid]
    return {
        "images": total, "attempted": sum(r["status"] != "missing" for r in joined),
        "valid": n, "failed": sum(r["status"] == "error" for r in joined),
        "invalid_predictions": sum(r["status"] == "error" for r in joined),
        "missing_predictions": sum(r["status"] == "missing" for r in joined),
        "exact_matches": exact,
        "coverage": n / total if total else 0,
        "mae": sum(abs(e) for e in errors) / n if n else None,
        "mape_percent": sum(abs(r["error"]) / r["n_red"] for r in valid) * 100 / n if n else None,
        "rmse": math.sqrt(sum(e * e for e in errors) / n) if n else None,
        "bias": sum(errors) / n if n else None,
        "exact_accuracy_valid": exact / n if n else None,
        "exact_accuracy_all": exact / total if total else None,
        "within_one_accuracy_valid": sum(abs(e) <= 1 for e in errors) / n if n else None,
        "mean_wall_seconds_valid": statistics.mean(r["wall_seconds"] for r in valid) if n else None,
        "median_wall_seconds_valid": statistics.median(r["wall_seconds"] for r in valid) if n else None,
    }


def summarize(rows, predictions, allowed_counts=None):
    joined = collect(rows, predictions, allowed_counts)
    summary = metrics(joined)
    summary.update({
        "evaluation_scope": "full_dataset" if len(rows) == EXPECTED_IMAGES else "partial_or_pilot_sample",
        "target": "red_cube_count", "scene_count": len({r["scene_id"] for r in rows}),
        "complete": summary["attempted"] == len(rows),
        "inference_mode": "classification" if allowed_counts is not None else "regression",
        "denominators": "MAE/MAPE/RMSE use valid responses; exact_accuracy_all includes invalid and missing predictions.",
        "interpretation": "Descriptive evaluation of these images; not a held-out generalization estimate.",
    })
    groups = {}
    for column in ("layout", "camera_position", "n_red", "n_black"):
        groups[column] = {str(value): metrics([r for r in joined if r[column] == value])
                          for value in sorted({r[column] for r in joined})}
    summary["groups"] = groups
    return summary


def save_summary(rows, predictions, results, allowed_counts=None):
    summary = summarize(rows, predictions, allowed_counts)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def verify_comparable(regression, classification):
    for key in ("model", "model_digest", "ollama_version", "prompt", "options", "think",
                "dataset", "revision", "manifest_hash", "data_files", "image_processing"):
        if regression.get(key) != classification.get(key):
            raise ValueError(f"Experiments differ beyond the output restriction: {key}")


def load_run(directory, expected_mode=None):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    rows = validate_manifest(read_jsonl(directory / "manifest.jsonl"))
    if config.get("manifest_hash") != digest(rows):
        raise ValueError("Saved manifest does not match its configuration")
    mode = config.get("inference_mode", "regression")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"Expected {expected_mode} run, found {mode}")
    schema, labels = inference_schema(rows, mode)
    if config.get("format") != schema:
        raise ValueError("Saved output schema does not match the inference mode")
    if mode == "classification" and config.get("allowed_counts") != labels:
        raise ValueError("Saved class vocabulary differs from dataset metadata")
    predictions = read_jsonl(directory / "predictions.jsonl")
    if any(record["config_hash"] != digest(config) for record in predictions):
        raise ValueError("Predictions do not match their saved configuration")
    return {"config": config, "rows": rows, "predictions": predictions,
            "joined": collect(rows, predictions, labels),
            "summary": summarize(rows, predictions, labels),
            "prediction_index": {p["image_id"]: p for p in predictions}}


def new_output_directory(output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output is not empty; choose a new --output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def run(manifest, results, model="qwen3-vl:8b-instruct", url="http://127.0.0.1:11434", images=None,
        mode="regression", reference=None):
    rows = validate_manifest(read_jsonl(Path(manifest)))
    expected = {r["image_id"]: r for r in rows}
    results = Path(results)
    if reference is not None and results.resolve() == Path(reference).resolve():
        raise ValueError("New predictions must use a different directory from the reference")
    schema, labels = inference_schema(rows, mode)
    baseline = load_run(reference, "regression") if reference is not None else None
    results.mkdir(parents=True, exist_ok=True)
    tags = request_json(url, "/api/tags")["models"]
    model_info = next((m for m in tags if m["name"] == model), None)
    if model_info is None:
        raise ValueError(f"Pull {model} first")
    config = {
        "model": model, "model_digest": model_info["digest"],
        "ollama_version": request_json(url, "/api/version"), "prompt": PROMPT,
        "format": schema, "options": OPTIONS, "think": False,
        "inference_mode": mode, "allowed_counts": labels,
        "decoding": "json_schema_enum" if labels is not None else "json_schema_integer",
        "label_source": "global vocabulary of pinned dataset metadata" if labels is not None else None,
        "dataset": DATASET, "revision": REVISION, "manifest_hash": digest(rows),
        "data_files": parquet_urls(),
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image_processing": "original image bytes; no external resize; model preprocessing applies",
        "evaluation_scope": "all 276 real photos, red only, independent single-image requests",
    }
    if baseline is not None:
        verify_comparable(baseline["config"], config)
        config["reference_config_hash"] = digest(baseline["config"])
    config_hash = digest(config)
    output = results / "predictions.jsonl"
    recover_incomplete_tail(output)
    saved = read_jsonl(output)
    if any(p["config_hash"] != config_hash for p in saved):
        raise ValueError("Saved run has different code/model/settings; use a new run directory")
    collect(rows, saved, labels)
    completed = {p["image_id"] for p in saved}
    (results / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (results / "manifest.jsonl").write_text(Path(manifest).read_text())
    if len(completed) == len(rows):
        return save_summary(rows, saved, results, labels)
    seen = set()
    consecutive_errors = 0
    try:
        for source in (stream_images() if images is None else images):
            image_id = f'{source["scene_id"]}_{source["camera_position"]}'
            if image_id not in expected or image_id in seen:
                raise ValueError("Stream contains an unexpected or duplicate image ID")
            seen.add(image_id)
            truth = expected[image_id]
            for key in METADATA_COLUMNS:
                if source[key] != truth[key]:
                    raise ValueError(f"Stream metadata differs from manifest: {image_id} {key}")
            if image_id in completed:
                continue
            pixels = source["image"]["bytes"]
            if not pixels:
                raise ValueError("Expected original embedded image bytes")
            pixel_hash = hashlib.sha256(pixels).hexdigest()
            if baseline is not None:
                prior = baseline["prediction_index"].get(image_id)
                if prior is not None and prior.get("image_sha256") != pixel_hash:
                    raise ValueError(f"Image pixels differ from reference: {image_id}")
            body = {"model": model, "format": schema, "options": OPTIONS, "think": False,
                    "stream": False, "keep_alive": "5m", "messages": [{"role": "user",
                    "content": PROMPT, "images": [base64.b64encode(pixels).decode()]}]}
            record = {"image_id": image_id, "image_sha256": pixel_hash,
                      "config_hash": config_hash, "timestamp": datetime.now(timezone.utc).isoformat()}
            started = time.monotonic()
            try:
                for attempt in range(3):
                    record["request_attempts"] = attempt + 1
                    try:
                        response = request_json(url, "/api/chat", body)
                        break
                    except (URLError, TimeoutError, OSError) as exc:
                        retryable = not isinstance(exc, HTTPError) or exc.code == 429 or exc.code >= 500
                        if not retryable or attempt == 2:
                            raise
                        time.sleep(2 ** (attempt + 1))
                record["raw_response"] = response
                if response.get("done_reason") != "stop":
                    raise ValueError(f'Incomplete response: {response.get("done_reason")}')
                record["prediction"] = validate_red(json.loads(response["message"]["content"]), labels)
                record["status"] = "ok"
                consecutive_errors = 0
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["error_type"] = "invalid_response" if "raw_response" in record else "request_error"
                consecutive_errors += 1
            record["wall_seconds"] = time.monotonic() - started
            with output.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            saved.append(record)
            completed.add(image_id)
            if len(completed) % 25 == 0 or record["status"] == "error":
                snapshot = save_summary(rows, saved, results, labels)
                print(f'{len(completed)}/{len(rows)} attempted; {snapshot["valid"]} valid; '
                      f'red MAE={snapshot["mae"]}; latest {image_id} {record["status"]}', flush=True)
            if consecutive_errors >= 3:
                raise RuntimeError("Stopped after 3 consecutive errors. Inspect saved responses before continuing.")
        if seen != set(expected):
            raise ValueError("Stream ended before all expected images were read")
    finally:
        save_summary(rows, saved, results, labels)
    return save_summary(rows, saved, results, labels)


def report(manifest, predictions, output):
    """Create CSV, JSON and PNG/PDF figures without making any model requests."""
    rows = read_jsonl(Path(manifest))
    prediction_path = Path(predictions)
    predictions = read_jsonl(prediction_path)
    config_path = prediction_path.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    if config:
        if any(record["config_hash"] != digest(config) for record in predictions):
            raise ValueError("Predictions do not match their saved configuration")
        if "manifest_hash" in config and digest(rows) != config["manifest_hash"]:
            raise ValueError("Report manifest does not match the saved configuration")
    mode = config.get("inference_mode", "regression")
    _, labels = inference_schema(rows, mode)
    output = new_output_directory(output)
    joined = collect(rows, predictions, labels)
    summary = summarize(rows, predictions, labels)
    (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ["image_id", "scene_id", "layout", "camera_position", "n_red", "n_black",
              "noise_ratio", "replicate", "lighting", "uid", "status", "predicted_red", "error", "absolute_error",
              "relative_error", "absolute_percentage_error", "invalid_reason", "wall_seconds"]
    with (output / "per-image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(joined)
    for key, groups in summary["groups"].items():
        with (output / f"by-{key}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[key] + list(metrics([])))
            writer.writeheader()
            writer.writerows({key: value, **group} for value, group in groups.items())
    valid = [r for r in joined if r["status"] == "ok"]
    if not valid:
        print("No valid predictions: wrote coverage tables; no accuracy plots.")
        return summary
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model_label = config.get("model", "Model")
    note = f'{model_label} ({mode}): {summary["valid"]}/{summary["images"]} valid images'

    def save(fig, name):
        fig.suptitle(note, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{name}.{extension}", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    counts = Counter((r["n_red"], r["predicted_red"]) for r in valid)
    points = list(counts)
    scatter = ax.scatter([p[0] for p in points], [p[1] for p in points],
                         c=[counts[p] for p in points], s=[20 + 8 * math.sqrt(counts[p]) for p in points],
                         cmap="viridis", alpha=0.85)
    maximum = max(max(p) for p in points) + 2
    ax.plot([0, maximum], [0, maximum], "--", color="gray", label="Perfect count")
    ax.set(xlim=(0, maximum), ylim=(0, maximum), xlabel="Actual red count", ylabel="Predicted red count")
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="Images at this count pair")
    save(fig, "actual-vs-predicted")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    groups = summary["groups"]["n_red"]
    levels = [int(value) for value in groups]
    axes[0].plot(levels, [groups[str(x)]["mae"] for x in levels], "o-")
    axes[0].set(xlabel="Actual red count", ylabel="Mean absolute error (cubes)")
    axes[1].plot(levels, [100 * groups[str(x)]["exact_accuracy_all"] for x in levels], "o-")
    axes[1].set(xlabel="Actual red count", ylabel="Exact accuracy, all images (%)", ylim=(0, 105))
    save(fig, "performance-by-count")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("layout", "camera_position")):
        groups = summary["groups"][key]
        values = list(groups)
        ax.bar(values, [groups[x]["mae"] if groups[x]["mae"] is not None else float("nan") for x in values], color="#35699b")
        ax.set(ylabel="Mean absolute error (cubes)", xlabel=key.replace("_", " "))
        ax.set_xticks(range(len(values)), [f'{x}\n(n={groups[x]["images"]})' for x in values])
    save(fig, "performance-by-condition")

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = summary["groups"]["n_black"]
    levels = [int(value) for value in groups]
    ax.plot(levels, [groups[str(x)]["mae"] for x in levels], "o-")
    ax.set(xlabel="Black cubes present (distractors)", ylabel="Red-count MAE (cubes)")
    save(fig, "error-by-distractors")

    fig, ax = plt.subplots(figsize=(7, 4))
    errors = [r["error"] for r in valid]
    bins = min(41, max(3, max(errors) - min(errors) + 1))
    ax.hist(errors, bins=bins, color="#35699b", edgecolor="white")
    ax.axvline(0, linestyle="--", color="gray")
    ax.set(xlabel="Predicted minus actual red count", ylabel="Number of images")
    save(fig, "signed-error-distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    layouts, views = ["spread", "clustered", "stacked"], ["nadir", "side"]
    matrix = []
    for layout in layouts:
        matrix.append([metrics([r for r in joined if r["layout"] == layout and r["camera_position"] == view])["mae"] for view in views])
    image = ax.imshow([[x if x is not None else float("nan") for x in row] for row in matrix], cmap="YlOrRd", vmin=0)
    ax.set_xticks(range(2), views)
    ax.set_yticks(range(3), layouts)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, "N/A" if value is None else f"{value:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Red-count MAE (cubes)")
    save(fig, "layout-view-heatmap")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharey=True)
    cumulative_table = []
    for y, layout in enumerate(("clustered", "spread", "stacked")):
        for x, view in enumerate(("nadir", "side")):
            ax = axes[y, x]
            panel = cumulative_exact(joined, layout, view)
            indices = [r["images_evaluated"] for r in panel]
            correct = [r["cumulative_correct"] for r in panel]
            cumulative_table.extend(panel)
            ax.plot(indices, indices, "--", color="gray", label="Possible")
            ax.plot(indices, correct, "o-", markersize=3, label="Qwen3-VL 8B")
            final = correct[-1] if correct else 0
            ax.set_title(f'{"Overhead / nadir" if view == "nadir" else "Side"} · {layout.title()} — {final}/{len(panel)}')
            ax.set_xlabel("Images ordered by red count, black count, replicate")
            ax.set_ylabel("Cumulative exact red-count matches")
            ax.grid(alpha=0.25)
    axes[0, 0].legend()
    save(fig, "cumulative-exact-counts")
    with (output / "cumulative-exact-counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["layout", "camera_position", "image_id", "n_red", "n_black", "images_evaluated", "exact", "cumulative_correct"])
        writer.writeheader()
        writer.writerows(cumulative_table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist([100 * r["relative_error"] for r in valid], bins=25, color="#35699b", edgecolor="white")
    axes[0].axvline(0, linestyle="--", color="gray")
    axes[0].set(xlabel="Signed relative red-count error (%)", ylabel="Images")
    groups = summary["groups"]["n_red"]
    levels = [int(value) for value in groups]
    axes[1].plot(levels, [groups[str(x)]["mape_percent"] for x in levels], "o-")
    axes[1].set(xlabel="Actual red count", ylabel="Mean absolute percentage error (%)")
    save(fig, "relative-error-analysis")
    print(f"Saved report tables and 8 PNG/PDF figures to {output}")
    return summary


def cumulative_exact(joined, layout, view):
    group = sorted((r for r in joined if r["layout"] == layout and r["camera_position"] == view),
                   key=lambda r: (r["n_red"], r["n_black"], r.get("replicate", 0), r["image_id"]))
    total, records = 0, []
    for index, row in enumerate(group, 1):
        exact = int(row["status"] == "ok" and row["error"] == 0)
        total += exact
        records.append({key: row[key] for key in ("layout", "camera_position", "image_id", "n_red", "n_black")})
        records[-1].update(images_evaluated=index, exact=exact, cumulative_correct=total)
    return records


def compare(regression, classification, output, allow_partial=False):
    runs = {"regression": load_run(regression, "regression"),
            "classification": load_run(classification, "classification")}
    verify_comparable(runs["regression"]["config"], runs["classification"]["config"])
    if digest(runs["regression"]["rows"]) != digest(runs["classification"]["rows"]):
        raise ValueError("Both experiments must evaluate the same manifest")
    if not allow_partial and not all(r["summary"]["complete"] for r in runs.values()):
        raise ValueError("Both runs must be complete; use --allow-partial for explicitly provisional analysis")
    for image_id in runs["regression"]["prediction_index"].keys() & runs["classification"]["prediction_index"].keys():
        a = runs["regression"]["prediction_index"][image_id].get("image_sha256")
        b = runs["classification"]["prediction_index"][image_id].get("image_sha256")
        if not a or a != b:
            raise ValueError(f"Image pixels differ between modes: {image_id}")
    reference_hash = runs["classification"]["config"].get("reference_config_hash")
    if reference_hash is not None and reference_hash != digest(runs["regression"]["config"]):
        raise ValueError("Classification run references a different baseline")
    output = new_output_directory(output)
    layouts, views = ("clustered", "spread", "stacked"), ("nadir", "side")
    summary_rows, best, all_cumulative, all_predictions = [], {}, [], []
    for mode, run_data in runs.items():
        # New analyses live under the comparison directory, never in the old run.
        report(Path(regression if mode == "regression" else classification) / "manifest.jsonl",
               Path(regression if mode == "regression" else classification) / "predictions.jsonl", output / mode)
        for item in run_data["joined"]:
            all_predictions.append({"inference_mode": mode, **item})
        candidates = []
        for layout in layouts:
            for view in views:
                group = [r for r in run_data["joined"] if r["layout"] == layout and r["camera_position"] == view]
                values = {"camera_angle": view, "cube_layout": layout, "inference_mode": mode, **metrics(group)}
                summary_rows.append(values)
                if values["images"]:
                    candidates.append(values)
                all_cumulative.extend({"inference_mode": mode, **r} for r in cumulative_exact(run_data["joined"], layout, view))
        summary_rows.append({"camera_angle": "all", "cube_layout": "all", "inference_mode": mode, **metrics(run_data["joined"])})
        best[mode] = min(candidates, key=lambda r: (-r["exact_accuracy_all"],
                         r["mae"] if r["mae"] is not None else math.inf,
                         r["camera_angle"], r["cube_layout"])) if run_data["summary"]["complete"] else None
    common = set.intersection(*({r["image_id"] for r in data["joined"] if r["status"] == "ok"} for data in runs.values()))
    comparison = {"overall": {mode: data["summary"] for mode, data in runs.items()},
                  "best_observed_camera_layout": best,
                  "best_selection_rule": "Highest exact accuracy, then lowest MAE; descriptive subgroup selection, not held-out model tuning.",
                  "common_valid_images": len(common),
                  "paired_error_metrics": {mode: metrics([r for r in data["joined"] if r["image_id"] in common]) for mode, data in runs.items()},
                  "provisional": not all(data["summary"]["complete"] for data in runs.values()),
                  "class_labels": runs["classification"]["config"]["allowed_counts"],
                  "class_label_source": "Global vocabulary derived from pinned dataset metadata; no per-image answer is provided.",
                  "baseline_config_hash": digest(runs["regression"]["config"]),
                  "classification_config_hash": digest(runs["classification"]["config"])}
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    def write_csv(name, records, fields):
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    write_csv("summary.csv", summary_rows, ["camera_angle", "cube_layout", "inference_mode", *metrics([])])
    write_csv("per-image.csv", all_predictions, ["inference_mode", "image_id", "uid", "scene_id", "camera_position", "layout",
              "n_red", "n_black", "replicate", "status", "predicted_red", "error", "absolute_error",
              "relative_error", "absolute_percentage_error", "invalid_reason"])
    write_csv("cumulative-exact-counts.csv", all_cumulative, ["inference_mode", "layout", "camera_position", "image_id", "n_red", "n_black", "images_evaluated", "exact", "cumulative_correct"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharey=True)
    max_images = max(sum(r["layout"] == layout and r["camera_position"] == view for r in runs["regression"]["rows"]) for layout in layouts for view in views)
    for y, layout in enumerate(layouts):
        for x, view in enumerate(views):
            ax = axes[y, x]
            ordered = cumulative_exact(runs["regression"]["joined"], layout, view)
            indices = [r["images_evaluated"] for r in ordered]
            ax.plot(indices, indices, "--", color="gray", label="Possible")
            annotation = []
            for mode, color in (("regression", "#1f77b4"), ("classification", "#ff7f0e")):
                curve = cumulative_exact(runs[mode]["joined"], layout, view)
                if [r["image_id"] for r in curve] != [r["image_id"] for r in ordered]:
                    raise ValueError("Comparison image orders differ")
                ax.plot(indices, [r["cumulative_correct"] for r in curve], "o-", color=color, markersize=3, label=mode.title())
                correct = curve[-1]["cumulative_correct"] if curve else 0
                annotation.append(f"{mode.title()}: {correct}/{len(curve)} ({correct/len(curve):.1%})" if curve else f"{mode.title()}: no images")
            ax.text(0.02, 0.97, "\n".join(annotation), transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
            ax.set_title(f'{"Nadir / Overhead" if view == "nadir" else "Side"} · {layout.title()}')
            ax.set_xticks(indices, [f'{r["n_red"]} | {r["n_black"]}' for r in ordered], rotation=60, ha="right", fontsize=7)
            ax.set(xlabel="Ground-truth red | black", ylabel="Cumulative exact red-count matches",
                   ylim=(0, max_images + 2), xlim=(0.5, max_images + 0.5))
            ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Qwen unrestricted vs label-restricted red counting" + (" — PROVISIONAL" if comparison["provisional"] else ""))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"cumulative-comparison.{extension}", dpi=180)
    plt.close(fig)
    print(f"Saved comparison, summary tables and per-mode analyses to {output}")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report", "compare"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--mode", choices=("regression", "classification"), default="regression")
    parser.add_argument("--reference", type=Path, help="Saved unrestricted baseline; validates matching settings and pixels")
    parser.add_argument("--regression", type=Path, help="Existing baseline directory for compare")
    parser.add_argument("--classification", type=Path, help="New restricted run directory for compare")
    parser.add_argument("--output", type=Path, help="New, empty analysis directory; existing outputs are never overwritten")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--model", default="qwen3-vl:8b-instruct")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    results = args.results or Path(f"frontier-results/qwen3-vl-8b-real-238bd0dd-{args.mode}")
    if args.action == "prepare":
        prepare_manifest(args.manifest)
    elif args.action == "run":
        run(args.manifest, results, args.model, args.url, mode=args.mode, reference=args.reference)
    elif args.action == "report":
        report(args.manifest, results / "predictions.jsonl", args.output or results / "analysis")
    else:
        if not args.regression or not args.classification or not args.output:
            parser.error("compare requires --regression, --classification and --output")
        compare(args.regression, args.classification, args.output, args.allow_partial)


if __name__ == "__main__":
    main()
