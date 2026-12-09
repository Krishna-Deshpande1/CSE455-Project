"""Full-dataset, red-only evaluation with resumable predictions and report figures."""

import argparse
import base64
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATASET = "ericye/synthetic-cubes-counting-database"

REVISION = "b4bfbf8cc58e77a0cd12bf2ad873f24bcbae639c"
DEFAULT_MANIFEST = Path("frontier-data/full-b4bfbf8c/manifest.jsonl")
PARQUET_FILES = [f"data/train-{index:05d}-of-00020.parquet" for index in range(20)]


def parquet_urls():
    return [f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
            for name in PARQUET_FILES]

PROMPT = (
    "Count the total number of red cubes in this image. Ignore black cubes. "
    "Count each red cube once, including partially visible cubes identifiable "
    "from their edges or faces. Count cubes, not individual faces or connectors. "
    "Return only JSON with one nonnegative integer field: red_count."
)
SCHEMA = {"type": "object", "properties": {"red_count": {"type": "integer", "minimum": 0}},
          "required": ["red_count"], "additionalProperties": False}
OPTIONS = {"temperature": 0, "seed": 455, "num_ctx": 4096, "num_predict": 512}
EXPECTED_IMAGES = 2000
PILOT_SCENES = {f"cube_{i:05d}" for i in range(6)}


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


def validate_red(value):
    if (not isinstance(value, dict) or set(value) != {"red_count"}
            or type(value["red_count"]) is not int or value["red_count"] < 0):
        raise ValueError("Expected exactly one nonnegative integer field: red_count")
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
                or not math.isfinite(row["exposure_ev"])):
            raise ValueError("Invalid scene metadata")
        scenes.setdefault(row["scene_id"], []).append(row)
    for pair in scenes.values():
        if (len(pair) != 2 or {r["camera_position"] for r in pair} != {"nadir", "side"}
                or len({(r["n_red"], r["n_black"], r["layout"]) for r in pair}) != 1):
            raise ValueError("Scene views or labels disagree")
    return rows


def prepare_manifest(output, csv_text=None):
    if csv_text is None:
        url = f"https://huggingface.co/datasets/{DATASET}/raw/{REVISION}/metadata/labels.csv"
        with urlopen(url, timeout=60) as response:
            csv_text = response.read().decode("utf-8")
    rows = []
    for source in csv.DictReader(io.StringIO(csv_text)):
        rows.append({
            "image_id": f'{source["scene_id"]}_{source["camera_position"]}',
            "scene_id": source["scene_id"], "camera_position": source["camera_position"],
            "layout": source["layout"], "n_red": int(source["n_red"]),
            "n_black": int(source["n_black"]), "exposure_ev": float(source["exposure_ev"]),
            "dataset": DATASET, "revision": REVISION,
            "evaluation_scope": "full_dataset", "previously_in_pilot": source["scene_id"] in PILOT_SCENES,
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
    from datasets import Image, load_dataset
    return load_dataset("parquet", data_files={"train": parquet_urls()}, split="train", streaming=True,
                        cache_dir=".cache/huggingface/datasets").cast_column("image", Image(decode=False))


def collect(rows, predictions):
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
        prediction = indexed.get(row["image_id"])
        item = dict(row)
        item.update({"status": "missing", "predicted_red": None, "error": None,
                     "absolute_error": None, "wall_seconds": None})
        if prediction is not None:
            item["status"] = prediction["status"]
            item["wall_seconds"] = prediction["wall_seconds"]
            if prediction["status"] == "ok":
                value = prediction["prediction"]
                count = value.get("red_count") if isinstance(value, dict) else None
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid saved red count")
                item["predicted_red"] = count
                item["error"] = count - row["n_red"]
                item["absolute_error"] = abs(item["error"])
            elif prediction["status"] != "error":
                raise ValueError("Unknown prediction status")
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
        "coverage": n / total if total else 0,
        "mae": sum(abs(e) for e in errors) / n if n else None,
        "rmse": math.sqrt(sum(e * e for e in errors) / n) if n else None,
        "bias": sum(errors) / n if n else None,
        "exact_accuracy_valid": exact / n if n else None,
        "exact_accuracy_all": exact / total if total else None,
        "within_one_accuracy_valid": sum(abs(e) <= 1 for e in errors) / n if n else None,
        "mean_wall_seconds_valid": statistics.mean(r["wall_seconds"] for r in valid) if n else None,
        "median_wall_seconds_valid": statistics.median(r["wall_seconds"] for r in valid) if n else None,
    }


def summarize(rows, predictions):
    joined = collect(rows, predictions)
    summary = metrics(joined)
    summary.update({
        "evaluation_scope": "full_dataset" if len(rows) == EXPECTED_IMAGES else "partial_or_pilot_sample",
        "target": "red_cube_count", "scene_count": len({r["scene_id"] for r in rows}),
        "complete": summary["attempted"] == len(rows),
        "denominators": "Error metrics use valid responses; exact_accuracy_all includes failures and missing images.",
        "interpretation": "Descriptive evaluation of these images; not a held-out generalization estimate.",
        "previously_in_pilot_images": sum(r["scene_id"] in PILOT_SCENES for r in rows),
    })
    groups = {}
    for column in ("layout", "camera_position", "n_red", "n_black"):
        groups[column] = {str(value): metrics([r for r in joined if r[column] == value])
                          for value in sorted({r[column] for r in joined})}
    summary["groups"] = groups
    return summary


def save_summary(rows, predictions, results):
    summary = summarize(rows, predictions)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run(manifest, results, model="qwen3-vl:8b-instruct", url="http://127.0.0.1:11434", images=None):
    rows = validate_manifest(read_jsonl(Path(manifest)))
    expected = {r["image_id"]: r for r in rows}
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    tags = request_json(url, "/api/tags")["models"]
    model_info = next((m for m in tags if m["name"] == model), None)
    if model_info is None:
        raise ValueError(f"Pull {model} first")
    config = {
        "model": model, "model_digest": model_info["digest"],
        "ollama_version": request_json(url, "/api/version"), "prompt": PROMPT,
        "format": SCHEMA, "options": OPTIONS, "think": False,
        "dataset": DATASET, "revision": REVISION, "manifest_hash": digest(rows),
        "data_files": parquet_urls(),
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image_processing": "original PNG; no external resize; model preprocessing applies",
        "evaluation_scope": "all 2000 images, red only, independent single-image requests",
    }
    config_hash = digest(config)
    output = results / "predictions.jsonl"
    recover_incomplete_tail(output)
    saved = read_jsonl(output)
    if any(p["config_hash"] != config_hash for p in saved):
        raise ValueError("Saved run has different code/model/settings; use a new run directory")
    collect(rows, saved)
    completed = {p["image_id"] for p in saved}
    (results / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (results / "manifest.jsonl").write_text(Path(manifest).read_text())
    if len(completed) == len(rows):
        return save_summary(rows, saved, results)
    seen = set()
    consecutive_errors = 0
    try:
        for source in (stream_images() if images is None else images):
            image_id = f'{source["scene_id"]}_{source["camera_position"]}'
            if image_id not in expected or image_id in seen:
                raise ValueError("Stream contains an unexpected or duplicate image ID")
            seen.add(image_id)
            truth = expected[image_id]
            for key in ("n_red", "n_black", "layout", "camera_position", "scene_id", "exposure_ev"):
                if source[key] != truth[key]:
                    raise ValueError(f"Stream metadata differs from manifest: {image_id} {key}")
            if image_id in completed:
                continue
            pixels = source["image"]["bytes"]
            if not pixels:
                raise ValueError("Expected original embedded image bytes")
            body = {"model": model, "format": SCHEMA, "options": OPTIONS, "think": False,
                    "stream": False, "keep_alive": "5m", "messages": [{"role": "user",
                    "content": PROMPT, "images": [base64.b64encode(pixels).decode()]}]}
            record = {"image_id": image_id, "image_sha256": hashlib.sha256(pixels).hexdigest(),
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
                record["prediction"] = validate_red(json.loads(response["message"]["content"]))
                record["status"] = "ok"
                consecutive_errors = 0
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                consecutive_errors += 1
            record["wall_seconds"] = time.monotonic() - started
            with output.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            saved.append(record)
            completed.add(image_id)
            if len(completed) % 25 == 0 or record["status"] == "error":
                snapshot = save_summary(rows, saved, results)
                print(f'{len(completed)}/{len(rows)} attempted; {snapshot["valid"]} valid; '
                      f'red MAE={snapshot["mae"]}; latest {image_id} {record["status"]}', flush=True)
            if consecutive_errors >= 3:
                raise RuntimeError("Stopped after 3 consecutive errors. Inspect saved responses before continuing.")
        if seen != set(expected):
            raise ValueError("Stream ended before all expected images were read")
    finally:
        save_summary(rows, saved, results)
    return save_summary(rows, saved, results)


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
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joined = collect(rows, predictions)
    summary = summarize(rows, predictions)
    (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ["image_id", "scene_id", "layout", "camera_position", "n_red", "n_black",
              "exposure_ev", "status", "predicted_red", "error", "absolute_error", "wall_seconds"]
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
    note = f'{model_label}: {summary["valid"]}/{summary["images"]} valid images; red-count evaluation'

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
    print(f"Saved report tables and 6 PNG/PDF figures to {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results", type=Path, default=Path("frontier-results/qwen3-vl-8b-red-b4bfbf8c"))
    parser.add_argument("--model", default="qwen3-vl:8b-instruct")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_manifest(args.manifest)
    elif args.action == "run":
        run(args.manifest, args.results, args.model, args.url)
    else:
        report(args.manifest, args.results / "predictions.jsonl", args.results / "report")


if __name__ == "__main__":
    main()
