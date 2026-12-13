import base64
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from frontier import experiment as full
from frontier.experiment import read_jsonl, recover_incomplete_tail


def fixture():
    rows, images = [], []
    for scene, red, black, layout in (("scene-a", 3, 0, "spread"), ("scene-b", 25, 50, "stacked")):
        for view in ("nadir", "side"):
            row = {"image_id": f"{scene}_{view}", "scene_id": scene, "camera_position": view,
                   "n_red": red, "n_black": black, "layout": layout,
                   "noise_ratio": 0.0 if black == 0 else 2.0, "replicate": 1 if layout == "spread" else 3,
                   "lighting": "diffuse", "uid": f"{scene}-{view}",
                   "dataset": full.DATASET, "revision": full.REVISION}
            rows.append(row)
            images.append({**row, "image": {"bytes": row["image_id"].encode()}})
    return rows, images


class FullExperimentTests(unittest.TestCase):
    def test_cache_and_pinned_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            for name in ("scene-a.parquet", "scene-b.parquet"):
                (root / "data" / name).write_bytes(b"fixture")
            full.cached_files.cache_clear()
            with patch.object(full, "EXPECTED_IMAGES", 4), patch("huggingface_hub.snapshot_download", return_value=directory) as download:
                urls = full.parquet_urls()
                self.assertEqual(len(urls), 2)
                self.assertTrue(all(f"/resolve/{full.REVISION}/data/scene-" in url for url in urls))
                full.parquet_urls()
                self.assertEqual(download.call_count, 1)
                self.assertEqual(download.call_args.kwargs["revision"], full.REVISION)
            full.cached_files.cache_clear()

    def test_red_schema_and_paired_metadata(self):
        rows, _ = fixture()
        full.validate_manifest(rows, 4)
        previous_revision = rows[0]["revision"]
        rows[0]["revision"] = "442012e20c909f4ac586f3c8c22bf06fafc49265"
        with self.assertRaises(ValueError):
            full.validate_manifest(rows, 4)
        rows[0]["revision"] = previous_revision
        for bad in ({"red_count": True}, {"red_count": -1}, {"red_count": 2, "black_count": 0}):
            with self.assertRaises(ValueError):
                full.validate_red(bad)
        rows[1]["n_red"] = 4
        with self.assertRaises(ValueError):
            full.validate_manifest(rows, 4)

    def test_interrupted_stream_resume_and_metrics(self):
        rows, images = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            outputs = {row["image_id"]: n for row, n in zip(rows, (3, 5, 20, 25))}
            requests = []

            def request(url, route, body=None):
                if route == "/api/tags":
                    return {"models": [{"name": "test", "digest": "test"}]}
                if route == "/api/version":
                    return {"version": "test"}
                requests.append(body)
                self.assertEqual(len(body["messages"]), 1)
                self.assertEqual(body["format"]["required"], ["red_count"])
                image_id = base64.b64decode(body["messages"][0]["images"][0]).decode()
                self.assertNotIn(image_id, body["messages"][0]["content"])
                return {"done_reason": "stop", "message": {"content": json.dumps({"red_count": outputs[image_id]})}}

            def interrupted():
                yield from images[:2]
                raise ConnectionError("simulated stream disconnect")

            with patch.object(full, "EXPECTED_IMAGES", 4), patch.object(full, "request_json", side_effect=request), patch.object(full, "parquet_urls", return_value=["fixture"]):
                with self.assertRaises(ConnectionError):
                    full.run(manifest, root / "results", "test", images=interrupted())
                partial = json.loads((root / "results/summary.json").read_text())
                self.assertEqual(partial["coverage"], 0.5)
                self.assertFalse(partial["complete"])
                result = full.run(manifest, root / "results", "test", images=images)
                self.assertEqual(len(requests), 4)
                self.assertEqual(result["mae"], 1.75)
                self.assertEqual(result["bias"], -0.75)
                self.assertEqual(result["exact_accuracy_all"], 0.5)
                with patch.object(full, "stream_images", side_effect=AssertionError("Completed run must not stream")):
                    full.run(manifest, root / "results", "test")
                self.assertEqual(len(requests), 4)
                saved = read_jsonl(root / "results/predictions.jsonl")
                saved[0]["config_hash"] = "different"
                with self.assertRaises(ValueError):
                    full.summarize(rows, saved)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install requirements-frontier.txt to test figures")
    def test_report_figures_and_configuration_guard(self):
        rows, _ = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "model-8b"
            run.mkdir()
            directories = [run]
            config = {"model": "model-8b", "prompt": full.PROMPT, "format": full.SCHEMA,
                      "options": full.OPTIONS, "think": False, "dataset": full.DATASET,
                      "revision": full.REVISION, "manifest_hash": full.digest(rows)}
            predictions = [{"image_id": row["image_id"], "config_hash": full.digest(config),
                            "status": "ok", "prediction": {"red_count": count}, "wall_seconds": 1}
                           for row, count in zip(rows, (3, 5, 20, 25))]
            (run / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
            (run / "config.json").write_text(json.dumps(config))
            full.report(directories[0] / "manifest.jsonl", directories[0] / "predictions.jsonl", root / "report")
            self.assertEqual(len(list((root / "report").glob("*.png"))), 8)
            self.assertEqual(len(list((root / "report").glob("*.pdf"))), 8)
            with (root / "report/per-image.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            config = json.loads((directories[0] / "config.json").read_text())
            config["prompt"] = "different task"
            (directories[0] / "config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                full.report(directories[0] / "manifest.jsonl", directories[0] / "predictions.jsonl", root / "bad-report")

    def test_schema_labels_are_derived_and_invalid_outputs_are_not_rounded(self):
        rows, _ = fixture()
        schema, labels = full.inference_schema(rows, "classification")
        self.assertEqual(labels, [3, 25])
        self.assertEqual(schema["properties"]["red_count"]["enum"], labels)
        self.assertNotIn("enum", full.SCHEMA["properties"]["red_count"])
        with self.assertRaises(ValueError):
            full.validate_red({"red_count": 4}, labels)
        malformed = [{"image_id": rows[0]["image_id"], "status": "ok", "wall_seconds": 1,
                      "prediction": {"red_count": 4}, "config_hash": "one"}]
        result = full.summarize(rows, malformed, labels)
        self.assertEqual(result["invalid_predictions"], 1)
        self.assertEqual(result["exact_accuracy_all"], 0)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install plotting dependencies")
    def test_classification_comparison_reuses_baseline_and_preserves_files(self):
        rows, images = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            baseline, classified = root / "baseline", root / "classified"
            current_mode, calls = "regression", []
            values = {"regression": (3, 5, 20, 25), "classification": (3, 25, 4, 25)}
            indices = {row["image_id"]: index for index, row in enumerate(rows)}

            def request(url, route, body=None):
                if route == "/api/tags":
                    return {"models": [{"name": "test", "digest": "same-weights"}]}
                if route == "/api/version":
                    return {"version": "same-runtime"}
                calls.append((current_mode, body))
                self.assertEqual(body["messages"][0]["content"], full.PROMPT)
                self.assertEqual(set(body["messages"][0]), {"role", "content", "images"})
                schema = body["format"]["properties"]["red_count"]
                if current_mode == "classification":
                    self.assertEqual(schema["enum"], [3, 25])
                else:
                    self.assertNotIn("enum", schema)
                key = base64.b64decode(body["messages"][0]["images"][0]).decode()
                count = values[current_mode][indices[key]]
                return {"done_reason": "stop", "message": {"content": json.dumps({"red_count": count})}}

            with patch.object(full, "EXPECTED_IMAGES", 4), patch.object(full, "parquet_urls", return_value=["fixture"]), patch.object(full, "request_json", side_effect=request):
                full.run(manifest, baseline, "test", images=images)
                original = {path.name: path.read_bytes() for path in baseline.iterdir()}
                current_mode = "classification"
                result = full.run(manifest, classified, "test", images=images, mode="classification", reference=baseline)
                self.assertEqual(result["valid"], 3)
                self.assertEqual(result["invalid_predictions"], 1)
                self.assertEqual(result["exact_accuracy_all"], 0.5)
                self.assertAlmostEqual(result["mae"], 22 / 3)
                self.assertAlmostEqual(result["mape_percent"], 100 * 22 / 9)
                self.assertEqual(len(calls), 8)
                comparison = full.compare(baseline, classified, root / "comparison")
                self.assertEqual(comparison["common_valid_images"], 3)
                self.assertEqual(comparison["overall"]["classification"]["exact_matches"], 2)
                with (root / "comparison/cumulative-exact-counts.csv").open() as handle:
                    exported = list(csv.DictReader(handle))
                for mode in ("regression", "classification"):
                    self.assertEqual(sum(r["inference_mode"] == mode for r in exported), 4)
                self.assertTrue((root / "comparison/cumulative-comparison.pdf").exists())
                with self.assertRaises(FileExistsError):
                    full.compare(baseline, classified, root / "comparison")
                for name, content in original.items():
                    self.assertEqual((baseline / name).read_bytes(), content)
                partial = root / "partial-classification"
                shutil.copytree(classified, partial)
                records = read_jsonl(partial / "predictions.jsonl")[:2]
                (partial / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in records))
                with self.assertRaises(ValueError):
                    full.compare(baseline, partial, root / "incomplete")
                provisional = full.compare(baseline, partial, root / "provisional", allow_partial=True)
                self.assertTrue(provisional["provisional"])
                self.assertIsNone(provisional["best_observed_camera_layout"]["classification"])
                self.assertEqual(provisional["overall"]["classification"]["missing_predictions"], 2)
                self.assertEqual(provisional["overall"]["classification"]["exact_accuracy_all"], 0.25)
                with self.assertRaises(ValueError):
                    full.run(manifest, baseline, "test", images=images, mode="classification", reference=baseline)

    def test_comparison_rejects_nonmatching_generation_settings(self):
        settings = {"model": "same", "options": {"temperature": 0}}
        with self.assertRaises(ValueError):
            full.verify_comparable(settings, {**settings, "options": {"temperature": 1}})

    def test_cumulative_curve_counts_correct_images_in_sorted_order(self):
        rows, _ = fixture()
        group = [dict(rows[0], n_red=10, status="ok", error=1),
                 dict(rows[0], image_id="exact", n_red=3, status="ok", error=0),
                 dict(rows[0], image_id="missing", n_red=7, status="missing", error=None)]
        curve = full.cumulative_exact(group, "spread", "nadir")
        self.assertEqual([r["n_red"] for r in curve], [3, 7, 10])
        self.assertEqual([r["cumulative_correct"] for r in curve], [1, 1, 1])
        self.assertEqual(curve[-1]["images_evaluated"], 3)

    def test_notebook_cells_compile(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/red_cube_counting.ipynb"
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"full-colab-cell-{index}", "exec")

    def test_incomplete_result_record_is_recovered(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            original = b'{"image_id":"done"}\n{"image_id":'
            path.write_bytes(original)
            recover_incomplete_tail(path)
            self.assertEqual(read_jsonl(path), [{"image_id": "done"}])
            self.assertEqual(path.with_name(path.name + ".interrupted").read_bytes(), original)

    def test_failures_are_not_silently_excluded(self):
        rows, _ = fixture()
        predictions = [{"image_id": rows[0]["image_id"], "status": "ok", "wall_seconds": 1,
                        "prediction": {"red_count": 3}, "config_hash": "one"},
                       {"image_id": rows[1]["image_id"], "status": "error", "wall_seconds": 1,
                        "config_hash": "one"}]
        summary = full.summarize(rows, predictions)
        self.assertEqual(summary["coverage"], 0.25)
        self.assertEqual(summary["exact_accuracy_valid"], 1)
        self.assertEqual(summary["exact_accuracy_all"], 0.25)
        self.assertEqual(summary["failed"], 1)
        self.assertFalse(summary["complete"])


if __name__ == "__main__":
    unittest.main()
