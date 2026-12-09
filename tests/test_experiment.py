import base64
import csv
import importlib.util
import json
from pathlib import Path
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
                   "n_red": red, "n_black": black, "layout": layout, "exposure_ev": 0.5,
                   "dataset": full.DATASET, "revision": full.REVISION}
            rows.append(row)
            images.append({**row, "image": {"bytes": row["image_id"].encode()}})
    return rows, images


class FullExperimentTests(unittest.TestCase):
    def test_stream_uses_all_explicit_pinned_parquet_files(self):
        from unittest.mock import MagicMock
        fake = MagicMock()
        with patch.dict("sys.modules", {"datasets": fake}):
            full.stream_images()
        args, kwargs = fake.load_dataset.call_args
        self.assertEqual(args, ("parquet",))
        urls = kwargs["data_files"]["train"]
        self.assertEqual(len(urls), 20)
        self.assertEqual(len(set(urls)), 20)
        self.assertTrue(all(f"/resolve/{full.REVISION}/data/train-" in url for url in urls))
        self.assertTrue(urls[-1].endswith("train-00019-of-00020.parquet"))
        self.assertTrue(kwargs["streaming"])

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

            with patch.object(full, "EXPECTED_IMAGES", 4), patch.object(full, "request_json", side_effect=request):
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
            self.assertEqual(len(list((root / "report").glob("*.png"))), 6)
            self.assertEqual(len(list((root / "report").glob("*.pdf"))), 6)
            with (root / "report/per-image.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            config = json.loads((directories[0] / "config.json").read_text())
            config["prompt"] = "different task"
            (directories[0] / "config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                full.report(directories[0] / "manifest.jsonl", directories[0] / "predictions.jsonl", root / "bad-report")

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
