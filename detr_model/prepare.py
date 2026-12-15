"""Verify published Parquet shards and cache resized images and annotations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess


WIDTH, HEIGHT = 416, 240
VIEWS = ("nadir", "side")


def verify(path, file):
    if path.is_file() and path.stat().st_size == file["size"]:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == file["sha256"]
    return False


def download(source, directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{source["repository"]}/resolve/{source["revision"]}/data'

    def fetch(file):
        path = directory / file["name"]
        if verify(path, file):
            return
        temporary = path.with_suffix(".download")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "1800", "-o", str(temporary),
             f'{url}/{file["name"]}'],
            check=True,
        )
        if not verify(temporary, file):
            raise ValueError(f"Checksum mismatch for {path.name}")
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, source["files"]))


def prepare(source, directory, destination, synthetic, workers):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    if destination.exists():
        if json.loads((destination / "source.json").read_text()) != source:
            raise ValueError(f"{destination} was prepared from a different dataset revision")
        return
    columns = ["image", "scene_id", "camera_position", "layout", "n_red", "n_black"]
    columns += ["cube_positions"] if synthetic else ["lighting"]

    def unpack(file):
        path = directory / file["name"]
        if not verify(path, file):
            raise ValueError(f"{path} does not match {source['revision']}")
        table = pq.read_table(path, columns=columns, use_threads=False)
        images, records = [], []
        for row in table.to_pylist():
            with Image.open(BytesIO(row.pop("image")["bytes"])) as image:
                width, height = image.size
                pixels = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
                images.append(np.asarray(pixels).transpose(2, 0, 1))
            row["width"], row["height"] = width, height
            if synthetic:
                red = [cube for cube in row.pop("cube_positions") if cube["color"] == "red"]
                if len(red) != row["n_red"]:
                    raise ValueError(f"Red count disagrees with positions for {row['scene_id']}")
                row["uv"] = [[cube["image_x"] / width, cube["image_y"] / height] for cube in red]
                row["xyz"] = [[cube["camera_x"], cube["camera_y"], cube["camera_z"]] for cube in red]
                if any("bbox" in cube for cube in red):
                    boxes = [cube.get("bbox") for cube in red]
                    if any(box is None or len(box) != 4 or not all(map(math.isfinite, box))
                           or box[0] >= box[2] or box[1] >= box[3] for box in boxes):
                        raise ValueError(f"Invalid red-cube bounding box for {row['scene_id']} ({row['camera_position']})")
                    row["boxes"] = [[x0 / width, y0 / height, x1 / width, y1 / height] for x0, y0, x1, y1 in boxes]
            records.append(row)
        return np.stack(images), records

    temporary = destination.with_name(destination.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=True)
    arrays, records = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_images, batch_records in pool.map(unpack, source["files"]):
            arrays.append(batch_images)
            records.extend(batch_records)
    scene_views = {(row["scene_id"], row["camera_position"]) for row in records}
    expected = 2000 if synthetic else 276
    if len(records) != expected or len(scene_views) != expected:
        raise ValueError(f"Expected {expected} unique images, got {len(records)}")
    if any((scene, opposite) not in scene_views for scene, _ in scene_views for opposite in VIEWS):
        raise ValueError("One or more scenes are missing a camera view")
    np.save(temporary / "images.npy", np.concatenate(arrays), allow_pickle=False)
    (temporary / "records.json").write_text(json.dumps(records, allow_nan=False))
    (temporary / "source.json").write_text(json.dumps(source, indent=2))
    temporary.replace(destination)
    print(f"Prepared {len(records)} images from {source['repository']}@{source['revision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare"))
    parser.add_argument("dataset", choices=("real", "synthetic"))
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = json.loads(args.sources.read_text())[args.dataset]
    if args.action == "download":
        download(source, args.parquet, args.workers)
    else:
        if args.output is None:
            parser.error("prepare requires --output")
        prepare(source, args.parquet, args.output, args.dataset == "synthetic", args.workers)


if __name__ == "__main__":
    main()
