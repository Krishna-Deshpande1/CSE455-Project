"""Extract the pinned Hugging Face Parquet files without recompressing the photos."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True, help="Directory containing the downloaded Parquet files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fields = ("scene_id", "camera_position", "layout", "lighting", "noise_ratio",
              "level_index", "replicate", "n_red", "n_black")
    manifest = json.loads((args.parquet / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (args.output / "labels.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("image", *fields))
        writer.writeheader()
        for file in manifest["files"]:
            name = file["name"] if isinstance(file, dict) else file
            rows = pq.read_table(args.parquet / Path(name).name, columns=["image", *fields])
            for row in rows.to_pylist():
                key = (row["scene_id"], row["camera_position"])
                if key in seen:
                    raise ValueError(f"Duplicate real photo: {key}")
                seen.add(key)
                data = row.pop("image")["bytes"]
                image_path = "{0}_{1}.image".format(*key)
                (args.output / image_path).write_bytes(data)
                writer.writerow({"image": image_path, **row})
    scenes = {scene for scene, _ in seen}
    if seen != {(scene, view) for scene in scenes for view in ("nadir", "side")}:
        raise ValueError("Each real scene must have exactly one photo per view.")
    print(f"Extracted {len(seen)} original images from {len(scenes)} real scenes")


if __name__ == "__main__":
    main()
