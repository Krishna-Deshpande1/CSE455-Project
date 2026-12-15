"""Count red cubes in the real photos with the embedded rendered exemplars."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from famnet_counting import count, load_exemplars, load_sample, summarize
from model import CountRegressor, Resnet50FPN
from utils import MAX_HW, resizeImage


def groups(rows):
    result = {"all": {"all": rows}}
    for view in sorted({row["camera_position"] for row in rows}):
        result[view] = {"all": [row for row in rows if row["camera_position"] == view]}
        for layout in sorted({row["layout"] for row in rows}):
            result[view][layout] = [row for row in result[view]["all"] if row["layout"] == layout]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True, help="Extracted photos and labels.csv")
    parser.add_argument("--embeddings", type=Path, required=True, help="Artifact from embed_rendered_exemplars.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "weights" / "FamNet_Save1.pth")
    parser.add_argument("--max-size", type=int, default=MAX_HW)
    parser.add_argument("--density-threshold", type=float, default=0.0)
    parser.add_argument("--limit", type=int, help="Only evaluate the first N images (smoke test)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not math.isfinite(args.density_threshold) or args.density_threshold < 0:
        parser.error("--density-threshold must be finite and non-negative.")
    if not 0 < args.max_size <= MAX_HW:
        parser.error("--max-size must be in (0, {0}].".format(MAX_HW))

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    transform = resizeImage(args.max_size)
    artifact = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    exemplars = load_exemplars(artifact, args.max_size, device)
    with (args.real / "labels.csv").open(newline="") as file:
        labels = list(csv.DictReader(file))
    if args.limit is not None:
        labels = labels[:args.limit]
    backbone = Resnet50FPN().to(device).eval()
    regressor = CountRegressor(6, pool="mean").to(device).eval()
    regressor.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    args.output.mkdir(parents=True, exist_ok=True)

    predictions = []
    with (args.output / "predictions.csv").open("x", newline="") as output, torch.no_grad():
        writer = csv.DictWriter(output, fieldnames=[*labels[0], "predicted_red"])
        writer.writeheader()
        for index, row in enumerate(labels, start=1):
            sample = load_sample(args.real / row["image"], transform)
            target_maps = backbone(sample["image"].unsqueeze(0).to(device))
            value = count(target_maps, exemplars[row["camera_position"]], regressor,
                          args.density_threshold)
            if not math.isfinite(value):
                raise ValueError("Non-finite prediction for {0}".format(row["image"]))
            prediction = {**row, "predicted_red": value}
            writer.writerow(prediction)
            predictions.append(prediction)
            if index == 1 or index % 12 == 0 or index == len(labels):
                output.flush()
                print("Evaluated {0}/{1} images".format(index, len(labels)), flush=True)

    results = {
        "dataset": artifact["dataset"],
        "revision": artifact["revision"],
        "embeddings": str(args.embeddings),
        "exemplars": {view: [{"image": source["image"], "scene_id": source["scene_id"],
                              "cube_index": source["cube_index"], "box_yxyx": source["box_yxyx"]}
                             for source in data["sources"]]
                      for view, data in artifact["views"].items()},
        "max_image_side": args.max_size,
        "density_threshold": args.density_threshold,
        "images": len(predictions),
        "scenes": len({row["scene_id"] for row in predictions}),
        "metrics": {view: {layout: summarize(rows) for layout, rows in by_layout.items()}
                    for view, by_layout in groups(predictions).items()},
    }
    with (args.output / "metrics.json").open("x") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")
    overall = results["metrics"]["all"]["all"]
    print("Exact {0}/{1} ({2:.1%}); MAE {3:.2f}; bias {4:+.2f}".format(
        overall["exact"], overall["images"], overall["exact_fraction"],
        overall["mae"], overall["bias"]), flush=True)


if __name__ == "__main__":
    main()
