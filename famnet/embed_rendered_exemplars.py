"""Embed rendered red cubes with FamNet's ResNet50-FPN backbone.

The synthetic Cubes Counting Database renders the same tabletop from the two
cameras used by the real photos. Three isolated red cubes per camera are chosen
from the saved cube boxes, spanning the projected box sizes, and each source
render is passed through the pretrained FamNet backbone. The resulting feature
maps plus the exemplar boxes are written to a single artifact that the real-data
evaluation reuses, so the exemplars are only embedded once.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

from model import Resnet50FPN
from utils import MAX_HW, resizeImage

VIEWS = ("nadir", "side")


def sha256(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def clearance(box, others):
    """Smallest pixel gap between a yxyx box and the other cubes (negative if overlapping)."""
    y1, x1, y2, x2 = box
    return min((max(a - y2, y1 - c, b - x2, x1 - d) for a, b, c, d in others), default=math.inf)


def cube_box(cube):
    """Convert a cube_positions bbox from xyxy floats to the integer yxyx boxes FamNet uses."""
    x1, y1, x2, y2 = cube["bbox"]
    return [int(math.floor(y1)), int(math.floor(x1)), int(math.ceil(y2)), int(math.ceil(x2))]


def candidates(records, view, color):
    for record in records:
        if record["camera_position"] != view:
            continue
        cubes = [cube for cube in record["cubes"] if cube["center_in_frame"]]
        boxes = [cube_box(cube) for cube in cubes]
        for index, cube in enumerate(cubes):
            if cube["color"] != color:
                continue
            box = cube_box(cube)
            width, height = record["width"], record["height"]
            if min(box[0], box[1], height - box[2], width - box[3]) < 12:
                continue
            gap = clearance(box, boxes[:index] + boxes[index + 1:])
            if gap <= 0:
                continue
            side = math.sqrt((box[2] - box[0]) * (box[3] - box[1]))
            yield side, record, cube["cube_index"], box, gap


def choose(records, view, color):
    pool = sorted(candidates(records, view, color),
                  key=lambda item: (item[0], item[1]["image"], item[2]))
    spaced = [item for item in pool if item[4] > 10]
    if len({item[1]["image"] for item in spaced}) >= 3:
        pool = spaced
    if len({item[1]["image"] for item in pool}) < 3:
        raise ValueError("Expected three distinct renders with isolated {0} cubes in the {1} view"
                         .format(color, view))
    references, used = [], set()
    for quantile in (0.25, 0.5, 0.75):
        desired = pool[round(quantile * (len(pool) - 1))][0]
        side, record, index, box, gap = min(
            (item for item in pool if item[1]["image"] not in used),
            key=lambda item: (abs(item[0] - desired), item[1]["image"], item[2]),
        )
        used.add(record["image"])
        references.append({
            "image": record["image"], "scene_id": record["scene_id"], "cube_index": index,
            "box_yxyx": box, "side_px": round(side, 1), "clearance_px": round(gap, 1),
            "exposure_ev": record["exposure_ev"],
        })
    return references


def load_shard(path):
    columns = ("image", "camera_position", "scene_id", "layout", "exposure_ev", "n_red", "n_black",
               "cube_positions")
    records = []
    for row in pq.read_table(path, columns=list(columns)).to_pylist():
        with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
            width, height = image.size
        records.append({
            "image": "{0}_{1}.png".format(row["scene_id"], row["camera_position"]),
            "scene_id": row["scene_id"], "camera_position": row["camera_position"],
            "layout": row["layout"], "exposure_ev": row["exposure_ev"],
            "n_red": row["n_red"], "n_black": row["n_black"],
            "width": width, "height": height, "bytes": row["image"]["bytes"],
            "cubes": [{"cube_index": cube["cube_index"], "color": cube["color"],
                       "bbox": cube["bbox"], "center_in_frame": cube["center_in_frame"]}
                      for cube in row["cube_positions"]],
        })
    return records


def embed(references, records, backbone, transform, device):
    by_image = {record["image"]: record for record in records}
    maps, boxes, previews = {}, [], []
    for reference in references:
        record = by_image[reference["image"]]
        with Image.open(io.BytesIO(record["bytes"])) as source:
            rgb = source.convert("RGB")
            sample = transform({"image": rgb, "lines_boxes": [reference["box_yxyx"]]})
            y1, x1, y2, x2 = reference["box_yxyx"]
            crop = rgb.crop((max(0, x1 - 12), max(0, y1 - 12), x2 + 13, y2 + 13))
        if reference["image"] not in maps:
            maps[reference["image"]] = {
                key: value.cpu() for key, value in
                backbone(sample["image"].unsqueeze(0).to(device)).items()
            }
        boxes.append(sample["boxes"])
        previews.append((reference, crop))
    return maps, boxes, previews


def write_preview(previews, path, columns=3):
    cell_w, cell_h = 320, 210
    rows = max(1, math.ceil(len(previews) / columns))
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    for index, (reference, crop) in enumerate(previews):
        row, column = divmod(index, columns)
        left, top = column * cell_w, row * cell_h
        draw.text((left + 12, top + 8), "{0} · {1} · {2:.0f}px".format(
            reference["scene_id"], reference["image"].split("_")[-1].split(".")[0],
            reference["side_px"]), fill="black")
        crop.thumbnail((cell_w - 24, cell_h - 34))
        sheet.paste(crop, (left + 12, top + 28))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True,
                        help="Directory of synthetic Parquet shards with manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="Embedding .pt file")
    parser.add_argument("--preview", type=Path, help="Optional PNG contact sheet of the exemplars")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "weights" / "FamNet_Save1.pth")
    parser.add_argument("--max-size", type=int, default=MAX_HW)
    parser.add_argument("--color", default="red", choices=("red", "black"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 0 < args.max_size <= MAX_HW:
        parser.error("--max-size must be in (0, {0}].".format(MAX_HW))

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    manifest = json.loads((args.synthetic / "manifest.json").read_text())
    shard = args.synthetic / manifest["files"][0]["name"]
    records = load_shard(shard)
    print("Loaded {0} renders from {1}".format(len(records), shard.name), flush=True)

    references = {view: choose(records, view, args.color) for view in VIEWS}
    backbone = Resnet50FPN().to(device).eval()
    transform = resizeImage(args.max_size)
    artifact = {
        "dataset": manifest["repository"], "revision": manifest["revision"],
        "shard": shard.name, "shard_sha256": manifest["files"][0]["sha256"],
        "color": args.color, "max_size": args.max_size,
        "backbone": "famnet_resnet50_fpn", "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint), "views": {},
    }
    previews = []
    with torch.no_grad():
        for view in VIEWS:
            maps, boxes, view_previews = embed(references[view], records, backbone, transform, device)
            artifact["views"][view] = {"maps": maps, "boxes": boxes,
                                       "sources": [reference for reference, _ in view_previews]}
            previews.extend(view_previews)
            print("Embedded {0} {1} exemplars from {2} renders".format(
                len(boxes), args.color, len(maps)), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print("Wrote {0} ({1:.1f} MB)".format(args.output, args.output.stat().st_size / 1e6), flush=True)
    if args.preview is not None:
        write_preview(previews, args.preview)
        print("Wrote preview to {0}".format(args.preview), flush=True)


if __name__ == "__main__":
    main()
