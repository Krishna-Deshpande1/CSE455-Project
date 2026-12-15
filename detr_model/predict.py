"""Predict the red-cube count and centers for one image."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from model import CubeDETR
from prepare import HEIGHT, VIEWS, WIDTH


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = CubeDETR(state["model"]["cameras"], backbone=state.get("backbone", "custom"),
                     predict_boxes=state.get("predict_boxes", False),
                     depth_features=state.get("depth_features", False)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    with Image.open(args.image) as image:
        original_size = image.size
        resized = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None, ...]
    result = model(pixels.to(device).float().div_(255))
    scores = result["logits"][0].sigmoid()
    uv = result["uv"][0] * torch.tensor(original_size, device=device)
    selected = scores.argsort(descending=True)
    selected = selected[scores[selected] >= state["threshold"]]
    centers = [
        {"score": scores[index].item(), "camera_xyz": result["xyz"][0, index].tolist(),
         "image_xy": uv[index].tolist()}
        for index in selected
    ]
    if "boxes" in result:
        boxes = result["boxes"][0, selected] * torch.tensor(original_size * 2, device=device)
        for center, box in zip(centers, boxes.tolist(), strict=True):
            center["image_bbox_xyxy"] = box
    print(json.dumps({
        "predicted_count": len(centers),
        "predicted_view": VIEWS[result["view_logits"][0].argmax().item()],
        "centers": centers,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
