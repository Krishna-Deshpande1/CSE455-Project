"""Shared FamNet counting helpers for the cube evaluation scripts."""

import numpy as np
import torch
from PIL import Image

from utils import MAPS, Scales, match_exemplars


def load_sample(path, transform):
    with Image.open(path) as source:
        return transform({"image": source.convert("RGB"), "lines_boxes": []})


def load_exemplars(artifact, max_size, device):
    """Rebuild the (feature maps, boxes) exemplar pairs stored by embed_rendered_exemplars.py."""
    if artifact["max_size"] != max_size:
        raise SystemExit("The exemplars were embedded at max size {0}, not {1}."
                         .format(artifact["max_size"], max_size))
    exemplars = {}
    for view, data in artifact["views"].items():
        exemplars[view] = [
            ({key: value.to(device) for key, value in data["maps"][source["image"]].items()},
             box.unsqueeze(0))
            for source, box in zip(data["sources"], data["boxes"], strict=True)
        ]
    return exemplars


def density_map(target_maps, exemplars, regressor, density_threshold=0.0):
    features = [match_exemplars(target_maps, boxes, MAPS, Scales, reference_feature_maps=maps)
                for maps, boxes in exemplars]
    density = regressor(torch.cat(features, dim=1))
    if density_threshold > 0:
        density.masked_fill_(density < density_threshold, 0)
    return density


def count(target_maps, exemplars, regressor, density_threshold=0.0):
    return density_map(target_maps, exemplars, regressor, density_threshold).sum().item()


def summarize(rows):
    actual = np.array([int(row["n_red"]) for row in rows])
    predicted = np.array([float(row["predicted_red"]) for row in rows])
    rounded = np.floor(predicted + 0.5)
    error = predicted - actual
    return {
        "images": len(rows),
        "mean_actual": float(actual.mean()),
        "mean_predicted": float(predicted.mean()),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean()),
        "exact": int(np.sum(rounded == actual)),
        "exact_fraction": float(np.mean(rounded == actual)),
        "within_one_fraction": float(np.mean(np.abs(rounded - actual) <= 1)),
    }
