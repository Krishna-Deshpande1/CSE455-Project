"""Train and evaluate a single-image detector whose red-cube centers determine its count."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from model import COLS, ROWS, CubeDETR, feature_grid, fit_cameras, training_loss
from prepare import VIEWS


class Dataset:
    def __init__(self, path):
        self.images = np.load(path / "images.npy", mmap_mode="r")
        self.records = json.loads((path / "records.json").read_text())
        self.counts = np.array([row["n_red"] for row in self.records])

    def batch(self, indices, device):
        return torch.from_numpy(self.images[indices]).to(device).float().div_(255)


class TrainingTargets:
    def __init__(self, records, predict_boxes=False):
        capacity = max(row["n_red"] for row in records)
        self.counts = np.array([row["n_red"] for row in records])
        self.views = np.array([VIEWS.index(row["camera_position"]) for row in records])
        self.xyz = np.zeros((len(records), capacity, 3), dtype=np.float32)
        self.uv = np.zeros((2, len(records), capacity, 2), dtype=np.float32)
        self.anchors = np.zeros((2, len(records), capacity), dtype=np.int64)
        self.boxes = np.zeros((2, len(records), capacity, 4), dtype=np.float32) if predict_boxes else None
        self.valid = np.arange(capacity)[None, :] < self.counts[:, None]
        grid = feature_grid(ROWS, COLS).numpy()
        for i, row in enumerate(records):
            n = row["n_red"]
            uv = np.asarray(row["uv"], dtype=np.float32)
            self.xyz[i, :n] = row["xyz"]
            if self.boxes is not None:
                if "boxes" not in row or len(row["boxes"]) != n:
                    raise ValueError(f"Expected {n} bounding boxes for {row['scene_id']} ({row['camera_position']})")
                x0, y0, x1, y1 = np.asarray(row["boxes"], dtype=np.float32).T
                self.boxes[0, i, :n] = row["boxes"]
                self.boxes[1, i, :n] = np.column_stack((1 - x1, y0, 1 - x0, y1))
            for flipped in (0, 1):
                points = uv if not flipped else np.column_stack((1 - uv[:, 0], uv[:, 1]))
                self.uv[flipped, i, :n] = points
                distance = (points[:, None, :] - grid[None, :, :]) * [COLS, ROWS]
                _, anchors = linear_sum_assignment(np.square(distance).sum(-1))
                self.anchors[flipped, i, :n] = anchors

    def batch(self, indices, flips, device):
        targets = {
            "uv": self.uv[flips, indices],
            "xyz": self.xyz[indices],
            "anchors": self.anchors[flips, indices],
            "valid": self.valid[indices],
        }
        if self.boxes is not None:
            targets["boxes"] = self.boxes[flips, indices]
        targets = {key: torch.from_numpy(value).to(device) for key, value in targets.items()}
        targets["counts"] = self.counts[indices]
        return targets, torch.from_numpy(self.views[indices]).to(device)


def scene_split(records, seed):
    scenes = np.array(sorted({row["scene_id"] for row in records}))
    np.random.default_rng(seed).shuffle(scenes)
    count = len(scenes)
    scene_sets = (set(scenes[:8 * count // 10]), set(scenes[8 * count // 10:9 * count // 10]),
                  set(scenes[9 * count // 10:]))
    return tuple(np.array([i for i, row in enumerate(records) if row["scene_id"] in selected])
                 for selected in scene_sets)


def augment(images, flips):
    mask = torch.as_tensor(flips, device=images.device, dtype=torch.bool)[:, None, None, None]
    images = torch.where(mask, images.flip(-1), images)

    def random_gain(low, high, channels=1):
        return torch.empty(len(images), channels, 1, 1, device=images.device).uniform_(low, high)

    images = images.clamp_min(0.001).pow(random_gain(0.72, 1.5))
    gray = images.mean(dim=1, keepdim=True)
    images = gray + (images - gray) * random_gain(0.62, 1.35)
    images = images * random_gain(0.7, 1.4) * random_gain(0.88, 1.12, 3)
    return (images + random_gain(-0.055, 0.055)).clamp_(0, 1)


@torch.inference_mode()
def predict(model, data, indices, batch_size, device):
    model.eval()
    batches = []
    for start in range(0, len(indices), batch_size):
        image = data.batch(indices[start:start + batch_size], device)
        output = model(image)
        batch = {
            "scores": output["logits"].sigmoid().cpu().numpy(),
            "uv": output["uv"].cpu().numpy(),
            "xyz": output["xyz"].cpu().numpy(),
            "views": output["view_logits"].argmax(dim=1).cpu().numpy(),
        }
        if "boxes" in output:
            batch["boxes"] = output["boxes"].cpu().numpy()
        batches.append(batch)
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


def count_metrics(predicted, actual):
    error = predicted - actual
    return {
        "images": len(actual),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean()),
        "exact": float((error == 0).mean()),
        "within_one": float((np.abs(error) <= 1).mean()),
    }


def calibrate(scores, actual):
    thresholds = np.arange(5, 96) / 100
    counts = (scores[..., None] >= thresholds).sum(axis=1)
    error = counts - actual[:, None]
    best = np.lexsort((np.abs(thresholds - 0.5), np.abs(error.mean(axis=0)), np.abs(error).mean(axis=0)))[0]
    return float(thresholds[best]), count_metrics(counts[:, best], actual)


def center_metrics(predictions, records, keep):
    pixel_errors, xyz_errors = [], []
    total_true = sum(row["n_red"] for row in records)
    total_predictions = int(keep.sum())
    for i, row in enumerate(records):
        uv_error = predictions["uv"][i, keep[i], None, :] - np.asarray(row["uv"])[None, :, :]
        distance = np.linalg.norm(uv_error * [row["width"], row["height"]], axis=-1)
        estimates, targets = linear_sum_assignment(distance + (distance > 20) * 100_000)
        valid = distance[estimates, targets] <= 20
        estimates, targets = estimates[valid], targets[valid]
        pixel_errors.extend(distance[estimates, targets])
        error = predictions["xyz"][i, keep[i]][estimates] - np.asarray(row["xyz"])[targets]
        xyz_errors.extend(np.linalg.norm(error, axis=-1))
    matched = len(pixel_errors)
    return {
        "true_centers": total_true,
        "predicted_centers": total_predictions,
        "matched_within_20_px": matched,
        "precision_20_px": matched / max(total_predictions, 1),
        "recall_20_px": matched / total_true,
        "matched_mean_error_px": float(np.mean(pixel_errors)) if matched else None,
        "matched_mean_3d_error_cube_edges": float(np.mean(xyz_errors)) if matched else None,
        "matched_median_3d_error_cube_edges": float(np.median(xyz_errors)) if matched else None,
        "recall_within_one_cube_edge_3d_and_20_px": float(np.count_nonzero(np.asarray(xyz_errors) <= 1) / total_true),
    }


def box_metrics(predictions, records, keep):
    thresholds = (0.5, 0.75)
    matches = dict.fromkeys(thresholds, 0)
    true_count = sum(row["n_red"] for row in records)
    predicted_count = int(keep.sum())
    for i, row in enumerate(records):
        estimates = predictions["boxes"][i, keep[i]]
        truth = np.asarray(row["boxes"])
        start = np.maximum(estimates[:, None, :2], truth[None, :, :2])
        end = np.minimum(estimates[:, None, 2:], truth[None, :, 2:])
        overlap = np.maximum(end - start, 0).prod(axis=-1)
        estimate_area = (estimates[:, 2:] - estimates[:, :2]).prod(axis=-1)
        true_area = (truth[:, 2:] - truth[:, :2]).prod(axis=-1)
        iou = overlap / (estimate_area[:, None] + true_area - overlap)
        for threshold in thresholds:
            valid = iou >= threshold
            estimate, target = linear_sum_assignment(np.where(valid, 1 - iou, 100_000))
            matches[threshold] += int(valid[estimate, target].sum())
    return {
        f"iou_{threshold:.2f}": {
            "matched": matches[threshold],
            "precision": matches[threshold] / max(predicted_count, 1),
            "recall": matches[threshold] / true_count,
        }
        for threshold in thresholds
    }


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate(model, dataset, indices, threshold, batch_size, device, path, synthetic):
    predictions = predict(model, dataset, indices, batch_size, device)
    records = [dataset.records[i] for i in indices]
    actual = dataset.counts[indices]
    keep = predictions["scores"] >= threshold
    counts = keep.sum(axis=1)
    views = np.array([VIEWS.index(row["camera_position"]) for row in records])
    summary = {
        "overall": count_metrics(counts, actual),
        "by_view": {view: count_metrics(counts[views == i], actual[views == i]) for i, view in enumerate(VIEWS)},
        "by_true_count": {},
        "view_accuracy": float((views == predictions["views"]).mean()),
    }
    for low, high in ((1, 5), (6, 16), (17, 50)):
        mask = (actual >= low) & (actual <= high)
        if mask.any():
            summary["by_true_count"][f"{low}-{high}"] = count_metrics(counts[mask], actual[mask])
    if synthetic:
        summary["centers"] = center_metrics(predictions, records, keep)
        if "boxes" in predictions:
            summary["boxes"] = box_metrics(predictions, records, keep)

    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for i, record in enumerate(records):
            selected = np.flatnonzero(keep[i])
            selected = selected[np.argsort(-predictions["scores"][i, selected])]
            row = {key: value for key, value in record.items() if key not in ("uv", "xyz", "boxes")}
            row["predicted_view"] = VIEWS[predictions["views"][i]]
            row["predicted_count"] = int(counts[i])
            row["centers"] = [
                {"score": float(predictions["scores"][i, j]),
                 "camera_xyz": predictions["xyz"][i, j].tolist(),
                 "image_xy": (predictions["uv"][i, j] * [record["width"], record["height"]]).tolist()}
                for j in selected
            ]
            if "boxes" in predictions:
                image_scale = [record["width"], record["height"]] * 2
                for center, index in zip(row["centers"], selected, strict=True):
                    center["image_bbox_xyxy"] = (predictions["boxes"][i, index] * image_scale).tolist()
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)
    return summary


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def warm_start(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    expected_missing = {key for key in model.state_dict() if key.startswith("depth_features.")}
    if unexpected or (missing and set(missing) != expected_missing):
        raise ValueError(f"Incompatible warm-start checkpoint {path}: {missing}, {unexpected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=455)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--backbone", choices=("custom", "mobilenet_v3_small", "resnet50"))
    parser.add_argument("--imagenet-weights", type=Path, help="TorchVision ImageNet-1K checkpoint for the backbone")
    parser.add_argument("--predict-boxes", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warm-start", type=Path, help="Initialize the detector from a saved model.pt")
    parser.add_argument("--depth-weights", type=Path, help="Depth Anything V2 Small weights")
    parser.add_argument("--stop-at", type=int, help="Finish training before this Unix timestamp")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.epochs) < 1:
        parser.error("--batch-size, --threads, and --epochs must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.imagenet_weights and args.backbone not in ("mobilenet_v3_small", "resnet50"):
        parser.error("--imagenet-weights requires --backbone mobilenet_v3_small or resnet50")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    mixed_precision = cuda and torch.cuda.is_bf16_supported()
    synthetic = Dataset(args.data / "synthetic")
    real = Dataset(args.data / "real")
    train, validation, test = scene_split(synthetic.records, args.seed)
    splits = {
        split: sorted({synthetic.records[i]["scene_id"] for i in indices})
        for split, indices in (("train", train), ("validation", validation), ("test", test))
    }
    split_path = args.output / "split.json"
    if split_path.exists() and json.loads(split_path.read_text()) != splits:
        raise ValueError(f"{args.output} already uses a different scene split")
    atomic_json(split_path, splits)
    best_path = args.output / "model.pt"
    saved_best = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.exists() else {}
    backbone = args.backbone or saved_best.get("backbone", "custom")
    predict_boxes = args.predict_boxes if args.predict_boxes is not None else saved_best.get("predict_boxes", False)
    depth_features = args.depth_weights is not None or saved_best.get("depth_features", False)
    initialization = "imagenet1k_v1" if args.imagenet_weights else "random"
    if args.warm_start:
        initialization = "detector_checkpoint"
    if args.evaluate_only:
        initialization = saved_best.get("initialization", "random")
    configuration = {"backbone": backbone, "initialization": initialization, "predict_boxes": predict_boxes,
                     "depth_features": depth_features}
    if saved_best:
        saved_configuration = {key: saved_best.get(key, default)
                               for key, default in (("backbone", "custom"), ("initialization", "random"),
                                                    ("predict_boxes", False), ("depth_features", False))}
        if saved_configuration != configuration:
            raise ValueError(f"{args.output} already contains a model with a different configuration")

    cameras = fit_cameras([synthetic.records[i] for i in train])
    latest = args.output / "latest.pt"
    depth_weights = args.depth_weights if not latest.exists() and not args.evaluate_only else None
    model = CubeDETR(cameras, backbone, args.imagenet_weights, predict_boxes=predict_boxes,
                     depth_features=depth_features, depth_weights=depth_weights)
    if args.warm_start and not latest.exists() and not args.evaluate_only:
        warm_start(model, args.warm_start)
    model = model.to(device=device, memory_format=torch.channels_last)
    parameters = sum(value.numel() for value in model.parameters())
    trainable_parameters = [param for param in model.parameters() if param.requires_grad]
    if model.depth_features is not None:
        depth_ids = {id(param) for param in model.depth_features.prior.parameters() if param.requires_grad}
        parameter_groups = [
            {"params": [param for param in trainable_parameters if id(param) not in depth_ids]},
            {"params": [param for param in trainable_parameters if id(param) in depth_ids],
             "lr": 0.07 * args.learning_rate},
        ]
        optimizer = torch.optim.AdamW(parameter_groups, lr=args.learning_rate, weight_decay=0.01, fused=cuda)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: 0.075 + 0.925 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=0.01, fused=cuda)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs,
                                                               eta_min=args.learning_rate * 0.075)
    history, best_mae, first_epoch = [], float("inf"), 1
    if latest.exists() and not args.evaluate_only:
        state = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_mae, first_epoch = state["history"], state["best_mae"], state["epoch"] + 1
    if saved_best:
        best_mae = min(best_mae, saved_best["validation"]["mae"])
    epochs = range(first_epoch, args.epochs + 1) if not args.evaluate_only else range(0)
    if epochs:
        targets = TrainingTargets(synthetic.records, predict_boxes=predict_boxes)
        trainable_count = sum(value.numel() for value in trainable_parameters)
        print(f"Training {backbone} ({initialization}, {trainable_count:,}/{parameters:,} trainable weights) on {device}, "
              f"split {len(train)}/{len(validation)}/{len(test)}")
    for epoch in epochs:
        remaining = args.stop_at - time.time() if args.stop_at else float("inf")
        recent_time = history[-1]["seconds"] if history else 0
        if best_path.exists() and remaining < 1.15 * recent_time:
            print(f"Ending training before the allocation expires after epoch {epoch - 1}", flush=True)
            break
        start = time.monotonic()
        model.train()
        torch.manual_seed(args.seed + epoch)
        rng = np.random.default_rng(args.seed + epoch)
        shuffled = rng.permutation(train)
        total_loss = torch.zeros((), device=device)
        for indices in np.array_split(shuffled, int(np.ceil(len(shuffled) / args.batch_size))):
            flips = rng.integers(0, 2, len(indices))
            images = augment(synthetic.batch(indices, device), flips)
            target, view = targets.batch(indices, flips, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                output = model(images, view)
            loss = training_loss(output, target, view)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total_loss += loss.detach() * len(indices)
        scheduler.step()
        val_scores = predict(model, synthetic, validation, args.batch_size, device)["scores"]
        threshold, metrics = calibrate(val_scores, synthetic.counts[validation])
        entry = {"epoch": epoch, "loss": float(total_loss / len(train)), "threshold": threshold,
                 "validation": metrics, "seconds": round(time.monotonic() - start, 1)}
        history.append(entry)
        print(json.dumps(entry, allow_nan=False), flush=True)
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            save_checkpoint(best_path, {"model": model.state_dict(), "threshold": threshold,
                                       "epoch": epoch, "validation": metrics, **configuration})
        save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history,
                                 "best_mae": best_mae})
        atomic_json(args.output / "history.json", history)

    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    threshold = best["threshold"]
    summary = {
        **configuration,
        "epoch": best["epoch"],
        "threshold": threshold,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(device) if cuda else "CPU",
        "parameters": parameters,
        "warm_start": str(args.warm_start) if args.warm_start else None,
        "dataset_revisions": {name: json.loads((args.data / name / "source.json").read_text())["revision"]
                              for name in ("synthetic", "real")},
        "validation_count": best["validation"],
        "synthetic_test": evaluate(model, synthetic, test, threshold, args.batch_size, device,
                                   args.output / "synthetic_predictions.jsonl", synthetic=True),
        "real": evaluate(model, real, np.arange(len(real.records)), threshold, args.batch_size, device,
                         args.output / "real_predictions.jsonl", synthetic=False),
    }
    baseline_count = int(np.median(synthetic.counts[train]))
    summary["real_training_median_baseline"] = {
        "fixed_count": baseline_count,
        **count_metrics(np.full(len(real.records), baseline_count), real.counts),
    }
    atomic_json(args.output / "metrics.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
