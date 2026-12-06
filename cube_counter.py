#!/usr/bin/env python3
"""Heuristic red/black cube counter for a mostly white capture area.

Uses HSV color segmentation, light smoothing, morphology and connected components.
Install: python -m pip install opencv-python
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

@dataclass
class Detection:
    """One connected color region that passed the geometric filters."""
    color: str
    bbox: tuple[int, int, int, int]
    area: int
    confidence: float


def count_cubes(image: np.ndarray, min_area: int = 350,
                red_saturation: int = 70, red_value: int = 45,
                black_value: int = 90, close_size: int = 7,
                open_size: int = 3) -> tuple[dict[str, int], list[Detection], dict[str, np.ndarray]]:
    """Return color counts, component detections, and masks for inspection.

    Tune thresholds to the camera, lighting, and cube size. Areas are pixels at
    the input resolution; min_area should scale with image size.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR color image")
    # Small median filter suppresses sensor speckle without erasing cube edges.
    blur = cv2.medianBlur(image, 5)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # OpenCV hue is 0..179 (half the degrees used in many HSV diagrams).
    # Red straddles hue zero, so accept a short range at both ends of the scale.
    red = (((h <= 12) | (h >= 170)) & (s >= red_saturation) & (v >= red_value)).astype(np.uint8) * 255
    # Black has low value; hue is not useful for nearly gray pixels. This loose
    # saturation ceiling rejects strongly colored dark regions, but not shadows.
    black = ((v <= black_value) & (s <= 190)).astype(np.uint8) * 255

    # Morphology works on binary masks: closing fills small holes/gaps, while
    # opening removes small isolated specks. Kernel sizes are in pixels.
    kclose = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    kopen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    masks = {}
    detections: list[Detection] = []
    for name, raw in (("red", red), ("black", black)):
        clean = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kclose)
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kopen)
        masks[name] = clean
        # 8-connectivity treats diagonal neighboring pixels as part of one region.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        for idx in range(1, n):
            x, y, w, h_box, area = map(int, stats[idx])
            if area < min_area:
                continue
            # Reject long thin tape/background artifacts. Cubes can look oblique,
            # so keep this deliberately generous and use fill only as a cue.
            aspect = max(w / max(h_box, 1), h_box / max(w, 1))
            if aspect > 4.5:
                continue
            # Fill ratio and aspect ratio are rough shape cues, not a cube model.
            component = labels[y:y+h_box, x:x+w] == idx
            fill = area / max(w * h_box, 1)
            # This hand-built score is only a ranking/debug hint, not a probability.
            confidence = float(np.clip(0.55 + 0.35 * min(fill / 0.5, 1.0) - 0.08 * max(aspect - 2.0, 0), 0, 1))
            detections.append(Detection(name, (x, y, w, h_box), area, confidence))
    counts = {c: sum(d.color == c for d in detections) for c in ("red", "black")}
    return counts, detections, masks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--min-area", type=int, default=350)
    ap.add_argument("--red-saturation", type=int, default=70)
    ap.add_argument("--red-value", type=int, default=45)
    ap.add_argument("--black-value", type=int, default=90)
    ap.add_argument("--out", type=Path, help="Optional path for annotated image")
    ap.add_argument("--masks", type=Path, help="Optional directory to save masks")
    args = ap.parse_args()
    # OpenCV loads color images in BGR channel order, as expected by count_cubes.
    image = cv2.imread(str(args.image))
    if image is None:
        ap.error(f"could not read image: {args.image}")
    counts, detections, masks = count_cubes(image, args.min_area, args.red_saturation, args.red_value, args.black_value)
    print(f"red={counts['red']} black={counts['black']} total={sum(counts.values())}")
    for d in detections:
        print(f"{d.color:5} bbox={d.bbox} area={d.area} confidence={d.confidence:.2f}")
    if args.out:
        # Draw one rectangle for every kept component; colors here are BGR too.
        vis = image.copy()
        for d in detections:
            x, y, w, h_box = d.bbox
            color = (0, 0, 255) if d.color == "red" else (255, 160, 0)
            cv2.rectangle(vis, (x, y), (x+w, y+h_box), color, 2)
            cv2.putText(vis, d.color, (x, max(y-6, 14)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        cv2.imwrite(str(args.out), vis)
    if args.masks:
        # Each mask is white where that color's HSV rule matched and black elsewhere.
        args.masks.mkdir(parents=True, exist_ok=True)
        for name, mask in masks.items():
            cv2.imwrite(str(args.masks / f"{name}_mask.png"), mask)

if __name__ == "__main__":
    main()
