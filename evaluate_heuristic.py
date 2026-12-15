#!/usr/bin/env python3

"""This is our evaluate_heuristic.py file. This file will run the cube_counter.py on the local dataset and save cumulative count results.
    We're primarily interested in the classifying the amount of red cube counts in each image, and also add the black cube counts
    as an additional data point"""
from __future__ import annotations

# Importing necessary files, packages, modules, and environment variables
import csv
import os
from pathlib import Path

# Setting up paths for the dataset and output directories. Dataset is stored in a separate folder from the results.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "cube_dataset" / "cubes-counting-database" / "data"
OUT_DIR = ROOT / "results" / "cube-counter-direct"
os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(OUT_DIR / ".cache"))

# Importing the necessary libraries for plotting and numerical operations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Loading the dataset. If the datasets package is not installed, it will raise an error and suggest installing it.
try:
    from datasets import load_dataset
except ImportError as exc:
    raise SystemExit("Missing evaluation dependency; install it with: python -m pip install datasets") from exc

# Importing the cube counting function from cube_counter.py. The cube_counter.py file contains our heuristic algorithm for
# counting the red and black cubes in the images and classifying how many red cubes are present in each image.
from cube_counter import count_cubes

# Constants for layouts and camera views used in the evaluation
LAYOUTS = ("spread", "clustered", "stacked")
CAMERAS = (("nadir", "Overhead"), ("side", "Side"))
RED_COLOR = "#377fa8"

# Function to create a cumulative plot of exact red-count matches based on camera view (side or top-down) and 
# layout (spread, clustered, stacked)
def make_cumulative_plot(rows: list[dict], path: Path) -> None:
    """Plot cumulative exact red-count matches by camera view and cube layout."""

    # Creating our subplots for the cumulative red cube counts. The subplots will be arranged in a 3x2 grid, with each row representing a layout and each column representing a camera view.
    figure, axes = plt.subplots(3, 2, figsize=(14, 10), sharey=True, squeeze=False)
    figure.suptitle("Cumulative red cube counts", fontsize=17, fontweight="bold", y=0.995)

    # Iterating through each layout of cubes (spread, stacked, clustered) and camera view (top-down or side-view)
    # to plot the cumulative exact red-count matches from each picture
    # For each combination of layout and camera view, we filter the rows to get the relevant data, sort it, 
    # and then plot the cumulative counts of exact matches against the possible counts.
    for row_index, layout in enumerate(LAYOUTS):
        for camera_index, (camera, camera_title) in enumerate(CAMERAS):
            
            # Setting up the axes for the current subplot based on the current row's cube layout and camera view
            # Creating an ordered list of the relevant rows based on the current layout and camera view, 
            # sorted by the red cubes, noise ratio, replicate, and unique identifier (parameters/variables in our dataset)
            axis = axes[row_index, camera_index]
            subset = [row for row in rows
                      if row["camera_position"] == camera and row["layout"] == layout]
            ordered = sorted(subset, key=lambda row: (
                int(row["n_red"]), float(row["noise_ratio"]),
                int(row["replicate"]), row["uid"]))

            # Calculating the exact red cube counts, count labels (red | black) per image, the plot positions (along x-axis to help
            # us plot our data points), and the cumulative correct predictions for the current subset of data
            plot_positions = list(range(1, len(ordered) + 1))
            count_labels = [f"{row['n_red']}|{row['n_black']}" for row in ordered]
            correct_reds = np.cumsum([
                int(row["pred_red"] == row["n_red"]) for row in ordered
            ]).tolist()

            # Plotting actual vs expected counts. Actual counts will increment by one each tick, while execpted counts will increment
            # when the heuristic gives a correct result, and stay the same when it doesn't
            axis.plot(plot_positions, plot_positions, color="#aaa", linestyle="--",
                    linewidth=1.4, label="Target correct")
            axis.plot(plot_positions, correct_reds, color=RED_COLOR, marker="o",
                    markersize=2.8, linewidth=1.5, label="Heuristic correct")

            # Determining the exact number of cumulative correct red cubes and determining the accuracy
            total = int(correct_reds[-1]) if correct_reds else 0
            accuracy = 100 * total / len(ordered) if ordered else 0.0

            # Setting the title for the current subplot, which includes the camera view, layout, total correct predictions, 
            # and accuracy percentage
            axis.set_title(
                f"{camera_title} · {layout.title().replace('Spread', 'Spread out')} "
                f"({total}/{len(ordered)}, {accuracy:.1f}%)",
                fontsize=10, fontweight="bold", color="#26354d")
            
            # Setting the x-ticks for the current subplot to be (red | black), which represent the ground-truth red cube count and black 
            # cube count for each image.
            axis.set_xticks(plot_positions, count_labels, rotation=55, ha="right", fontsize=7)
            axis.set_xlabel("Ground-truth red cube count | black cube count", fontsize=9)

            # Setting the y-label for the current subplot to be "Cumulative exact red-counts" for the first camera view (top-down) only,
            if camera_index == 0:
                axis.set_ylabel("Cumulative exact red-counts")

            # Adding grid lines and a legend to each subplot for better readability 
            axis.grid(True, alpha=0.25, linestyle="--")
            axis.legend(loc="upper left", fontsize=8, frameon=False)

    # Adding a footer to the figure that explains what each marker represents in the plot, 
    # adjusting the layout of the figure to ensure that all elements fit well, and 
    # saving the figure to the specified path
    figure.text(0.5, 0.008,
             "Each marker is an image with an exact red-count match",
             ha="center", fontsize=9, color="#53627a")
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


# Main function to create our plots once we've gotten our results from our heuristic algorithm
def main() -> None:
    """Load local images, call the heuristic once per image, and save results."""

    # Checking if the dataset directory exists and contains Parquet files. 
    # If not, we'll raises a SystemExit error with an appropriate message.
    if not DATA_DIR.exists():
        raise SystemExit(f"Dataset not found at {DATA_DIR}")
    shards = sorted(DATA_DIR.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"No Parquet shards found in {DATA_DIR}")

    # Loading the dataset from the Parquet files 
    dataset = load_dataset(
        "parquet", data_files=[str(path) for path in shards], split="train",
        cache_dir=str(ROOT / "cube_dataset" / ".hf-cache"))
    
    # Iterating through each image in the dataset, converting it to the appropriate format for the cube counting function,
    # and storing the results in a list of dictionaries. 
    # Each dictionary contains the unique identifier, ground-truth counts, predicted counts, camera position, layout, 
    # noise ratio, and replicate number for each image.
    rows = []
    for index, source in enumerate(dataset):

        # Dataset images are RGB; cube_counter expects OpenCV's BGR channel order.
        rgb = np.asarray(source["image"].convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        # Determine the results for each image by applying our heuristic algorithm
        counts, _, _ = count_cubes(bgr)
        rows.append({
            "uid": source["uid"],
            "n_red": int(source["n_red"]),
            "pred_red": int(counts["red"]),
            "n_black": int(source["n_black"]),
            "pred_black": int(counts["black"]),
            "camera_position": source["camera_position"],
            "layout": source["layout"],
            "noise_ratio": float(source["noise_ratio"]),
            "replicate": int(source["replicate"]),
        })
        if (index + 1) % 25 == 0 or index + 1 == len(dataset):
            print(f"Evaluated {index + 1}/{len(dataset)} images")

    # Creating the output directory (if it doesn't exist), saving the predictions to a CSV file, generating the cumulative plot,
    # and saving a summary of the evaluation results to a text file. 
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = OUT_DIR / "predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Generating the cumulative plot of exact red-count matches and saving it to a PNG file
    plot_path = OUT_DIR / "cumulative-exact-counts.png"
    make_cumulative_plot(rows, plot_path)

    # Saving a summary of the heuristic algorithm evaluation results to a text file
    summary_path = OUT_DIR / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Images evaluated: {len(rows)}\n")
        exact = sum(row["n_red"] == row["pred_red"] for row in rows)
        mae = sum(abs(row["n_red"] - row["pred_red"]) for row in rows) / len(rows)
        handle.write(f"Red exact matches: {exact}/{len(rows)} ({100 * exact / len(rows):.2f}%)\n")
        handle.write(f"Red mean absolute count error: {mae:.3f}\n")
    print(f"Saved cumulative graph to {plot_path}")
    print(f"Saved per-image predictions to {predictions_path}")
    print(summary_path.read_text(encoding="utf-8"))

# Entry point to our program
if __name__ == "__main__":
    main()
