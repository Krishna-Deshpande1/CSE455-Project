"""Interactive data collection: toss cubes, shoot with two cameras, append to a HF dataset.

Usage: python collect.py --repo user/name
Needs a Hugging Face token (`huggingface-cli login` or HF_TOKEN).
"""
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

LEVELS = [1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 35, 50]
NOISES = [0, 0.5, 1, 2]
EXCLUDED = {(1, 0.5), (50, 2)}  # (n_red, noise) combos that don't exist
BLACK_OVERRIDE = {(35, 2): 50}  # (n_red, noise) -> n_black when 2x would be too many cubes
CAMERA_BODY = "C920"  # both cameras
ARRANGEMENT = "tossed"  # this script only ever tosses
CAMERAS = {"nadir": 0, "side": 1}  # camera_position -> cv2 device index
LAYOUTS = {1: "spread", 2: "clustered", 3: "stacked"}  # replicate -> layout label
WARMUP_FRAMES = 5
ANNOTATORS: list[str] = []  # names for the human_annotator ClassLabel; fill in before labelling
SHARD_DIR = Path("shards")


_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_ulid():
    """26-char ULID: 48-bit ms timestamp + 80 random bits, Crockford base32 (sorts by time)."""
    n = (int(time.time() * 1000) << 80) | int.from_bytes(os.urandom(10), "big")
    return "".join(_CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


def cells():
    """Yield (level_index, n_red, noise, n_black) in collection order."""
    for i, n_red in enumerate(LEVELS, start=1):
        for noise in NOISES:
            if (n_red, noise) in EXCLUDED:
                continue
            yield i, n_red, noise, BLACK_OVERRIDE.get((n_red, noise), math.ceil(noise * n_red))


def build_rows(cell, replicate, scene_id, experiment_id, lighting, shots, captured_at):
    """Two rows (nadir, side) for one physical toss. `shots` maps position -> PNG/JPEG bytes."""
    level_index, n_red, noise, n_black = cell
    return [
        {
            "image": {"bytes": shots[pos], "path": None},
            "n_red": n_red,
            "n_black": n_black,
            "camera_position": pos,
            "lighting": lighting,
            "arrangement": ARRANGEMENT,
            "noise_ratio": float(noise),
            "level_index": level_index,
            "scene_id": scene_id,
            "experiment_id": experiment_id,
            "replicate": replicate,
            "layout": LAYOUTS[replicate],
            "camera_body": CAMERA_BODY,
            "captured_at": captured_at,
            "human_annotator": [],
            "human_count_red": [],
            "human_count_black": [],
        }
        for pos in CAMERAS
    ]


def features():
    from datasets import ClassLabel, Features, Image, Sequence, Value

    return Features({
        "image": Image(),
        "n_red": Value("int32"),
        "n_black": Value("int32"),
        "camera_position": Value("string"),  # nadir | side
        "lighting": Value("string"),  # diffuse | hard
        "arrangement": Value("string"),  # tossed | placed
        "noise_ratio": Value("float32"),
        "level_index": Value("int8"),
        "scene_id": Value("string"),  # ULID, one per physical toss
        "experiment_id": Value("string"),  # ULID, one per red/black combination (shared by its replicates)
        "replicate": Value("int8"),
        "layout": Value("string"),  # spread | clustered | stacked
        "camera_body": Value("string"),
        "captured_at": Value("timestamp[s, tz=UTC]"),
        "human_annotator": Sequence(ClassLabel(names=ANNOTATORS)),
        "human_count_red": Sequence(Value("int32")),
        "human_count_black": Sequence(Value("int32")),
    })


def push_toss(repo, rows, scene_id):
    from datasets import Dataset
    from huggingface_hub import HfApi

    SHARD_DIR.mkdir(exist_ok=True)
    path = SHARD_DIR / f"scene-{scene_id}.parquet"
    Dataset.from_list(rows, features=features()).to_parquet(str(path))  # local backup first
    HfApi().upload_file(
        path_or_fileobj=str(path), path_in_repo=f"data/{path.name}",
        repo_id=repo, repo_type="dataset", commit_message=f"scene {scene_id}",
    )


class Cameras:
    def __init__(self):
        import cv2

        self.cv2 = cv2
        self.caps = {pos: cv2.VideoCapture(idx) for pos, idx in CAMERAS.items()}
        for pos, cap in self.caps.items():
            if not cap.isOpened():
                raise RuntimeError(f"cannot open {pos} camera (index {CAMERAS[pos]})")

    def shoot(self):
        """Grab one frame per camera; discard a few first so the buffer isn't stale."""
        shots = {}
        for pos, cap in self.caps.items():
            for _ in range(WARMUP_FRAMES):
                cap.read()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{pos} camera returned no frame")
            ok, buf = self.cv2.imencode(".png", frame)
            shots[pos] = buf.tobytes()
        return shots

    def release(self):
        for cap in self.caps.values():
            cap.release()


def ask(prompt, choices):
    while True:
        v = input(f"{prompt} {choices}: ").strip().lower()
        if v in choices:
            return v
        print("  invalid, try again")


STATE_FILE = Path("collect_state.json")


def load_state(repo):
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text())
        if st.get("repo") == repo:
            return st
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HF dataset repo id, e.g. user/name")
    args = ap.parse_args()

    all_cells = list(cells())
    st = load_state(args.repo)
    if st and (st["cell_idx"] >= st.get("stop_idx", len(all_cells))):
        st = None  # previous run finished
    if st:
        print(f"Saved session: {st['lighting']} light, {st['n_tosses']} tosses/cell; next = level {all_cells[st['cell_idx']][0]}, "
              f"noise {all_cells[st['cell_idx']][2]}, toss {st['rep']}.")
        if ask("Resume it?", ["y", "n"]) == "n":
            st = None
    if not st:
        st = {
            "repo": args.repo,
            "lighting": ask("Lighting", ["diffuse", "hard"]),
            "n_tosses": int(ask("Tosses per cell", ["1", "2", "3"])),
            "cell_idx": 0,
            "rep": 1,
            "experiment_id": new_ulid(),
        }
        STATE_FILE.write_text(json.dumps(st))

    cams = Cameras()
    try:
        while st["cell_idx"] < st.get("stop_idx", len(all_cells)):
            cell = all_cells[st["cell_idx"]]
            level_index, n_red, noise, n_black = cell
            rep = st["rep"]
            scene_id = new_ulid()
            print(f"\n[level {level_index}/12, noise {noise}, toss {rep}/{st['n_tosses']}, scene {scene_id}]")
            print(f"  Prepare {n_red} RED and {n_black} BLACK cubes.")
            input(f"  Toss them as {LAYOUTS[rep].upper()}, then press Enter to shoot... ")
            captured_at = datetime.now(timezone.utc).replace(microsecond=0)
            shots = cams.shoot()
            rows = build_rows(cell, rep, scene_id, st["experiment_id"], st["lighting"], shots, captured_at)
            push_toss(args.repo, rows, scene_id)
            print("  pushed.")
            st["rep"] += 1
            if st["rep"] > st["n_tosses"]:
                st["rep"] = 1
                st["cell_idx"] += 1
                st["experiment_id"] = new_ulid()
            STATE_FILE.write_text(json.dumps(st))  # saved only after a successful push
        print("\nAll cells done.")
    except KeyboardInterrupt:
        print("\nstopped. Re-run to resume.")
    finally:
        cams.release()


if __name__ == "__main__":
    main()
