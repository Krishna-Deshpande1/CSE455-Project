"""Download the pinned Hugging Face Parquet shards used by the cube evaluation.

The real Cubes Counting Database supplies the photos being counted. A single
shard of the synthetic database supplies the rendered red cubes that are
embedded as FamNet exemplars; the other 19 synthetic shards are not needed.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REAL = {
    "repository": "szymmon/cubes-counting-database",
    "revision": "238bd0dd6bb9666b3200955f55280d80cfb249ec",
    "selection": "all",
}
SYNTHETIC = {
    "repository": "ericye/synthetic-cubes-counting-database",
    "revision": "b4bfbf8cc58e77a0cd12bf2ad873f24bcbae639c",
    "selection": "first",
    "description": "One 100-scene shard is enough to choose rendered exemplars.",
}


def api(source):
    url = "https://huggingface.co/api/datasets/{0}?blobs=true".format(source["repository"])
    with urllib.request.urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    if metadata["sha"] != source["revision"]:
        raise SystemExit(
            "The dataset head moved: expected {0}, found {1}. Re-pin the revision before downloading."
            .format(source["revision"], metadata["sha"])
        )
    shards = [item for item in metadata["siblings"]
              if item["rfilename"].startswith("data/") and item["rfilename"].endswith(".parquet")]
    shards.sort(key=lambda item: item["rfilename"])
    if source["selection"] == "first":
        shards = shards[:1]
    return shards


def download(source, shard, directory):
    name = Path(shard["rfilename"]).name
    path = directory / name
    expected = shard["lfs"]["sha256"]
    if path.is_file() and hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == expected:
        return name, False
    url = "https://huggingface.co/datasets/{0}/resolve/{1}/{2}".format(
        source["repository"], source["revision"], shard["rfilename"])
    temporary = path.with_suffix(".download")
    with urllib.request.urlopen(url, timeout=300) as response, temporary.open("wb") as output:
        while chunk := response.read(1 << 20):
            output.write(chunk)
    if hashlib.file_digest(temporary.open("rb"), "sha256").hexdigest() != expected:
        raise SystemExit("Checksum mismatch for {0}".format(name))
    temporary.replace(path)
    return name, True


def fetch(source, destination, workers):
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    shards = api(source)
    total = sum(item["lfs"]["size"] for item in shards)
    print("Downloading {0} shards ({1:.0f} MB) from {2} at {3}".format(
        len(shards), total / 1e6, source["repository"], source["revision"][:12]), flush=True)

    def work(shard):
        name, fetched = download(source, shard, directory)
        print(("Downloaded " if fetched else "Cached ") + name, flush=True)
        return {"name": name, "size": shard["lfs"]["size"], "sha256": shard["lfs"]["sha256"]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(work, shards))
    manifest = {"repository": source["repository"], "revision": source["revision"], "files": files}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote {0}".format(directory / "manifest.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parent / "data",
                        help="Working directory for the downloaded datasets")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-real", action="store_true", help="Reuse the already extracted photos")
    parser.add_argument("--skip-synthetic", action="store_true", help="Reuse the cached synthetic shard")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if not args.skip_real:
        fetch(REAL, args.data / "real" / "parquet", args.workers)
    if not args.skip_synthetic:
        print(SYNTHETIC["description"], flush=True)
        fetch(SYNTHETIC, args.data / "synthetic" / "parquet", args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
