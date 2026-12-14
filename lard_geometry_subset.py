import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image

from lard_subset import API, CORNERS, runway_box


DATASET = "DEEL-AI/LARD_V2"
CONFIG = "arcgis"
REVISION = "6c5a3818f491395f2b055d6d491d264574a280a1"
SPLITS = ("train", "val", "test")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_splits(splits):
    if set(splits) != set(SPLITS) or any(not splits[key] for key in SPLITS):
        raise ValueError("Expected three nonempty pilot splits")
    airports = {key: {row["airport"] for row in splits[key]} for key in SPLITS}
    if any(not airport for group in airports.values() for airport in group):
        raise ValueError("Missing airport")
    if sum(map(len, airports.values())) != len(set.union(*airports.values())):
        raise ValueError("Airports overlap between the pilot splits")
    identities, images = set(), set()
    for split, rows in splits.items():
        for row in rows:
            source = "test" if split == "test" else "train"
            identity = row["source_split"], row["row"]
            expected = f"{source}-{row['row']}.image"
            if (identity[0] != source or type(identity[1]) is not int or identity[1] < 0
                    or row["image"] != expected or identity in identities or expected in images):
                raise ValueError(f"Invalid or duplicate pilot identity {identity}")
            identities.add(identity)
            images.add(expected)
    return airports


def source_windows(splits):
    for source in ("train", "test"):
        rows = sorted(row["row"] for split in SPLITS for row in splits[split] if row["source_split"] == source)
        while rows:
            offset = rows[0]
            wanted = [idx for idx in rows if idx < offset + 32]
            yield source, offset, wanted
            rows = rows[len(wanted):]


def fetch_annotations(splits):
    annotations = {}
    for source, offset, wanted in source_windows(splits):
        query = urlencode(dict(dataset=DATASET, config=CONFIG, split=source,
                               offset=offset, length=wanted[-1] - offset + 1))
        with urlopen(f"{API}?{query}", timeout=45) as response:
            if response.headers.get("x-revision") != REVISION:
                raise ValueError("Dataset revision differs from the verified row index revision")
            items = json.load(response)["rows"]
        for item in items:
            idx = item["row_idx"]
            if idx in wanted:
                if (source, idx) in annotations:
                    raise ValueError(f"Duplicate source annotation {source}/{idx}")
                annotations[source, idx] = item["row"]
        if any((source, idx) not in annotations for idx in wanted):
            raise ValueError(f"Missing row in source range {source}/{offset}")
        print(f"{source}/{offset}: verified {len(wanted)} source rows", flush=True)
    return annotations


def corner_labels(row):
    width, height = row["width"], row["height"]
    points, visible = [], []
    if width <= 0 or height <= 0:
        raise ValueError("Invalid annotation frame dimensions")
    for key in CORNERS:
        x, y = row["x_" + key], row["y_" + key]
        known = all(isinstance(v, (float, int)) and math.isfinite(v) for v in (x, y))
        points.append([x, y] if known else None)
        visible.append(known and 0 <= x < width and 0 <= y < height)
    return points, visible


def attach_annotations(manifest, splits, annotations):
    enriched = {}
    for split in SPLITS:
        enriched[split] = []
        for pilot_row in splits[split]:
            identity = pilot_row["source_split"], pilot_row["row"]
            source = annotations[identity]
            image_path = manifest.parent / pilot_row["image"]
            with Image.open(image_path) as image:
                dimensions = image.size
            if (source["airport"] != pilot_row["airport"] or dimensions != (source["width"], source["height"])
                    or dimensions != (source["image"]["width"], source["image"]["height"])
                    or runway_box(source) != pilot_row["box"]):
                raise ValueError(f"Pilot identity verification failed: {identity}")
            points, visible = corner_labels(source)
            enriched[split].append(dict(pilot_row, corners_px=points, visible=visible,
                                        width=dimensions[0], height=dimensions[1],
                                        image_sha256=sha256(image_path),
                                        runway=source["runway"], scenario=source["scenario"],
                                        runway_in_cone=source["runway_in_cone"]))
    return enriched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/lard-pilot/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/aerovit-geometry/annotations.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use the cached annotations or a new filename")
    splits = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_splits(splits)
    annotations = attach_annotations(args.manifest, splits, fetch_annotations(splits))
    report = {"dataset": DATASET, "config": CONFIG, "revision": REVISION, "endpoint": API,
              "manifest_sha256": sha256(args.manifest), "corner_order": CORNERS, "splits": annotations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print({key: len(rows) for key, rows in annotations.items()}, flush=True)


if __name__ == "__main__":
    main()
