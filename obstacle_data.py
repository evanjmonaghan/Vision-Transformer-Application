import csv
import hashlib
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image


REPOSITORY = "https://huggingface.co/datasets/Aero-MOVE/NASA_Labeled_AEROCONF"
REVISION = "e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba"
SOURCE = f"{REPOSITORY}/resolve/{REVISION}"
CLASSES = ("aircraft", "person", "ground_vehicle")
EXPECTED_FRAMES = 254
EXPECTED_BOXES = 263
EXPECTED_NEGATIVES = 181
MAX_BYTES = 4 * 1024 * 1024


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(root, relative_path):
    path = root / relative_path
    if not path.exists():
        data = None
        for attempt in range(3):
            try:
                with urlopen(f"{SOURCE}/{relative_path}", timeout=20) as response:
                    data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise ValueError(f"Resource exceeds maximum size: {relative_path}")
                break
            except (URLError, TimeoutError) as exc:
                if attempt == 2 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2**attempt)
        if data is None:
            raise RuntimeError(f"Download did not produce data: {relative_path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        partial.write_bytes(data)
        partial.replace(path)
    return path.read_bytes()


def parse_boxes(text, width, height):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        class_id, cx, cy, bw, bh = line.split()
        n = int(class_id)
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        if not (0 <= n < len(CLASSES) and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Invalid YOLO annotation: {line}")
        xyxy = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        if not all(-1.01e-6 <= position <= 1 + 1.01e-6 for position in xyxy):
            raise ValueError(f"Annotation exceeds image beyond rounding tolerance: {line}")
        pixels = [max(0, min(1, p)) * dim for p, dim in zip(xyxy, (width, height, width, height))]
        if not (pixels[2] > pixels[0] and pixels[3] > pixels[1] and all(map(math.isfinite, pixels))):
            raise ValueError(f"Degenerate box: {line}")
        boxes.append(dict(label=CLASSES[n], box=pixels))
    return boxes


def prepare(root, workers=4):
    root = Path(root) / REVISION
    metadata = fetch(root, "metadata.csv")
    yaml = fetch(root, "test_3class/data.yaml")
    for number, label in enumerate(CLASSES):
        if f"  {number}: {label}" not in yaml.decode().splitlines():
            raise ValueError("Source class map differs from benchmark class map")
    rows = list(csv.DictReader(io.StringIO(metadata.decode("utf-8"))))
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = sorted((row for row in rows if row["split"] == "test"), key=lambda row: row["file_name"])
    names = {row["file_name"] for row in test_rows}
    if len(test_rows) != EXPECTED_FRAMES or len(names) != EXPECTED_FRAMES:
        raise ValueError("Unexpected test count or duplicate source file names")

    def load(row):
        path = PurePosixPath(row["file_name"])
        if (path.parts[:2] != ("test_3class", "images") or len(path.parts) != 3
                or path.suffix != ".jpg" or row["labels"] != "human, 3 classes" or row["masked"] != "0"):
            raise ValueError(f"Unexpected test metadata: {row}")
        label_path = f"test_3class/labels/{path.stem}.txt"
        image_data = fetch(root, path.as_posix())
        label_data = fetch(root, label_path)
        with Image.open(io.BytesIO(image_data)) as image:
            if image.format != "JPEG" or image.size != (1920, 1080):
                raise ValueError(f"Unexpected image encoding or dimensions: {path}")
            image.verify()
            width, height = image.size
        try:
            boxes = parse_boxes(label_data.decode("utf-8"), width, height)
        except ValueError as exc:
            raise ValueError(f"Invalid label file {label_path}: {exc}") from exc
        if len(boxes) != int(row["boxes"]):
            raise ValueError(f"Label count differs from publisher metadata: {path}")
        return {**row, "frame_id": path.stem, "width": width, "height": height,
                "image_sha256": sha256(image_data), "label_sha256": sha256(label_data),
                "label_file": label_path, "ground_truth": boxes}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(load, test_rows))
    if len({frame["image_sha256"] for frame in frames}) != len(frames):
        raise ValueError("Duplicate image payloads in the test split")
    if sum(len(frame["ground_truth"]) for frame in frames) != EXPECTED_BOXES:
        raise ValueError("Unexpected number of ground-truth boxes")
    if sum(not frame["ground_truth"] for frame in frames) != EXPECTED_NEGATIVES:
        raise ValueError("Unexpected number of negative frames")
    overlap = lambda field: sorted({row[field] for row in train_rows} & {row[field] for row in test_rows})
    if overlap("source_video_url"):
        raise ValueError("Source video overlaps publisher train and test")
    provenance = dict(repository=REPOSITORY, revision=REVISION, license="CC BY-NC 4.0",
                      metadata_sha256=sha256(metadata), test_yaml_sha256=sha256(yaml),
                      publisher_split="test_3class", publisher_train_used=False,
                      shared_publisher_train_airports=overlap("airport"),
                      shared_publisher_train_video_urls=overlap("source_video_url"))
    return root, frames, provenance


if __name__ == "__main__":
    _, frames, provenance = prepare(Path("data/aerovit-obstacles"))
    print(f"Validated {len(frames)} test frames at {provenance['revision']}")
