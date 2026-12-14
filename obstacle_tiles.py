"""Matched obstacle benchmark: add overlapping crops to the same frozen detector."""

import argparse
import json
import statistics
import time
from pathlib import Path
from urllib.parse import urlparse

import torch
from PIL import Image
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.ops import batched_nms

from obstacle_detection import (
    CLASSES, COCO_MAP, SCORE, WEIGHTS_SHA256, area, cap_predictions, evaluate, prepare, save_examples, sha256,
)

SIZE, OVERLAP, NMS = 640, 0.25, 0.50


def tile_windows(width, height, size=SIZE):
    if min(width, height, size) < 1:
        raise ValueError("Dimensions must be positive")

    def starts(side):
        last = max(0, side - size)
        step = max(1, round(size * (1 - OVERLAP)))
        return sorted(set(range(0, last, step)) | {last})

    return [(x, y, min(width, x + size), min(height, y + size)) for y in starts(height) for x in starts(width)]


def map_box(box, window):
    x, y, right, bottom = window
    return [min(right, max(x, box[0] + x)), min(bottom, max(y, box[1] + y)),
            min(right, max(x, box[2] + x)), min(bottom, max(y, box[3] + y))]


def merge(predictions):
    if not predictions:
        return []
    boxes = torch.tensor([p["box"] for p in predictions], dtype=torch.float32)
    scores = torch.tensor([p["score"] for p in predictions], dtype=torch.float32)
    labels = torch.tensor([CLASSES.index(p["label"]) for p in predictions])
    keep = batched_nms(boxes, scores, labels, NMS).tolist()
    return cap_predictions([predictions[i] for i in keep])


def run(data, baseline_dir, output, threads):
    if output.exists():
        raise FileExistsError(output)
    root, frames, source = prepare(data)
    baseline = [json.loads(line) for line in (baseline_dir / "frames.jsonl").read_text().splitlines()]
    base_metrics = json.loads((baseline_dir / "metrics.json").read_text())
    reference = {row["frame_id"]: row for row in baseline}
    if len(reference) != len(baseline) or len(reference) != len(frames):
        raise ValueError("Frame count changed")
    for f in frames:
        row = reference[f["frame_id"]]
        if any(row[key] != value for key, value in f.items()):
            raise ValueError(f"Input provenance or truth changed: {f['frame_id']}")
    torch.set_num_threads(threads)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    if not ckpt.is_file() or sha256(ckpt.read_bytes()) != WEIGHTS_SHA256 or base_metrics["model"]["weights_sha256"] != WEIGHTS_SHA256:
        raise ValueError("Run the original obstacle baseline with the verified weights first")
    model = ssdlite320_mobilenet_v3_large(weights=weights, progress=False).eval()
    transform = weights.transforms()
    categories = weights.meta["categories"]
    latencies = []
    with torch.inference_mode():
        model([torch.zeros(3, SIZE, SIZE)])
        for index, frame in enumerate(frames, 1):
            with Image.open(root / frame["file_name"]) as raw:
                image = raw.convert("RGB")
            windows = tile_windows(*image.size)
            preds = list(reference[frame["frame_id"]]["predictions"])
            start = time.perf_counter()
            for offset in range(0, len(windows), 4):
                portion = windows[offset:offset + 4]
                results = model([transform(image.crop(window)) for window in portion])
                for window, result in zip(portion, results):
                    for box, label, score in zip(result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()):
                        name = categories[label]
                        mapped = map_box(box, window)
                        if name in COCO_MAP and area(mapped) > 0:
                            preds.append(dict(box=mapped, label=COCO_MAP[name], score=score, coco_label=name, tile=window))
            frame["predictions"] = merge(preds)
            frame["crop_latency_ms"] = (time.perf_counter() - start) * 1000
            latencies.append(frame["crop_latency_ms"])
            if index % 25 == 0 or index == len(frames):
                print(f"Crops: {index}/{len(frames)} frames", flush=True)
    metrics, counts = evaluate(frames)
    output.mkdir(parents=True)
    with (output / "frames.jsonl").open("x", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(json.dumps({**frame, "operating_point": counts[frame["frame_id"]]}, allow_nan=False) + "\n")
    added = [f for f in frames if counts[f["frame_id"]]["tp"] > reference[f["frame_id"]]["operating_point"]["tp"]]
    metrics.update(dataset={**source, "frames": len(frames), "boxes": sum(len(f["ground_truth"]) for f in frames)},
                   model={**base_metrics["model"], "tile_size_px": SIZE, "minimum_overlap": OVERLAP, "fusion_iou": NMS,
                          "full_frame_predictions_reused": True}, crop_latency_ms_median=statistics.median(latencies),
                   crop_latency_definition="additional crop conversion, model and fusion only, excluding full frame and file decode",
                   protocol="Exploratory comparison on the already-viewed publisher split, same confidence, labels and matching",
                   frames_with_more_matches=len(added), torch=torch.__version__, threads=threads)
    metrics["examples"] = save_examples(output, root, frames, counts, SCORE, "SSDLite full frame + overlapping crops")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: metrics[k] for k in ("ap50", "map50_95", "tp", "fp", "fn", "negative_frames_with_fp")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/aerovit-obstacles"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/aerovit-obstacles"))
    parser.add_argument("--output", type=Path, default=Path("runs/aerovit-obstacles-tiles"))
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    run(args.data, args.baseline, args.output, args.threads)


if __name__ == "__main__":
    main()
