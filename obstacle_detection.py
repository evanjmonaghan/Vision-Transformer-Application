import argparse
import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFont

from obstacle_data import CLASSES, prepare, sha256


COCO_MAP = {"airplane": "aircraft", "person": "person", "car": "ground_vehicle",
            "bus": "ground_vehicle", "truck": "ground_vehicle", "motorcycle": "ground_vehicle"}
WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
SCORE = 0.25
IOUS = tuple(i / 100 for i in range(50, 96, 5))
MAX_DETS_PER_CLASS = 100
COLORS = {"TP": "#55ee8c", "FP": "#ff776b", "FN": "#ffd166"}
ATTRIBUTION = "Frames: NASA Airborne Science Program | Labels: Aero-MOVE / Politecnico di Milano (CC BY-NC 4.0) | Boxes colored by benchmark match"


class OperatingPoint(TypedDict):
    matches: list[dict]
    missed_gt_indices: list[int]
    tp: int
    fp: int
    fn: int


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def iou(a, b):
    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def match_frame(ground_truth, predictions, threshold=0.50):
    # Match high-confidence detections first to unused same-class labels
    matched_gt = set()
    matches = []
    for prediction in sorted(predictions, key=lambda p: -p["score"]):
        best_overlap, best_index = max(
            ((iou(prediction["box"], gt["box"]), index) for index, gt in enumerate(ground_truth)
             if index not in matched_gt and gt["label"] == prediction["label"]),
            default=(0.0, -1),
        )
        gt_index = best_index if best_index >= 0 and best_overlap >= threshold else None
        if gt_index is not None:
            matched_gt.add(gt_index)
        matches.append({**prediction, "match_index": gt_index, "match_iou": best_overlap if gt_index is not None else None})
    return matches, [index for index in range(len(ground_truth)) if index not in matched_gt]


def interpolated_ap(matches, positives):
    if not positives:
        return None
    # Turn the ranked detections into a monotonically nonincreasing precision envelope
    ranked = sorted(matches, key=lambda p: -p["score"])
    seen_tp = []
    precision = []
    total_tp = 0
    for rank, pred in enumerate(ranked, 1):
        total_tp += pred["match_index"] is not None
        seen_tp.append(total_tp)
        precision.append(total_tp / rank)
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    ap = 0.0
    index = 0
    for step in range(101):
        while index < len(ranked) and 100 * seen_tp[index] < step * positives:
            index += 1
        if index < len(ranked):
            ap += precision[index]
    return ap / 101


def cap_predictions(predictions):
    counts = Counter()
    kept = []
    for pred in sorted(predictions, key=lambda p: -p["score"]):
        label = pred["label"]
        if counts[label] < MAX_DETS_PER_CLASS:
            kept.append(pred)
            counts[label] += 1
    return kept


def at_score(frame, score) -> OperatingPoint:
    matches, missed = match_frame(frame["ground_truth"], [p for p in frame["predictions"] if p["score"] >= score])
    return {"matches": matches, "missed_gt_indices": missed,
            "tp": sum(p["match_index"] is not None for p in matches),
            "fp": sum(p["match_index"] is None for p in matches), "fn": len(missed)}


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def point_metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=divide(tp, tp + fp), recall=divide(tp, tp + fn))


def evaluate(frames, score=SCORE):
    # Sort the frame IDs so score ties resolve reproducibly across frames
    frames = sorted(frames, key=lambda f: f["frame_id"])
    labels = Counter(gt["label"] for frame in frames for gt in frame["ground_truth"])
    aps = {}
    for threshold in IOUS:
        by_class = {label: [] for label in CLASSES}
        for frame in frames:
            ranked, _ = match_frame(frame["ground_truth"], frame["predictions"], threshold)
            for prediction in ranked:
                by_class[prediction["label"]].append(prediction)
        aps[threshold] = {label: interpolated_ap(by_class[label], labels[label]) for label in CLASSES}

    per_frame = {frame["frame_id"]: at_score(frame, score) for frame in frames}
    classes = {}
    for label in CLASSES:
        predictions = [p for row in per_frame.values() for p in row["matches"] if p["label"] == label]
        tp = sum(p["match_index"] is not None for p in predictions)
        classes[label] = dict(ground_truth=labels[label], ap50=aps[0.50][label],
                              ap50_95=statistics.mean(aps[t][label] for t in IOUS) if labels[label] else None,
                              **point_metrics(tp, len(predictions) - tp, labels[label] - tp))
    total = Counter()
    for row in per_frame.values():
        total.update({key: row[key] for key in ("tp", "fp", "fn")})
    empty = [per_frame[f["frame_id"]] for f in frames if not f["ground_truth"]]
    frame_fp = sum(row["fp"] > 0 for row in empty)
    scores: dict[str, Any] = dict(
        ap50=statistics.mean([c["ap50"] for c in classes.values() if c["ap50"] is not None]) if labels else None,
        map50_95=statistics.mean([c["ap50_95"] for c in classes.values() if c["ap50_95"] is not None]) if labels else None,
        score_threshold=score, point_iou=0.50, ap_iou_thresholds=IOUS, max_detections_per_class=MAX_DETS_PER_CLASS,
        **point_metrics(total["tp"], total["fp"], total["fn"]),
        negative_frames=len(empty), negative_frames_with_fp=frame_fp,
        negative_frame_false_alarm_rate=divide(frame_fp, len(empty)),
        fp_per_frame=divide(total["fp"], len(frames)), per_class=classes,
    )
    return scores, per_frame


def choose_examples(frames, per_frame):
    available = list(frames)
    seen_videos = set()
    examples = []

    def pick(name, rank):
        candidates = [(value, frame) for frame in available if (value := rank(frame, per_frame[frame["frame_id"]])) > 0]
        if candidates:
            _, frame = max(candidates, key=lambda t: (t[1]["video"] not in seen_videos, t[0]))
            examples.append((name, frame))
            seen_videos.add(frame["video"])
            available.remove(frame)

    for label in CLASSES:
        pick(f"Matched {label.replace('_', ' ')}", lambda f, r: max(
            (p["match_iou"] for p in r["matches"] if p["label"] == label and p["match_index"] is not None), default=0.0))
    pick("Missed object", lambda f, r: max((area(f["ground_truth"][i]["box"]) for i in r["missed_gt_indices"]), default=0))
    pick("False alarm on an empty-label frame", lambda f, r: max((p["score"] for p in r["matches"]), default=0.0)
         if not f["ground_truth"] else 0)
    pick("Correct rejection on an empty-label frame", lambda f, r: int(not f["ground_truth"] and not r["matches"]))
    return examples


def save_examples(output, data_root, frames, per_frame, score, model_title="SSDLite COCO baseline"):
    examples = choose_examples(frames, per_frame)
    manifest = []
    if not examples:
        return manifest
    thumb_w, thumb_h = 768, 432
    gap, pad, heading, footer = 16, 24, 69, 32
    width = 2 * (thumb_w + pad) + gap
    row_h = heading + thumb_h + footer
    title = ImageFont.load_default(size=32)
    body = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=16)
    ink, muted, bg = "#f3f6fc", "#b0c2d8", "#101b2b"
    grid_header, grid_footer = 108, 54
    sheet = Image.new("RGB", (width, grid_header + len(examples) * (row_h + gap) + grid_footer), bg)
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 15), "AeroViT | Airport-surface detection examples", font=title, fill=ink)
    draw.text((pad, 65), f"{model_title}  |  confidence >= {score:.2f}  |  match IoU >= 0.50  |  selected examples", font=body, fill=muted)

    def panel(source, annotations, width, height, font_size):
        image = source.resize((width, height), Image.Resampling.LANCZOS)
        painter = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=font_size)
        for item, status in annotations:
            color = COLORS[status]
            x1, y1, x2, y2 = (round(v * (width / source.width if i % 2 == 0 else height / source.height))
                              for i, v in enumerate(item["box"]))
            x2, y2 = min(x2, width - 1), min(y2, height - 1)
            x1, y1 = min(x1, x2), min(y1, y2)
            painter.rectangle((x1, y1, x2, y2), outline=color, width=max(1, font_size // 7))
            name = item["label"].replace("_", " ")
            label = f"{status} {name}" + (f" {item['score']:.2f}" if "score" in item else "")
            box_width, box_height = round(painter.textlength(label, font=font)) + 8, font_size + 4
            dx = min(max(x1, 0), width - box_width)
            dy = max(0, y1 - box_height)
            painter.rectangle((dx, dy, dx + box_width, dy + box_height), fill="#09111c")
            painter.text((dx + 4, dy + 1), label, font=font, fill=color)
        return image

    gallery = output / "examples"
    gallery.mkdir()
    for number, (name, frame) in enumerate(examples, 1):
        frame_id = frame["frame_id"]
        row = per_frame[frame_id]
        missing = set(row["missed_gt_indices"])
        labels = [(item, "FN" if i in missing else "TP") for i, item in enumerate(frame["ground_truth"])]
        predictions = [(item, "TP" if item["match_index"] is not None else "FP") for item in row["matches"]]
        with Image.open(data_root / frame["file_name"]) as image:
            source = image.convert("RGB")
        caption = f"{number:02d}  {name}  |  {frame['airport']}  |  {frame_id}"
        y = grid_header + (number - 1) * (row_h + gap)
        draw.rectangle((pad - 10, y, width - pad + 10, y + row_h), fill="#18283c")
        draw.text((pad, y + 5), caption, font=body, fill=ink)
        for heading_text, annotations, x in [("Human annotation", labels, pad), ("Model prediction", predictions, pad + thumb_w + gap)]:
            draw.text((x, y + 36), heading_text, font=small, fill=muted)
            sheet.paste(panel(source, annotations, thumb_w, thumb_h, 15), (x, y + heading))
        draw.text((pad, y + heading + thumb_h + 5), f"Matched {row['tp']}  |  Missed {row['fn']}  |  False positives {row['fp']}", font=small, fill=ink)
        original = Image.new("RGB", (2 * source.width + 3 * pad, source.height + 120), bg)
        original_draw = ImageDraw.Draw(original)
        original_draw.text((pad, 6), caption, font=body, fill=ink)
        for panel_title, annotations, x in [("Human annotation", labels, pad), ("Model prediction", predictions, 2 * pad + source.width)]:
            original_draw.text((x, 33), panel_title, font=small, fill=muted)
            original.paste(panel(source, annotations, source.width, source.height, 23), (x, 56))
        original_draw.text((pad, 69 + source.height), ATTRIBUTION, font=small, fill=muted)
        path = gallery / f"{number:02d}_{frame_id}.jpg"
        original.save(path, quality=91)
        manifest.append(dict(case=name, frame_id=frame_id, airport=frame["airport"], source_video_url=frame["source_video_url"],
                             path=path.relative_to(output).as_posix(), tp=row["tp"], fp=row["fp"], fn=row["fn"]))
    y = grid_header + len(examples) * (row_h + gap)
    draw.text((pad, y), "Green: matched   Yellow: missed human label   Red: unmatched model prediction", font=body, fill=ink)
    draw.text((pad, y + 27), ATTRIBUTION, font=small, fill=muted)
    sheet.save(output / "annotated_examples.jpg", quality=92)
    return manifest


def benchmark(data_dir, output, threads):
    import PIL
    import torch
    import torchvision
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    data_root, frames, source = prepare(data_dir)
    print(f"Validated {len(frames)} airport-surface frames from {len({f['video'] for f in frames})} source videos", flush=True)
    torch.set_num_threads(threads)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(checkpoint), hash_prefix=WEIGHTS_SHA256, progress=False)
    digest = sha256(checkpoint.read_bytes())
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected model checkpoint hash: {checkpoint}")
    model = ssdlite320_mobilenet_v3_large(weights=weights, progress=False).eval()
    categories = weights.meta["categories"]
    transform = weights.transforms()
    latencies = []
    with torch.inference_mode():
        for _ in range(3):
            model([torch.zeros(3, frames[0]["height"], frames[0]["width"])])
        for frame in frames:
            with Image.open(data_root / frame["file_name"]) as image:
                tensor = transform(image.convert("RGB"))
            start = time.perf_counter()
            result = model([tensor])[0]
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)
            predictions = []
            for box, label_index, score in zip(result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()):
                category = categories[label_index]
                if category in COCO_MAP and area(box) > 0:
                    predictions.append(dict(box=box, label=COCO_MAP[category], coco_label=category, score=score))
            frame["predictions"] = cap_predictions(predictions)
            frame["latency_ms"] = elapsed

    scores, per_frame = evaluate(frames)
    output.mkdir(parents=True)
    with (output / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(json.dumps({**frame, "operating_point": per_frame[frame["frame_id"]]}, allow_nan=False) + "\n")
    examples = save_examples(output, data_root, frames, per_frame, SCORE)
    scores.update(
        dataset={**source, "frames": len(frames), "boxes": sum(len(f["ground_truth"]) for f in frames),
                 "video_ids": len({f["video"] for f in frames}), "source_videos": len({f["source_video_url"] for f in frames}),
                 "airports": dict(Counter(f["airport"] for f in frames)),
                 "phase_of_day": dict(Counter(f["phase_of_day"] for f in frames)),
                 "first_date": min(f["taxi_date"] for f in frames), "last_date": max(f["taxi_date"] for f in frames)},
        model=dict(name="ssdlite320_mobilenet_v3_large", weights=weights.name, weights_url=weights.url,
                   weights_sha256=digest, class_mapping=COCO_MAP, fine_tuned=False,
                   params=sum(parameter.numel() for parameter in model.parameters()),
                   model_score_floor=model.score_thresh, model_detection_cap=model.detections_per_img,
                   model_nms_iou=model.nms_thresh, model_topk_candidates=model.topk_candidates),
        latency_ms=dict(median=statistics.median(latencies), p95=statistics.quantiles(latencies, n=100, method="inclusive")[94],
                        includes="batch-one forward, internal 320x320 resize, and model postprocess; excludes JPEG decode and tensor conversion"),
        environment=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                         torchvision=torchvision.__version__, pillow=PIL.__version__, device="CPU", threads=threads),
        examples=examples,
    )
    (output / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"AP50 {scores['ap50']:.4f} | mAP50–95 {scores['map50_95']:.4f} | recall {scores['recall']:.4f}")
    print(f"Results: {output}")


def main():
    parser = argparse.ArgumentParser(description="Score a COCO SSDLite reference on the real NASA taxi-frame obstacle benchmark")
    parser.add_argument("--data", type=Path, default=Path("data/aerovit-obstacles"))
    parser.add_argument("--output", type=Path, default=Path("runs/aerovit-obstacles"))
    parser.add_argument("--threads", type=int, choices=range(1, 4), default=2)
    args = parser.parse_args()
    benchmark(args.data, args.output, args.threads)


if __name__ == "__main__":
    main()
