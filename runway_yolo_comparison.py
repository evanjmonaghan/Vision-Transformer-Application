import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from runway import RunwayDataset, RunwayDetector, paired_iou, predict


REVISION = "637d0543cd2c31b49273408b61c3ac833362dc16"
REPOSITORY = "https://github.com/deel-ai-papers/Yolo_models_LARD_V2"
BOX_NAME = "yolov8detect_IN_AND_EXTENDED_ODD_best.pt"
BOX_SHA = "2859afc7fb26e9a64571e412cc652115775cf4a0e47009a0681b2f8797723e5e"
POSE_NAME = "LOO_LARD_01_ArcGIS_poseN_s1024_AdamW_p15_batch64_best.pt"
POSE_SHA = "017c2f270fae63c8f97c7fd0152db21b5f924f991a733b40d5849469addd3047"
CONFIDENCE = 0.25
NMS_IOU = 0.7


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def force_weights_only():
    name = "TORCH_FORCE_WEIGHTS_ONLY_LOAD"
    old = os.environ.get(name)
    os.environ[name] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name)
        else:
            os.environ[name] = old


def load_official(path, expected_hash, pose=False):
    if sha(path) != expected_hash:
        raise ValueError("Checkpoint SHA-256 differs from the pinned publisher LFS object")
    from ultralytics import YOLO
    from ultralytics.nn.modules.block import Bottleneck, C2f, DFL, SPPF
    from ultralytics.nn.modules.conv import Concat, Conv
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel

    safe = [C2f, Bottleneck, Concat, Conv, DFL, Detect, SPPF, DetectionModel,
            torch.nn.Sequential, torch.nn.ModuleList, torch.nn.BatchNorm2d,
            torch.nn.Upsample, torch.nn.MaxPool2d, torch.nn.Conv2d, torch.nn.SiLU]
    if pose:
        from ultralytics.nn.modules.block import Attention, C2PSA, C3k, C3k2, PSABlock
        from ultralytics.nn.modules.conv import DWConv
        from ultralytics.nn.modules.head import Pose
        from ultralytics.nn.tasks import PoseModel

        safe += [C3k, C3k2, C2PSA, PSABlock, Attention, Pose, PoseModel, DWConv, torch.nn.Identity]
    with force_weights_only(), torch.serialization.safe_globals(safe):
        model = YOLO(path)
    return model


def iou(a, b):
    if a is None:
        return 0.0
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def score_box(box, target, size):
    scale = [*size, *size]
    if box is None:
        return dict(box=None, iou=0.0, edge_mae_px=None, center_error_px=None)
    delta = [(p - g) * s for p, g, s in zip(box, target, scale)]
    center = ((delta[0] + delta[2]) / 2, (delta[1] + delta[3]) / 2)
    return dict(box=box, iou=iou(box, target), edge_mae_px=mean(map(abs, delta)),
                center_error_px=(center[0] ** 2 + center[1] ** 2) ** 0.5)


def summarize(records, key):
    outcomes = [row[key] for row in records]
    available = [r for r in outcomes if r["box"] is not None]
    return dict(frames=len(records), boxes=len(available), missing=len(records) - len(available),
                mean_iou=mean(r["iou"] for r in outcomes), median_iou=median(r["iou"] for r in outcomes),
                iou_at_least_0_5=sum(r["iou"] >= 0.5 for r in outcomes),
                iou_at_least_0_75=sum(r["iou"] >= 0.75 for r in outcomes),
                edge_mae_px=mean(r["edge_mae_px"] for r in available) if available else None,
                center_error_px=mean(r["center_error_px"] for r in available) if available else None)


def select_yolo(result):
    if len(result.boxes) == 0:
        return None, None, None
    index = int(result.boxes.conf.argmax())
    if result.boxes.cls[index].item() != 0:
        raise ValueError("Unexpected class for the publisher's one-class runway model")
    return result.boxes.xyxyn[index].tolist(), float(result.boxes.conf[index]), index


def overlay_sheet(output, dataset, records):
    ranked = sorted(range(len(records)), key=lambda i: records[i]["yolo"]["iou"])
    chosen = ranked[:3] + ranked[len(ranked) // 2 - 1:len(ranked) // 2 + 1] + ranked[-3:]
    size = 384
    sheet = Image.new("RGB", (4 * size, 2 * (size + 22) + 28), "#111827")
    header = ImageDraw.Draw(sheet)
    header.text((7, 5), "Same ArcGIS test frames | Lime: label   Cyan: DEEL YOLO   Red: custom ViT", fill="white")
    for panel, index in enumerate(chosen):
        row = records[index]
        frame = dataset.image(index).resize((size, size), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(frame)
        for box, color in ((row["yolo"]["box"], "cyan"), (row["vit"]["box"], "red"), (row["label"], "lime")):
            if box is not None:
                draw.rectangle([v * size for v in box], outline=color, width=1)
        x, y = panel % 4 * size, panel // 4 * (size + 22) + 28
        sheet.paste(frame, (x, y))
        header.text((x + 4, y + size + 3), f"{row['airport']} row {row['row']} | IoU YOLO {row['yolo']['iou']:.3f}  ViT {row['vit']['iou']:.3f}", fill="white")
    sheet.save(output / "test-overview.jpg", quality=94)


def benchmark(args):
    import ultralytics

    torch.set_num_threads(2)
    splits = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = splits["test"]
    assert len(rows) == len({r["image"] for r in rows}) == 40
    assert all(r["source_split"] == "test" and r.get("config", "arcgis") == "arcgis" for r in rows)
    airports = {r["airport"] for r in rows}
    assert len(airports) == 5 and not airports.intersection(r["airport"] for key in ("train", "val") for r in splits[key])
    dataset = RunwayDataset(args.manifest.parent, rows)
    saved = torch.load(args.vit, weights_only=True, map_location="cpu")
    assert saved.get("model", "vit") == "vit"
    vit = RunwayDetector()
    vit.load_state_dict(saved["weights"])
    official = load_official(args.yolo, BOX_SHA)
    assert official.task == "detect" and set(official.names) == {0}
    assert official.ckpt["train_args"]["imgsz"] == 1024
    print("Loaded both checkpoints", flush=True)
    preds, labels = predict(vit, DataLoader(dataset, batch_size=4))
    print("ViT replay done", flush=True)
    mean_box = torch.tensor([r["box"] for r in splits["train"]]).mean(0).tolist()
    frames = [dataset.image(i) for i in range(len(rows))]
    records = []
    options = dict(imgsz=1024, conf=CONFIDENCE, iou=NMS_IOU, device="cpu", verbose=False, save=False, augment=False)
    for start in range(0, len(rows), 4):
        for index, result in enumerate(official.predict(frames[start:start + 4], **options), start):
            row, size = rows[index], frames[index].size
            assert result.orig_shape == size[::-1]
            box, confidence, _ = select_yolo(result)
            target = row["box"]
            records.append(dict(**row, size=size, label=target, image_sha256=sha(args.manifest.parent / row["image"]),
                                yolo=dict(**score_box(box, target, size), confidence=confidence,
                                          candidates=len(result.boxes)),
                                vit=score_box(preds[index].tolist(), target, size),
                                train_mean=score_box(mean_box, target, size)))
        print(f"YOLO processed {len(records)}/{len(rows)}", flush=True)
    assert len(records) == len(rows)
    aggregate = {key: summarize(records, key) for key in ("yolo", "vit", "train_mean")}
    assert abs(float(paired_iou(preds, labels).mean()) - mean(r["vit"]["iou"] for r in records)) < 1e-6
    by_airport = {a: {key: summarize([r for r in records if r["airport"] == a], key) for key in aggregate}
                  for a in sorted(airports)}
    report = dict(dataset="DEEL-AI/LARD_V2 arcgis test pilot", manifest_sha256=sha(args.manifest),
                  counts={key: len(value) for key, value in splits.items()},
                  test_airports=sorted(airports), unique_test_image_files=len(Counter(r["image_sha256"] for r in records)),
                  yolo=dict(repository=REPOSITORY, revision=REVISION, filename=f"yolo_v8_models/{BOX_NAME}",
                            sha256=BOX_SHA, license="AGPL-3.0", ultralytics=ultralytics.__version__,
                            class_names=official.names, settings=options),
                  vit=dict(checkpoint=str(args.vit), sha256=sha(args.vit), epoch=saved["epoch"], image_size=224),
                  torch=torch.__version__, threads=torch.get_num_threads(), overall=aggregate, by_airport=by_airport)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records), encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    overlay_sheet(args.output, dataset, records)
    print(json.dumps(aggregate, indent=2), flush=True)


def local_corner_order(points):
    return points[[0, 1, 3, 2]]


def summarize_available_corners(summarize_corners, records):
    # Preserve valid ground truth in the per-frame records even when there is no prediction
    scoring = [dict(r, visible=[v and e is not None for v, e in zip(r["visible"], r["corner_error_px"])])
               for r in records]
    return summarize_corners(scoring)


def benchmark_pose(args):
    from runway_geometry import alignment, frame_result, load_annotations, summarize as summarize_corners

    torch.set_num_threads(2)
    geometry = Path("runs/aerovit-geometry")
    rows = load_annotations(args.manifest, geometry / "annotations.json")[0]["test"]
    original = RunwayDataset(args.manifest.parent, rows)
    official = load_official(args.pose, POSE_SHA, pose=True)
    assert official.task == "pose" and set(official.names) == {0}
    assert official.ckpt["train_args"]["imgsz"] == 1024
    options = dict(imgsz=1024, conf=CONFIDENCE, iou=NMS_IOU, device="cpu", verbose=False, save=False, augment=False)
    records = []
    for start in range(0, len(rows), 4):
        images = [original.image(i) for i in range(start, min(start + 4, len(rows)))]
        for index, result in enumerate(official.predict(images, **options), start):
            row = rows[index]
            assert result.orig_shape == (row["height"], row["width"])
            _, confidence, top = select_yolo(result)
            if top is None:
                base = {key: row[key] for key in ("image", "source_split", "row", "airport", "height", "width", "visible")}
                score = dict(**base, truth_px=row["corners_px"], pred_px=None, corner_error_px=[None] * 4,
                             truth_alignment=alignment(row["corners_px"], row["width"], row["height"]),
                             pred_alignment=None, offset_error_px=None, heading_error_deg=None, endpoint_error_px=None)
            else:
                points = local_corner_order(result.keypoints.xyn[top])
                assert points.shape == (4, 2) and torch.isfinite(points).all()
                score = frame_result(row, points.tolist())
            records.append(dict(**score, confidence=confidence))
        print(f"Pose processed {len(records)}/{len(rows)}", flush=True)
    assert len(records) == len(rows) == 40
    custom_dir = geometry / "vit-seed42"
    baseline = json.loads((custom_dir / "test_train_mean.json").read_text())
    vit = json.loads((custom_dir / "test_predictions.json").read_text())
    keys = ("image", "source_split", "row", "airport", "truth_px", "visible", "width", "height")
    for triple in zip(records, vit, baseline, strict=True):
        assert all(triple[0][key] == triple[1][key] == triple[2][key] for key in keys)
    common = [i for i, triple in enumerate(zip(records, vit, baseline, strict=True))
              if all(r["pred_alignment"] is not None for r in triple)]
    detected = [i for i, r in enumerate(records) if r["pred_px"] is not None]
    methods = dict(yolo_pose=records, custom_corner_vit=vit, train_mean=baseline)
    overall = {k: summarize_available_corners(summarize_corners, v) for k, v in methods.items()}
    report = dict(repository=REPOSITORY, revision=REVISION, filename=POSE_NAME, sha256=POSE_SHA,
                  manifest_sha256=sha(args.manifest), license="AGPL-3.0", settings=options,
                  publisher_order=["TL", "TR", "BR", "BL"], scoring_order=["TL", "TR", "BL", "BR"],
                  training_scope="Publisher leave-ArcGIS-out; exact training list not public",
                  poses_detected=len(detected), overall=overall,
                  on_pose_detected={k: summarize_corners([v[i] for i in detected]) for k, v in methods.items()},
                  on_common_valid_alignment={k: summarize_corners([v[i] for i in common]) for k, v in methods.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pose-frames.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records))
    (args.output / "pose-metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, result in overall.items():
        print(name, result["airport_macro"], result["alignment_prediction_valid"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/lard-pilot/manifest.json"))
    parser.add_argument("--vit", type=Path, default=Path("runs/runway-pilot/best.pt"))
    parser.add_argument("--yolo", type=Path, default=Path("data/lard-yolo-weights") / BOX_NAME)
    parser.add_argument("--pose", type=Path, help="Evaluate the pinned ArcGIS leave-one-source-out pose checkpoint only")
    parser.add_argument("--output", type=Path, default=Path("runs/aerovit-runway-yolo"))
    args = parser.parse_args()
    if args.pose is not None:
        if (args.output / "pose-metrics.json").exists():
            parser.error("Choose a new output directory for the pose rerun")
        benchmark_pose(args)
        return
    if args.output.exists():
        parser.error("Choose a new output directory")
    benchmark(args)


if __name__ == "__main__":
    main()
