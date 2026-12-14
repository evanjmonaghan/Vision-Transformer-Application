"""Run and verify the spatial CNN and DEEL pose references on the frozen expanded cohort."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from runway_geometry import CORNERS, POLYGON, CornerRegressor, alignment, corner_loss, evaluate, frame_result, infer, summarize
from runway_vit_improve import RunwayDataset, expanded_splits, save_json
from runway_yolo_comparison import CONFIDENCE, NMS_IOU, POSE_NAME, POSE_SHA, REPOSITORY, REVISION, load_official, local_corner_order, select_yolo, sha

MANIFEST = Path("data/lard-geometry-scale/manifest.json")
MANIFEST_SHA = "15dd0b9e32cc384ce8f631c029da3add3ed30e5e1cce3510427a1f298bb473e6"
OUTPUT = Path("runs/aerovit-scale-references")
POSE = Path("data/lard-yolo-weights") / POSE_NAME
POSE_ARGS = dict(imgsz=1024, conf=CONFIDENCE, iou=NMS_IOU, device="cpu", verbose=False, save=False, augment=False)
METHODS = ("yolo_pose", "spatial_cnn", "train_mean")
FRAME_KEYS = ("image", "source_split", "row", "airport", "width", "height", "visible")
SEED = 42
SIZE = 320
POSE_REPLAY_ATOL_PX = 1e-3
POSE_REPLAY_ATOL_CONF = 1e-6


def frozen_splits(path):
    if sha(path) != MANIFEST_SHA:
        raise ValueError("Expected the pinned expanded cohort manifest")
    splits = expanded_splits(path, path.parent)
    for split, quota, airports, source in (("train", 32, 32, "train"), ("val", 16, 10, "train"),
                                          ("test", 16, 12, "test")):
        rows = splits[split]
        counts = Counter(r["airport"] for r in rows)
        if (len(counts) != airports or set(counts.values()) != {quota}
                or any(r["source_split"] != source or not all(r["visible"]) for r in rows)):
            raise ValueError(f"Unexpected {split} inventory or annotation mask")
    return splits


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def outcome(row, points):
    if points is None:
        target = alignment(row["corners_px"], row["width"], row["height"]) if all(row["visible"]) else None
        score = dict({k: row[k] for k in FRAME_KEYS}, truth_px=row["corners_px"], truth_alignment=target,
                     pred_px=None, corner_error_px=[None] * 4, pred_alignment=None,
                     offset_error_px=None, heading_error_deg=None, endpoint_error_px=None)
    else:
        score = frame_result(row, points)
        if not all(math.isfinite(v) for point in score["pred_px"] for v in point):
            raise ValueError(f"Nonfinite prediction on {row['image']}")
    return dict(score, image_sha256=row["image_sha256"])


@contextmanager
def pose_cpu_cap(threads):
    # Ultralytics resets PyTorch's thread count during the first CPU predict
    from ultralytics.utils import torch_utils

    old = torch_utils.NUM_THREADS
    torch_utils.NUM_THREADS = threads
    try:
        yield
    finally:
        torch_utils.NUM_THREADS = old


def pose_rows(model, dataset, progress=False):
    records = []
    for start in range(0, len(dataset), 4):
        indices = range(start, min(start + 4, len(dataset)))
        images = [dataset.image(i) for i in indices]
        for i, result in zip(indices, model.predict(images, **POSE_ARGS), strict=True):
            row = dataset.rows[i]
            if result.orig_shape != (row["height"], row["width"]):
                raise ValueError(f"Wrong original image shape for {row['image']}")
            _, conf, top = select_yolo(result)
            points = None
            if top is not None:
                keypoints = local_corner_order(result.keypoints.xyn[top])
                if keypoints.shape != (4, 2) or not torch.isfinite(keypoints).all():
                    raise ValueError(f"Invalid keypoint tensor for {row['image']}")
                points = keypoints.tolist()
            records.append(dict(outcome(row, points), confidence=conf, candidates=len(result.boxes)))
        if progress and (len(records) % 32 == 0 or len(records) == len(dataset)):
            print(f"Pose processed {len(records)}/{len(dataset)}", flush=True)
    return records


def load_pose(path):
    model = load_official(path, POSE_SHA, pose=True)
    if (model.task != "pose" or set(model.names) != {0} or model.ckpt["train_args"]["imgsz"] != 1024
            or tuple(model.model.model[-1].kpt_shape) != (4, 2)):
        raise ValueError("Unexpected publisher pose task or shape")
    return model


def run_yolo(args, splits):
    import ultralytics

    out = args.output / "yolo_pose"
    out.mkdir(parents=True, exist_ok=False)
    model = load_pose(args.pose)
    with pose_cpu_cap(args.threads):
        records = pose_rows(model, RunwayDataset(args.manifest.parent, splits["test"], SIZE), progress=True)
    jsonl(out / "test-frames.jsonl", records)
    save_json(out / "metrics.json", dict(
        manifest_sha256=MANIFEST_SHA, repository=REPOSITORY, revision=REVISION, checkpoint=POSE_NAME,
        checkpoint_sha256=POSE_SHA, ultralytics=ultralytics.__version__, torch=str(torch.__version__),
        settings=POSE_ARGS, threads=torch.get_num_threads(), publisher_corner_order=["TL", "TR", "BR", "BL"],
        scoring_corner_order=CORNERS, publisher_exposure="Leave-ArcGIS-out training configuration; exact training membership and validation exposure not independently established",
        **method_report(records)))


def load_cnn(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["manifest_sha256"] != MANIFEST_SHA or saved["model"] != "spatial" or saved["image_size"] != SIZE
            or saved["corner_order"] != list(CORNERS)):
        raise ValueError("Wrong spatial CNN checkpoint or cohort")
    model = CornerRegressor("spatial", SIZE)
    model.load_state_dict(saved["weights"])
    return model, saved


def train_mean(dataset):
    if not dataset.visible.any(0).all():
        raise ValueError("Training labels do not cover all corner channels")
    return (dataset.normalized * dataset.visible[..., None]).sum(0) / dataset.visible.sum(0)[:, None]


def run_cnn(args, splits):
    out = args.output / "spatial_cnn"
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    train, val = [RunwayDataset(args.manifest.parent, splits[s], SIZE, cache=True) for s in ("train", "val")]
    train_batches = DataLoader(train, args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val_batches = DataLoader(val, args.batch_size)
    reference = train_mean(train)
    model = CornerRegressor("spatial", SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history, best = [], math.inf
    checkpoint = out / "best.pt"
    best_pred = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, points, mask in train_batches:
            loss = corner_loss(model(images), points, mask)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite spatial CNN loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        val_pred = infer(model, val_batches)
        summary, _ = evaluate(val, val_pred)
        score = summary["airport_macro"]["corner_px"]["mean"]
        if score is None or not math.isfinite(score):
            raise ValueError("Nonfinite spatial CNN validation score")
        record = dict(epoch=epoch, train_loss=total / len(train), val_macro_corner_px=score)
        history.append(record)
        print(record, flush=True)
        if score < best:
            best, best_pred = score, val_pred
            torch.save(dict(weights=model.state_dict(), epoch=epoch, manifest_sha256=MANIFEST_SHA,
                            model="spatial", image_size=SIZE, corner_order=list(CORNERS), train_mean=reference,
                            train_ids=[[r["source_split"], r["row"]] for r in splits["train"]]), out / "best.tmp")
            (out / "best.tmp").replace(checkpoint)
        save_json(out / "history.json", history)
    final, saved = load_cnn(checkpoint)
    val_pred = infer(final, val_batches)
    torch.testing.assert_close(val_pred, best_pred, rtol=0, atol=0)
    validation, val_records = evaluate(val, val_pred)
    jsonl(out / "val-frames.jsonl", [dict(r, image_sha256=m["image_sha256"])
                                     for m, r in zip(val.rows, val_records, strict=True)])
    test = RunwayDataset(args.manifest.parent, splits["test"], SIZE)
    test_pred = infer(final, DataLoader(test, args.batch_size))
    records = [outcome(r, p) for r, p in zip(test.rows, test_pred.tolist(), strict=True)]
    constant = [outcome(r, reference.tolist()) for r in test.rows]
    jsonl(out / "test-frames.jsonl", records)
    jsonl(out / "train-mean-test-frames.jsonl", constant)
    save_json(out / "metrics.json", dict(manifest_sha256=MANIFEST_SHA, checkpoint_sha256=sha(checkpoint),
              train_used=len(train), val_used=len(val), best_epoch=saved["epoch"], epochs=args.epochs,
              selection="minimum validation airport-macro mean Euclidean corner error; first epoch on ties",
              seed=SEED, image_size=SIZE, parameters=sum(p.numel() for p in final.parameters()),
              augmentation=False, optimizer="AdamW lr=0.001", loss="shared anchor heatmap + four ordered corner offsets",
              batch_size=args.batch_size, threads=torch.get_num_threads(), torch=str(torch.__version__),
              corner_order=CORNERS, validation=validation, test=method_report(records),
              train_mean=method_report(constant), train_mean_normalized=reference.tolist()))


def method_report(rows):
    detected = [r for r in rows if r["pred_px"] is not None]
    alignable = [r for r in rows if r["offset_error_px"] is not None]
    coverage = {}
    for airport in sorted({r["airport"] for r in rows}):
        group = [r for r in rows if r["airport"] == airport]
        coverage[airport] = dict(frames=len(group), emitted=sum(r["pred_px"] is not None for r in group),
                                 valid_prediction_geometry=sum(r["pred_alignment"] is not None for r in group),
                                 valid_paired_geometry=sum(r["offset_error_px"] is not None for r in group))
    return dict(frames=len(rows), emitted=len(detected), valid_prediction_geometry=sum(r["pred_alignment"] is not None for r in rows),
                valid_truth_geometry=sum(r["truth_alignment"] is not None for r in rows),
                valid_paired_geometry=len(alignable), coverage_by_airport=coverage, on_emitted=summarize(detected))


def require_close(expected, actual):
    if expected is None or actual is None:
        if expected is not actual:
            raise ValueError(f"Missing value mismatch: {expected} != {actual}")
    elif not math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(f"Metric mismatch: {expected} != {actual}")


def geometric_terms(points, w, h):
    if points is None or any(not (0 <= x < w and 0 <= y < h) for x, y in points):
        return None
    a, b, d, c = points
    if min(b[0] - a[0], c[0] - d[0]) <= 0:
        return None
    ring = a, b, c, d
    for i, (x, y) in enumerate(ring):
        q, r = ring[(i + 1) % 4], ring[(i + 2) % 4]
        if (q[0] - x) * (r[1] - y) <= (q[1] - y) * (r[0] - x):
            return None
    f = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    n = (c[0] + d[0]) / 2, (c[1] + d[1]) / 2
    dy = n[1] - f[1]
    if dy <= 0:
        return None
    return f, n, (n[0] - w / 2), math.atan((f[0] - n[0]) / dy) * 180 / math.pi


def verify_frame(label, row):
    if any(row[k] != label[k] for k in (*FRAME_KEYS, "image_sha256")) or row["truth_px"] != label["corners_px"]:
        raise ValueError("Prediction row identity, image hash, dimensions or labels differ from manifest")
    pred = row["pred_px"]
    errors = [None] * 4 if pred is None else [math.dist(p, t) if v else None
                                              for p, t, v in zip(pred, row["truth_px"], row["visible"], strict=True)]
    for expected, actual in zip(errors, row["corner_error_px"], strict=True):
        require_close(expected, actual)
    truth, est = (geometric_terms(p, row["width"], row["height"]) for p in (row["truth_px"], pred))
    for terms, key in ((truth, "truth_alignment"), (est, "pred_alignment")):
        stored = row[key]
        if (terms is None) != (stored is None):
            raise ValueError("Geometry validity does not reproduce")
        if terms is not None:
            f, n, offset, angle = terms
            for expected, actual in zip((*f, *n, offset, angle), (*stored["far_px"], *stored["near_px"],
                                                                 stored["offset_px"], stored["heading_deg"]), strict=True):
                require_close(expected, actual)
    if truth is None or est is None:
        geometry = [None] * 3
    else:
        geometry = [abs(est[2] - truth[2]), abs(est[3] - truth[3]),
                    (math.dist(est[0], truth[0]) + math.dist(est[1], truth[1])) / 2]
    for expected, key in zip(geometry, ("offset_error_px", "heading_error_deg", "endpoint_error_px"), strict=True):
        require_close(expected, row[key])
    return errors, geometry


def verify_summary(summary, rows, independent):
    getters = {"corner_px": (0, None), "offset_px": (1, 0), "heading_deg": (1, 1), "centerline_endpoint_px": (1, 2)}
    for name, (group, index) in getters.items():
        def values(pairs):
            if index is None:
                return [e for metrics in pairs for e in metrics[group] if e is not None]
            return [metrics[group][index] for metrics in pairs if metrics[group][index] is not None]
        def compare_stats(v, result):
            if len(v) != result["count"]:
                raise ValueError("Metric cardinality does not reproduce")
            p90 = None
            if v:
                lo, fraction = divmod((len(v) - 1) * 9, 10)
                s = sorted(v)
                p90 = s[lo] if not fraction else s[lo] + fraction / 10 * (s[lo + 1] - s[lo])
            for expected, key in ((mean(v) if v else None, "mean"), (median(v) if v else None, "median"), (p90, "p90")):
                require_close(expected, result[key])
        compare_stats(values(independent), summary[name])
        airport_means = []
        if set(summary["by_airport"]) != {r["airport"] for r in rows}:
            raise ValueError("Summary airport identities differ from selected frames")
        for airport, a in summary["by_airport"].items():
            v = values([m for r, m in zip(rows, independent, strict=True) if r["airport"] == airport])
            compare_stats(v, a[name])
            if v:
                airport_means.append(mean(v))
        if len(airport_means) != summary["airport_macro"][name]["airports"]:
            raise ValueError("Airport denominator does not reproduce")
        require_close(mean(airport_means) if airport_means else None, summary["airport_macro"][name]["mean"])


def compare(rows, methods):
    if set(methods) != set(METHODS):
        raise ValueError("Expected exactly the three reference methods")
    independent = {k: [verify_frame(m, r) for m, r in zip(rows, rs, strict=True)] for k, rs in methods.items()}
    # Build joint masks by manifest position once, then apply exactly those IDs to each model.
    subsets = {
        "on_common_emitted_corners": [i for i in range(len(rows)) if all(methods[k][i]["pred_px"] is not None for k in METHODS)],
        "on_common_valid_alignment": [i for i in range(len(rows)) if all(methods[k][i]["offset_error_px"] is not None for k in METHODS)],
    }
    for k in METHODS:
        if k != "yolo_pose" and any(r["pred_px"] is None for r in methods[k]):
            raise ValueError(f"Unexpected missing prediction from {k}")
    for r in methods["yolo_pose"]:
        found = r["pred_px"] is not None
        if found != (r["candidates"] > 0) or (found and not CONFIDENCE <= r["confidence"] <= 1) or (not found and r["confidence"] is not None):
            raise ValueError("Pose detection counts, confidence and missing pose disagree")
    report: dict[str, Any] = dict(manifest_sha256=MANIFEST_SHA, test_rows=len(rows), corner_order=CORNERS,
                  metric_verification="Per-frame identity, native errors, valid-geometry masks and joint summaries independently recomputed from saved coordinates",
                  overall={k: method_report(rs) for k, rs in methods.items()})
    for k, rs in methods.items():
        idx = [i for i, r in enumerate(rs) if r["pred_px"] is not None]
        verify_summary(report["overall"][k]["on_emitted"], [rs[i] for i in idx], [independent[k][i] for i in idx])
    for subset, indices in subsets.items():
        report[subset] = dict(frames=len(indices), airports=len({rows[i]["airport"] for i in indices}),
                              ids=[[rows[i]["source_split"], rows[i]["row"]] for i in indices], scores={})
        for k in METHODS:
            rs = [methods[k][i] for i in indices]
            result = summarize(rs)
            verify_summary(result, rs, [independent[k][i] for i in indices])
            report[subset]["scores"][k] = result
    return report


def draw_overlays(dataset, methods, output):
    yolo, cnn = (methods[k] for k in METHODS[:2])
    emitted = [i for i, r in enumerate(yolo) if r["pred_px"] is not None]
    candidates = [("YOLO best", min(emitted, key=lambda i: mean(yolo[i]["corner_error_px"]))),
                  ("YOLO worst", max(emitted, key=lambda i: mean(yolo[i]["corner_error_px"]))),
                  ("CNN worst", max(range(len(cnn)), key=lambda i: mean(cnn[i]["corner_error_px"])))] if emitted else []
    candidates += [(label, i) for label, i in (("YOLO miss", next((i for i, r in enumerate(yolo) if r["pred_px"] is None), None)),
                                               ("CNN invalid geometry", next((i for i, r in enumerate(cnn) if r["pred_alignment"] is None), None)),
                                               ("YOLO invalid geometry", next((i for i in emitted if yolo[i]["pred_alignment"] is None), None)))
                   if i is not None]
    panels = []
    overlays = output / "overlays"
    overlays.mkdir(exist_ok=False)
    for label, i in candidates:
        image = dataset.image(i)
        r = yolo[i]
        d = ImageDraw.Draw(image)
        for points, color in ((r["truth_px"], "lime"), (r["pred_px"], "cyan"), (cnn[i]["pred_px"], "orangered")):
            if points is not None:
                d.line([tuple(points[j]) for j in POLYGON], fill=color, width=2)
                for (x, y), corner in zip(points, CORNERS, strict=True):
                    d.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
                    d.text((x + 4, y - 9), corner, fill=color, stroke_width=1, stroke_fill="black")
        title = f"{label} | {r['airport']} row {r['row']}"
        d.rectangle((0, 0, 415, 40), fill="black")
        d.text((5, 5), title + "\nlime: truth | cyan: YOLO | orange: CNN", fill="white")
        image.save(overlays / f"{label.lower().replace(' ', '-')}-{r['row']}.png")
        panels.append(image.resize((384, 384), Image.Resampling.LANCZOS))
    if panels:
        sheet = Image.new("RGB", (3 * 384, math.ceil(len(panels) / 3) * 384))
        for i, panel in enumerate(panels):
            sheet.paste(panel, (i % 3 * 384, i // 3 * 384))
        sheet.save(output / "test-overview.png")


def load_exports(output):
    return dict(yolo_pose=read_rows(output / "yolo_pose/test-frames.jsonl"),
                spatial_cnn=read_rows(output / "spatial_cnn/test-frames.jsonl"),
                train_mean=read_rows(output / "spatial_cnn/train-mean-test-frames.jsonl"))


def verify_pose_replay(actual, expected):
    keys = (*FRAME_KEYS, "image_sha256", "truth_px", "candidates")
    if (any(actual[k] != expected[k] for k in keys)
            or (actual["pred_px"] is None) != (expected["pred_px"] is None)
            or (actual["pred_alignment"] is None) != (expected["pred_alignment"] is None)):
        raise ValueError(f"YOLO replay identity or coverage differs for {actual['image']}")
    if expected["pred_px"] is not None:
        delta = max(abs(a - b) for p, q in zip(actual["pred_px"], expected["pred_px"], strict=True)
                    for a, b in zip(p, q, strict=True))
        conf = abs(actual["confidence"] - expected["confidence"])
        if delta > POSE_REPLAY_ATOL_PX or conf > POSE_REPLAY_ATOL_CONF:
            raise ValueError(f"YOLO replay coordinates or confidence differ for {actual['image']}")
        return delta, conf
    return 0.0, 0.0


def verify_saved(args, splits):
    import ultralytics

    rows = splits["test"]
    methods = load_exports(args.output)
    report = compare(rows, methods)
    stored = json.loads((args.output / "matched-metrics.json").read_text())
    if stored != json.loads(json.dumps(report)):
        raise ValueError("Saved matched report does not reproduce")
    yolo_report = json.loads((args.output / "yolo_pose/metrics.json").read_text())
    cnn_report = json.loads((args.output / "spatial_cnn/metrics.json").read_text())
    for method, metrics in (("yolo_pose", yolo_report), ("spatial_cnn", cnn_report["test"]), ("train_mean", cnn_report["train_mean"])):
        if any(metrics[k] != v for k, v in report["overall"][method].items()):
            raise ValueError(f"Separate {method} report does not reproduce")
    if yolo_report["ultralytics"] != ultralytics.__version__ or yolo_report["checkpoint_sha256"] != sha(args.pose):
        raise ValueError("Pose replay runtime or checkpoint changed")
    checkpoint = args.output / "spatial_cnn/best.pt"
    if cnn_report["checkpoint_sha256"] != sha(checkpoint):
        raise ValueError("CNN checkpoint hash differs")
    cnn, saved = load_cnn(checkpoint)
    if saved["train_ids"] != [[r["source_split"], r["row"]] for r in splits["train"]]:
        raise ValueError("CNN training identities differ")
    val_records = read_rows(args.output / "spatial_cnn/val-frames.jsonl")
    val_errors = [verify_frame(m, r) for m, r in zip(splits["val"], val_records, strict=True)]
    verify_summary(cnn_report["validation"], val_records, val_errors)
    history = json.loads((args.output / "spatial_cnn/history.json").read_text())
    best = min(history, key=lambda r: r["val_macro_corner_px"])
    if len(history) != cnn_report["epochs"] or best["epoch"] != saved["epoch"] or saved["epoch"] != cnn_report["best_epoch"]:
        raise ValueError("CNN checkpoint did not come from the best validation epoch")
    require_close(best["val_macro_corner_px"], cnn_report["validation"]["airport_macro"]["corner_px"]["mean"])

    # Rebuild the training-only constant without the training tensor code.
    for j in range(4):
        for a, dim in enumerate(("width", "height")):
            train = [r for r in splits["train"] if r["visible"][j]]
            reference = mean(r["corners_px"][j][a] / r[dim] for r in train)
            if not math.isclose(float(saved["train_mean"][j, a]), reference, abs_tol=1e-7):
                raise ValueError("Training mean does not reproduce")
            for r in methods["train_mean"]:
                require_close(float(saved["train_mean"][j, a]) * r[dim], r["pred_px"][j][a])
    # Replay one original inference batch for a miss (if present) and for a detection
    chosen = {next((i for i, r in enumerate(methods["yolo_pose"]) if (r["pred_px"] is not None) == emitted), 0)
              for emitted in (False, True)}
    official = load_pose(args.pose)
    yolo_replay, cnn_replay = set(), set()
    max_px, max_conf = 0.0, 0.0
    for n in sorted(chosen):
        start = n // 4 * 4
        if start not in yolo_replay:
            torch.set_num_threads(args.threads)
            torch.use_deterministic_algorithms(False)
            dataset = RunwayDataset(args.manifest.parent, rows[start:start + 4], SIZE)
            with pose_cpu_cap(args.threads):
                actual = pose_rows(official, dataset)
            for r, expected in zip(actual, methods["yolo_pose"][start:start + 4], strict=True):
                px, conf = verify_pose_replay(r, expected)
                max_px, max_conf = max(px, max_px), max(conf, max_conf)
            yolo_replay.add(start)
        batch_size = cnn_report["batch_size"]
        start = n // batch_size * batch_size
        if start not in cnn_replay:
            torch.set_num_threads(cnn_report["threads"])
            torch.use_deterministic_algorithms(True)
            dataset = RunwayDataset(args.manifest.parent, rows[start:start + batch_size], SIZE)
            pred = infer(cnn, DataLoader(dataset, batch_size))
            for r, p, expected in zip(dataset.rows, pred.tolist(), methods["spatial_cnn"][start:start + batch_size], strict=True):
                if outcome(r, p) != expected:
                    raise ValueError(f"CNN replay differs for {r['image']}")
            cnn_replay.add(start)
    overlays = [args.output / "test-overview.png", *sorted((args.output / "overlays").glob("*.png"))]
    for p in overlays:
        with Image.open(p) as im:
            im.load()
    receipt = dict(manifest_sha256=MANIFEST_SHA, test_rows=len(rows), val_rows=len(val_records), independent_metric_parity=True,
                   cnn_selected_epoch=saved["epoch"],
                   matched_corner_ids=report["on_common_emitted_corners"]["frames"],
                   matched_alignment_ids=report["on_common_valid_alignment"]["frames"],
                   cnn_checkpoint_sha256=sha(checkpoint), yolo_checkpoint_sha256=POSE_SHA,
                   yolo_test_replay_batch_starts=sorted(yolo_replay), cnn_test_replay_batch_starts=sorted(cnn_replay),
                   yolo_replay_max_abs_coordinate_delta_px=max_px, yolo_replay_coordinate_tolerance_px=POSE_REPLAY_ATOL_PX,
                   yolo_replay_max_abs_confidence_delta=max_conf, yolo_replay_confidence_tolerance=POSE_REPLAY_ATOL_CONF,
                   decoded_overlays=len(overlays))
    save_json(args.output / "verification.json", receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("yolo", "cnn", "compare", "verify"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pose", type=Path, default=POSE)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    torch.set_num_threads(args.threads)
    splits = frozen_splits(args.manifest)
    if args.mode == "yolo":
        run_yolo(args, splits)
    elif args.mode == "cnn":
        run_cnn(args, splits)
    elif args.mode == "compare":
        methods = load_exports(args.output)
        report = compare(splits["test"], methods)
        if (args.output / "matched-metrics.json").exists():
            raise ValueError("Matched report already exists")
        draw_overlays(RunwayDataset(args.manifest.parent, splits["test"], SIZE), methods, args.output)
        save_json(args.output / "matched-metrics.json", report)
        for key in ("on_common_emitted_corners", "on_common_valid_alignment"):
            print(key, report[key]["frames"], {k: r["airport_macro"] for k, r in report[key]["scores"].items()})
    else:
        verify_saved(args, splits)


if __name__ == "__main__":
    main()
