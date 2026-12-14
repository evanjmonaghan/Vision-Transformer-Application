import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from lard_geometry_subset import CONFIG, CORNERS, DATASET, REVISION, SPLITS, sha256, validate_splits
from vit import ViTBackbone


SEED = 42
STRIDE = 4
POLYGON = (0, 1, 3, 2, 0)


def load_annotations(manifest, annotations):
    original = json.loads(manifest.read_text(encoding="utf-8"))
    airports = validate_splits(original)
    cache = json.loads(annotations.read_text(encoding="utf-8"))
    if (cache["manifest_sha256"] != sha256(manifest) or cache["corner_order"] != list(CORNERS)
            or (cache["dataset"], cache["config"], cache["revision"]) != (DATASET, CONFIG, REVISION)):
        raise ValueError("Wrong pilot manifest, corner order or annotation source")
    splits = cache["splits"]
    if set(splits) != set(SPLITS):
        raise ValueError("Annotation splits do not match the pilot")
    for split in SPLITS:
        if len(original[split]) != len(splits[split]):
            raise ValueError(f"Annotation count mismatch in {split}")
        for pilot, labels in zip(original[split], splits[split]):
            if any(labels.get(key) != value for key, value in pilot.items()):
                raise ValueError(f"Annotation identity mismatch in {split}/{pilot['row']}")
            image = manifest.parent / pilot["image"]
            if labels["image_sha256"] != sha256(image):
                raise ValueError(f"Image bytes changed: {image}")
            points, visible = labels["corners_px"], labels["visible"]
            width, height = labels["width"], labels["height"]
            if len(points) != 4 or len(visible) != 4 or min(width, height) <= 0:
                raise ValueError(f"Invalid annotation for {image}")
            for point, valid in zip(points, visible):
                if point is not None and (len(point) != 2 or not all(math.isfinite(v) for v in point)):
                    raise ValueError(f"Invalid corner in {image}")
                inside = point is not None and 0 <= point[0] < width and 0 <= point[1] < height
                if type(valid) is not bool or valid != inside:
                    raise ValueError(f"Wrong in-frame mask in {image}")
    return splits, airports


class CornerDataset(Dataset):
    def __init__(self, root, rows, image_size):
        self.root, self.rows = root, rows
        self.points = torch.tensor([[p if p is not None else [0, 0] for p in row["corners_px"]]
                                    for row in rows], dtype=torch.float32)
        self.visible = torch.tensor([row["visible"] for row in rows], dtype=torch.bool)
        self.dimensions = torch.tensor([[row["width"], row["height"]] for row in rows], dtype=torch.float32)
        self.normalized = self.points / self.dimensions[:, None]
        self.images = torch.stack([pil_to_tensor(self.image(i).resize((image_size, image_size), Image.Resampling.BILINEAR))
                                   for i in range(len(rows))])

    def __len__(self):
        return len(self.rows)

    def image(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions changed: {row['image']}")
            return image.convert("RGB")

    def __getitem__(self, index):
        return self.images[index].float() / 255, self.normalized[index], self.visible[index]


def conv(in_channels, out_channels, kernel=3, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride,
                                   padding=dilation * (kernel // 2), dilation=dilation),
                         nn.GroupNorm(4, out_channels), nn.GELU())


class CornerRegressor(nn.Module):
    def __init__(self, model, image_size):
        super().__init__()
        self.model = model
        self.grid_size = image_size // STRIDE
        if model == "spatial":
            self.features = nn.Sequential(conv(3, 16, 5, 2), conv(16, 24, 3, 2),
                                          conv(24, 32), conv(32, 32, dilation=2), conv(32, 32, dilation=4))
            self.head = nn.Conv2d(32, 9, 1)
        else:
            self.features = ViTBackbone(image_size, 16, 96, 4, 3, 192)
            self.head = nn.Linear(96, 9 * 16)
        with torch.no_grad():
            self.head.bias.zero_()

    def forward(self, images):
        features = self.features(images * 2 - 1)
        if self.model == "spatial":
            return self.head(features)
        patches = self.grid_size // 4
        fields = self.head(features[:, 1:]).transpose(1, 2).reshape(-1, 9 * 16, patches, patches)
        return F.pixel_shuffle(fields, 4)


def grid_xy(height, width, reference):
    y, x = torch.meshgrid(torch.arange(height, device=reference.device, dtype=reference.dtype) + 0.5,
                          torch.arange(width, device=reference.device, dtype=reference.dtype) + 0.5,
                          indexing="ij")
    return torch.stack((x, y), -1)


# Channel zero finds one shared anchor and the other eight regress ordered offsets from that cell
# Supervise the anchor and offsets around the mean of the usable corners
def corner_loss(fields, normalized, visible):
    keep = visible.any(1)
    if not keep.any():
        return fields.sum() * 0
    fields, normalized, visible = fields[keep], normalized[keep], visible[keep]
    _, _, height, width = fields.shape
    grid = grid_xy(height, width, fields)
    points = torch.where(visible[..., None], normalized, 0) * fields.new_tensor([width, height])
    center = points.sum(1) / visible.sum(1, keepdim=True)
    distance = (grid - center[:, None, None]).square().sum(-1)
    weights = (-distance / (2 * 1.25 ** 2)).flatten(1).softmax(-1).reshape(-1, height, width)
    heat_loss = -(weights.flatten(1) * fields[:, 0].flatten(1).log_softmax(-1)).sum(1).mean()
    offsets = fields[:, 1:].permute(0, 2, 3, 1).reshape(-1, height, width, 4, 2)
    wanted = points[:, None, None] - grid[None, :, :, None]
    residual = F.smooth_l1_loss(offsets, wanted, reduction="none").mean(-1)
    frame_loss = (residual * weights[..., None] * visible[:, None, None]).sum((1, 2, 3)) / visible.sum(1)
    return heat_loss + 0.5 * frame_loss.mean()


def decode(fields):
    batch, _, height, width = fields.shape
    scores = fields[:, 0].flatten(1)
    index = scores.argmax(1)
    grid = grid_xy(height, width, fields).reshape(-1, 2)
    selected = fields[:, 1:].flatten(2)[torch.arange(batch, device=fields.device), :, index]
    return (selected.reshape(batch, 4, 2) + grid[index, None]) / fields.new_tensor([width, height])


@torch.inference_mode()
def infer(model, loaders):
    model.eval()
    return torch.cat([decode(model(images)) for images, _, _ in loaders])


def describe(errors):
    if not errors:
        return {"count": 0, "mean": None, "median": None, "p90": None}
    data = torch.tensor(errors, dtype=torch.float64)
    return {"count": len(errors), "mean": data.mean().item(), "median": data.quantile(0.5).item(),
            "p90": data.quantile(0.9).item()}


def alignment(points, width, height):
    if not all(math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height for x, y in points):
        return None
    tl, tr, bl, br = points
    if tl[0] >= tr[0] or bl[0] >= br[0]:
        return None
    ring = [tl, tr, br, bl] * 2
    for a, b, c in zip(ring[:4], ring[1:], ring[2:]):
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 0:
            return None
    far = [(a + b) / 2 for a, b in zip(tl, tr)]
    near = [(a + b) / 2 for a, b in zip(bl, br)]
    up = near[1] - far[1]
    if up <= 0:
        return None
    return {"far_px": far, "near_px": near, "offset_px": near[0] - width / 2,
            "heading_deg": math.degrees(math.atan2(far[0] - near[0], up))}


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def frame_result(row, points):
    width, height = row["width"], row["height"]
    pred = [[x * width, y * height] for x, y in points]
    labels, visible = row["corners_px"], row["visible"]
    errors = [distance(a, b) if valid else None for a, b, valid in zip(pred, labels, visible)]
    target = alignment(labels, width, height) if all(visible) else None
    estimate = alignment(pred, width, height)
    offset, angle, endpoint = None, None, None
    if target is not None and estimate is not None:
        offset = abs(estimate["offset_px"] - target["offset_px"])
        angle = abs((estimate["heading_deg"] - target["heading_deg"] + 180) % 360 - 180)
        endpoint = sum(distance(estimate[key], target[key]) for key in ("far_px", "near_px")) / 2
    return {"image": row["image"], "source_split": row["source_split"], "row": row["row"],
            "airport": row["airport"], "width": width, "height": height, "visible": visible,
            "truth_px": labels, "pred_px": pred, "corner_error_px": errors,
            "truth_alignment": target, "pred_alignment": estimate,
            "offset_error_px": offset, "heading_error_deg": angle, "endpoint_error_px": endpoint}


def summarize(frames):
    def aggregate(rows):
        def values(key):
            return [row[key] for row in rows if row[key] is not None]

        return {"frames": len(rows), "visible_corners": sum(sum(row["visible"]) for row in rows),
                "corner_px": describe([v for row in rows for v in row["corner_error_px"] if v is not None]),
                "per_corner_px": {key: describe([row["corner_error_px"][i] for row in rows if row["visible"][i]])
                                  for i, key in enumerate(CORNERS)},
                "alignment_target_valid": len(values("truth_alignment")),
                "alignment_prediction_valid": len(values("pred_alignment")),
                "offset_px": describe(values("offset_error_px")),
                "heading_deg": describe(values("heading_error_deg")),
                "centerline_endpoint_px": describe(values("endpoint_error_px"))}

    result = aggregate(frames)
    airports = sorted({row["airport"] for row in frames})
    groups = {airport: aggregate([row for row in frames if row["airport"] == airport]) for airport in airports}
    result["by_airport"] = groups
    result["airport_macro"] = {}
    for key in ("corner_px", "offset_px", "heading_deg", "centerline_endpoint_px"):
        means = [group[key]["mean"] for group in groups.values() if group[key]["count"]]
        result["airport_macro"][key] = {"airports": len(means), "mean": sum(means) / len(means) if means else None}
    return result


def evaluate(dataset, predictions):
    frames = [frame_result(row, points) for row, points in zip(dataset.rows, predictions.tolist(), strict=True)]
    return summarize(frames), frames


def draw_examples(dataset, rows, output):
    def mean_error(index):
        values = [e for e in rows[index]["corner_error_px"] if e is not None]
        return sum(values) / len(values) if values else -1

    airports = sorted({row["airport"] for row in rows})
    indices = [(airport, next(i for i, row in enumerate(rows) if row["airport"] == airport)) for airport in airports]
    indices += [("best", min((i for i in range(len(rows)) if mean_error(i) >= 0), key=mean_error)),
                ("worst", max(range(len(rows)), key=mean_error))]
    invalid = [i for i, row in enumerate(rows) if row["truth_alignment"] and not row["pred_alignment"]]
    if invalid:
        indices.append(("invalid", invalid[0]))
    panels = []
    for label, i in indices:
        row = rows[i]
        image = dataset.image(i)
        draw = ImageDraw.Draw(image)
        draw.line((image.width / 2, 0, image.width / 2, image.height), fill="white", width=1)
        for points, mask, info, color in ((row["truth_px"], row["visible"], row["truth_alignment"], "lime"),
                                          (row["pred_px"], [True] * 4, row["pred_alignment"], "orangered")):
            if all(mask):
                draw.line([tuple(points[j]) for j in POLYGON], fill=color, width=3)
            for j, ((x, y), valid) in enumerate(zip([p or (0, 0) for p in points], mask)):
                if valid:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
                    draw.text((x + 4, y - 10), CORNERS[j], fill=color, stroke_width=1, stroke_fill="black")
            if info:
                x, y = info["near_px"]
                draw.line([tuple(info["near_px"]), tuple(info["far_px"])], fill=color, width=2)
                draw.line((x, y, image.width / 2, y), fill=color, width=1)
        title = f"{label} | {row['airport']} | {row['image']} | corner MAE {mean_error(i):.1f} px"
        status = "invalid predicted alignment" if row["pred_alignment"] is None else "predicted alignment available"
        legend = "lime: truth | red: prediction | white: frame center"
        draw.rectangle((0, 0, min(image.width, 470), 52), fill="black")
        draw.text((7, 6), title + "\n" + legend + "\n" + status, fill="white")
        image.save(output / f"test-{label}-{row['row']}.png")
        panels.append((title, image))
    thumb = 384
    sheet = Image.new("RGB", (thumb * 2, (thumb + 22) * math.ceil(len(panels) / 2)))
    labels = ImageDraw.Draw(sheet)
    for i, (title, image) in enumerate(panels):
        x, y = (i % 2) * thumb, (i // 2) * (thumb + 22)
        labels.text((x + 4, y + 3), title, fill="white")
        sheet.paste(image.resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y + 22))
    sheet.save(output / "test-overview.png")


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    splits, airports = load_annotations(args.manifest, args.annotations)
    args.output.mkdir(parents=True, exist_ok=False)
    train, val = [CornerDataset(args.manifest.parent, splits[s], args.image_size) for s in ("train", "val")]
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val, batch_size=args.batch_size)
    if not train.visible.any(0).all():
        raise ValueError("Missing a corner channel in training")
    mean = (train.normalized * train.visible[..., None]).sum(0) / train.visible.sum(0)[:, None]
    model = CornerRegressor(args.model, args.image_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history, best = [], math.inf
    checkpoint = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for images, points, visible in train_loader:
            if not visible.any():
                continue
            loss = corner_loss(model(images), points, visible)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * visible.any(1).sum().item()
        scores, _ = evaluate(val, infer(model, val_loader))
        score = scores["airport_macro"]["corner_px"]["mean"]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation corner metric is unavailable or nonfinite")
        record = {"epoch": epoch, "train_loss": total / train.visible.any(1).sum().item(),
                  "val_macro_corner_px": score, "val_corner_px": scores["corner_px"]["mean"]}
        history.append(record)
        print(record, flush=True)
        if score < best:
            best = score
            torch.save({"weights": model.state_dict(), "epoch": epoch, "model": args.model,
                        "image_size": args.image_size}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    final = CornerRegressor(saved["model"], saved["image_size"])
    final.load_state_dict(saved["weights"])
    validation, _ = evaluate(val, infer(final, val_loader))
    if validation["airport_macro"]["corner_px"]["mean"] != best:
        raise RuntimeError("Reloaded checkpoint did not reproduce validation score")
    test = CornerDataset(args.manifest.parent, splits["test"], args.image_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    test_scores, test_rows = evaluate(test, infer(final, test_loader))
    baseline, baseline_rows = evaluate(test, mean.expand(len(test), -1, -1))
    report = {"seed": SEED, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "python_torch_version": str(torch.__version__), "parameters": sum(p.numel() for p in final.parameters()),
              "annotation_sha256": sha256(args.annotations), "manifest_sha256": sha256(args.manifest),
              "corner_order": CORNERS, "pixel_frame": "native, x right, y down", "stage4": "image-plane proxy only",
              "best_epoch": saved["epoch"], "selection": "minimum validation airport-macro mean corner distance",
              "counts": {s: len(splits[s]) for s in SPLITS}, "airports": {s: sorted(airports[s]) for s in SPLITS},
              "visible_corner_counts": {s: [sum(row["visible"][i] for row in splits[s]) for i in range(4)] for s in SPLITS},
              "history": history, "validation": validation, "test": test_scores,
              "train_mean_corners_normalized": mean.tolist(), "test_mean_baseline": baseline}
    draw_examples(test, test_rows, args.output)
    for name, payload in (("metrics.json", report), ("test_predictions.json", test_rows),
                          ("test_train_mean.json", baseline_rows)):
        (args.output / name).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print({name: report[name]["airport_macro"] for name in ("test", "test_mean_baseline")}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/lard-pilot/manifest.json"))
    parser.add_argument("--annotations", type=Path, default=Path("runs/aerovit-geometry/annotations.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/aerovit-geometry/spatial-seed42"))
    parser.add_argument("--model", choices=("spatial", "vit"), default="spatial")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if (min(args.epochs, args.threads, args.batch_size, args.image_size) < 1 or args.image_size % 16
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive counts and learning rate and an image size divisible by 16")
    run(args)


if __name__ == "__main__":
    main()
