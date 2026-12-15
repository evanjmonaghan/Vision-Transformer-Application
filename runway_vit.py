# Trains and evaluates the runway corner model

import argparse
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from scripts.lard_scale_data import CORNERS, SPLITS, sha256
from scripts.runway_geometry import describe, draw_examples, evaluate, summarize
from vit import ViTBackbone

FORMAT = "runway-vit-keypoints-v2"
PATCH = 20
EDGES = ((0, 1), (2, 3), (0, 2), (1, 3))


def conv(in_channels, out_channels, kernel=3, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride,
                                   padding=dilation * (kernel // 2), dilation=dilation),
                         nn.GroupNorm(4, out_channels), nn.GELU())


class RunwayKeypointViT(nn.Module):
    def __init__(self, image_size):
        super().__init__()
        self.patches = image_size // PATCH
        self.backbone = ViTBackbone(image_size, PATCH, 64, 4, 3, 128)
        self.context = nn.Conv2d(64, 24, 1)
        self.detail = nn.Sequential(conv(3, 12, 5, 2), conv(12, 24, 5, 2),
                                    conv(24, 24), conv(24, 24, dilation=2), conv(24, 24, dilation=4))
        self.fuse = nn.Sequential(conv(48, 24), conv(24, 24, dilation=2), nn.Conv2d(24, 4, 1))

    def forward(self, images):
        images = images * 2 - 1
        tokens = self.backbone(images)[:, 1:]
        coarse = self.context(tokens.transpose(1, 2).reshape(images.shape[0], 64, self.patches, self.patches))
        fine = self.detail(images)
        coarse = F.interpolate(coarse, fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((fine, coarse), dim=1))


def normalized_grid(logits):
    h, w = logits.shape[-2:]
    y, x = torch.meshgrid((torch.arange(h, device=logits.device, dtype=logits.dtype) + 0.5) / h,
                          (torch.arange(w, device=logits.device, dtype=logits.dtype) + 0.5) / w, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def decode(logits):
    return logits.flatten(2).softmax(-1) @ normalized_grid(logits)


def keypoint_loss(logits, points, visible):
    # Select labeled channels before computing targets so masked NaNs cannot propagate
    if not visible.any():
        return logits.sum() * 0
    grid = normalized_grid(logits)
    log_prob = logits.flatten(2).log_softmax(-1)
    scale = logits.new_tensor([logits.shape[-1], logits.shape[-2]])
    delta = (grid[None] - points[visible][:, None]) * scale
    targets = (-delta.square().sum(-1) / (2 * 1.5**2)).softmax(-1)
    heat = -(targets * log_prob[visible]).sum(-1).mean()
    pred = log_prob.exp() @ grid
    coord = F.smooth_l1_loss(pred[visible], points[visible], beta=0.04)
    edge_errors = []
    for a, b in EDGES:
        valid = visible[:, a] & visible[:, b]
        if valid.any():
            edge_errors.append(F.smooth_l1_loss(pred[valid, a] - pred[valid, b],
                                               points[valid, a] - points[valid, b], beta=0.025))
    return heat + 20 * coord + (4 * torch.stack(edge_errors).mean() if edge_errors else 0)


def transform(images, points, visible, flip, shift):
    # Coordinates use x divided by width and y divided by height
    permutation = torch.tensor([1, 0, 3, 2], device=points.device)
    reflected = points[:, permutation].clone()
    reflected[..., 0] = 1 - reflected[..., 0]
    moved = torch.where(flip[:, None, None], reflected, points) + shift[:, None]
    visible = torch.where(flip[:, None], visible[:, permutation], visible)
    visible = visible & ((moved >= 0) & (moved < 1)).all(-1)
    affine = images.new_zeros((len(images), 2, 3))
    sign = torch.where(flip, -1, 1)
    affine[:, 0, 0], affine[:, 1, 1] = sign, 1
    affine[:, 0, 2], affine[:, 1, 2] = -2 * shift[:, 0] * sign, -2 * shift[:, 1]
    grid = F.affine_grid(affine, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="border", align_corners=False), moved, visible


def augment(images, points, visible, rng):
    flip, x, y, contrast, brightness = torch.rand((5, len(images)), generator=rng).to(images.device)
    shift = torch.stack((x - 0.5, y - 0.5), -1) * images.new_tensor([0.14, 0.10])
    images, points, visible = transform(images, points, visible, flip < 0.5, shift)
    images = (images - 0.5) * (0.75 + 0.5 * contrast[:, None, None, None]) + 0.5
    return (images + (brightness[:, None, None, None] - 0.5) * 0.16).clamp(0, 1), points, visible


def expanded_splits(manifest, image_root):
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    splits = payload["splits"]
    if payload.get("corner_order", list(CORNERS)) != list(CORNERS):
        raise ValueError("Wrong corner order; expected TL, TR, BL, BR")
    if set(splits) != set(SPLITS) or any(not isinstance(splits[split], list) or not splits[split] for split in SPLITS):
        raise ValueError("Expected nonempty train, val and test lists")
    root = image_root.resolve()
    seen_ids, seen_paths, seen_hashes, seen_airports = set(), set(), {}, {}
    for split in SPLITS:
        for row in splits[split]:
            identity = row["source_split"], row["row"]
            if (not isinstance(identity[0], str) or not identity[0].strip()
                    or type(identity[1]) is not int or identity[1] < 0 or identity in seen_ids):
                raise ValueError(f"Invalid or duplicate source identity: {identity}")
            airport = row["airport"]
            if not isinstance(airport, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", airport):
                raise ValueError(f"Empty or invalid airport: {identity}")
            if seen_airports.setdefault(airport.upper(), (split, airport)) != (split, airport):
                raise ValueError(f"Airport appears in multiple splits or with inconsistent spelling: {airport}")
            relative = Path(row["image"])
            image = (root / relative).resolve()
            if relative.is_absolute() or not image.is_relative_to(root) or image in seen_paths:
                raise ValueError(f"Image path escapes root or is duplicated: {relative}")
            width, height = row["width"], row["height"]
            points, visible = row["corners_px"], row["visible"]
            if (type(width) is not int or type(height) is not int or min(width, height) <= 0
                    or len(points) != 4 or len(visible) != 4):
                raise ValueError(f"Invalid image dimensions or corners: {identity}")
            for point, valid in zip(points, visible):
                if point is not None and (not isinstance(point, list) or len(point) != 2
                                          or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
                    raise ValueError(f"Invalid corner coordinate: {identity}")
                inside = point is not None and 0 <= point[0] < width and 0 <= point[1] < height
                if type(valid) is not bool or valid != inside:
                    raise ValueError(f"Wrong in-frame mask: {identity}")
            digest = sha256(image)
            if digest != row["image_sha256"] or seen_hashes.setdefault(digest, split) != split:
                raise ValueError(f"Image hash disagrees or leaks across splits: {identity}")
            with Image.open(image) as decoded:
                if decoded.size != (width, height):
                    raise ValueError(f"Wrong image dimensions: {identity}")
            seen_ids.add(identity)
            seen_paths.add(image)
    return splits


def training_subset(rows, limit, seed):
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["source_split"], r["row"])):
        groups[row["airport"]].append(row)
    queues = [groups[key] for key in sorted(groups)]
    rng.shuffle(queues)
    for group in queues:
        rng.shuffle(group)
    selected = []
    while len(selected) < limit:
        for group in queues:
            if group:
                selected.append(group.pop())
                if len(selected) == limit:
                    break
    return selected


class RunwayDataset(Dataset):
    def __init__(self, root, rows, size, cache=False):
        self.root, self.rows, self.size = root, rows, size
        self.visible = torch.tensor([r["visible"] for r in rows], dtype=torch.bool)
        points = torch.tensor([[p if v else [0, 0] for p, v in zip(r["corners_px"], r["visible"])] for r in rows],
                              dtype=torch.float32)
        dimensions = torch.tensor([[r["width"], r["height"]] for r in rows], dtype=torch.float32)
        self.normalized = points / dimensions[:, None]
        self.images = torch.stack([self.read(i) for i in range(len(rows))]) if cache else None

    def __len__(self):
        return len(self.rows)

    def image(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions changed: {row['image']}")
            return image.convert("RGB")

    def read(self, i):
        return pil_to_tensor(self.image(i).resize((self.size, self.size), Image.Resampling.BILINEAR))

    def __getitem__(self, i):
        image = self.read(i) if self.images is None else self.images[i]
        return image.float() / 255, self.normalized[i], self.visible[i]


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    return torch.cat([decode(model(images.to(device))).cpu() for images, _, _ in loader])


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["corner_order"] != list(CORNERS):
        raise ValueError("Incompatible checkpoint")
    model = RunwayKeypointViT(saved["image_size"]).to(device)
    model.load_state_dict(saved["weights"])
    return model, saved


def localization_summary(rows):
    # Oracle recentering is a diagnostic only and never changes predictions or selection
    distances, shapes = [], []
    for row in rows:
        if not all(row["visible"]):
            continue
        true = torch.tensor(row["truth_px"], dtype=torch.float64)
        delta = torch.tensor(row["pred_px"], dtype=torch.float64) - true
        shift = delta.mean(0)
        distances.append(shift.norm().item())
        shapes.extend((delta - shift).norm(dim=1).tolist())
    return {"centroid_px": describe(distances), "oracle_recentered_corner_px": describe(shapes)}


def export(dataset, split, pred, mean, output):
    scores, rows = evaluate(dataset, pred)
    baseline, mean_rows = evaluate(dataset, mean.expand(len(dataset), -1, -1))
    paired = [(model, ref) for model, ref in zip(rows, mean_rows, strict=True)
              if model["offset_error_px"] is not None and ref["offset_error_px"] is not None]
    matches = {name: summarize([pair[i] for pair in paired]) for i, name in enumerate(("model", "train_mean"))}
    save_json(output / f"{split}_predictions.json", rows)
    save_json(output / f"{split}_train_mean.json", mean_rows)
    if split == "test" and any(any(r["visible"]) for r in rows):
        # Cover at most five airports plus global error and geometry edge cases
        labeled = [i for i, row in enumerate(rows) if any(row["visible"])]
        representatives = {}
        for i in labeled:
            representatives.setdefault(rows[i]["airport"], i)
        def average(i):
            errors = [e for e in rows[i]["corner_error_px"] if e is not None]
            return sum(errors) / len(errors)
        chosen = list(representatives.values())[:5] + [min(labeled, key=average), max(labeled, key=average)]
        invalid = next((i for i in labeled if rows[i]["truth_alignment"] and not rows[i]["pred_alignment"]), None)
        if invalid is not None:
            chosen.append(invalid)
        chosen = list(dict.fromkeys(chosen))
        view = RunwayDataset(dataset.root, [dataset.rows[i] for i in chosen], dataset.size)
        draw_examples(view, [rows[i] for i in chosen], output)
    return {"model": scores, "train_mean": baseline, "matched_alignment": matches,
            "localization": {"model": localization_summary(rows), "train_mean": localization_summary(mean_rows)}}


def train(args, splits, root, device, provenance):
    selected = training_subset(splits["train"], args.train_limit, args.seed)
    train_set, val_set = (RunwayDataset(root, rows, args.image_size, args.cache_images)
                          for rows in (selected, splits["val"]))
    if not train_set.visible.any(0).all():
        raise ValueError("A corner channel is missing from the selected training rows")
    mean = train_set.normalized.sum(0) / train_set.visible.sum(0)[:, None]
    shuffle_rng = torch.Generator().manual_seed(args.seed)
    aug_rng = torch.Generator().manual_seed(args.seed + 1)
    batches = DataLoader(train_set, args.batch_size, shuffle=True, generator=shuffle_rng)
    val_batches = DataLoader(val_set, args.batch_size)
    model = RunwayKeypointViT(args.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.1)
    best, history = math.inf, []
    checkpoint = args.output / "best.pt"
    best_pred = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, count = 0, 0
        for batch in batches:
            images, points, visible = (t.to(device) for t in batch)
            if not args.no_augment:
                images, points, visible = augment(images, points, visible, aug_rng)
            n = int(visible.sum())
            if not n:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = keypoint_loss(model(images), points, visible)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * n
            count += n
        scheduler.step()
        val_pred = predict(model, val_batches, device)
        metrics, _ = evaluate(val_set, val_pred)
        score = metrics["airport_macro"]["corner_px"]["mean"]
        if score is None or not math.isfinite(score) or not count:
            raise ValueError("Training or validation scores are unavailable or nonfinite")
        record = {"epoch": epoch, "loss": loss_sum / count, "val_macro_corner_px": score,
                  "val_corner_px": metrics["corner_px"]["mean"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        if score < best:
            best, best_pred = score, val_pred
            staging = checkpoint.with_suffix(".tmp")
            torch.save({"format": FORMAT, "weights": model.state_dict(), "image_size": args.image_size,
                        "corner_order": list(CORNERS), "epoch": epoch, "train_mean": mean,
                        "seed": args.seed, "val_macro_corner_px": best, "provenance": provenance,
                        "train_airports": sorted({r["airport"] for r in selected}),
                        "train_ids": [[r["source_split"], r["row"]] for r in selected]}, staging)
            staging.replace(checkpoint)
        save_json(args.output / "history.json", history)
    final, saved = load_model(checkpoint, device)
    fresh = predict(final, val_batches, device)
    torch.testing.assert_close(fresh, best_pred, rtol=0, atol=0)
    return final, saved, val_set, fresh


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    manifest = args.manifest
    root = args.image_root or manifest.parent
    splits = expanded_splits(manifest, root)
    provenance = {"manifest_sha256": sha256(manifest)}
    results = {}
    if args.checkpoint:
        model, saved = load_model(args.checkpoint, device)
        # Disallow evaluating on an airport used to fit the supplied checkpoint
        trained = {a.strip().upper() for a in saved["train_airports"]}
        if trained & {row["airport"].strip().upper() for row in splits[args.eval_split]}:
            raise ValueError("Evaluation airport overlap with the checkpoint training cohort")
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        model, saved, val, val_pred = train(args, splits, root, device, provenance)
        results["val"] = export(val, "val", val_pred, saved["train_mean"], args.output)
    if args.checkpoint or args.eval_split == "test":
        subset = RunwayDataset(root, splits[args.eval_split], saved["image_size"], args.cache_images)
        pred = predict(model, DataLoader(subset, args.batch_size), device)
        results[args.eval_split] = export(subset, args.eval_split, pred, saved["train_mean"], args.output)
    report = {"format": FORMAT, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "provenance": provenance, "fit_provenance": saved["provenance"], "corner_order": CORNERS,
              "parameters": sum(p.numel() for p in model.parameters()), "torch_version": str(torch.__version__),
              "image_size": saved["image_size"], "best_epoch": saved["epoch"], "seed": saved["seed"],
              "selection": "minimum validation airport-macro mean corner distance; first epoch on ties",
              "counts": {s: len(rows) for s, rows in splits.items()}, "train_used": len(saved["train_ids"]),
              "airports": {s: sorted({r["airport"] for r in rows}) for s, rows in splits.items()},
              "fit_airports": saved["train_airports"], "train_mean_normalized": saved["train_mean"].tolist(),
              "alignment": "image-plane proxy only", "scores": results}
    save_json(args.output / "metrics.json", report)
    for split, scores in results.items():
        print(split, {name: scores[name]["airport_macro"]["corner_px"]["mean"]
                      for name in ("model", "train_mean")}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Train or score a full-frame runway keypoint ViT")
    parser.add_argument("--manifest", type=Path, required=True, help="Inline cohort manifest")
    parser.add_argument("--image-root", type=Path, help="Defaults to the manifest directory")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--checkpoint", "--eval-only", type=Path, help="Score saved weights without fitting")
    parser.add_argument("--eval-split", choices=("val", "test"), default="test")
    parser.add_argument("--train-limit", type=int, help="Seeded airport-balanced subset of training rows only")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-images", action="store_true", help="Predecode resized uint8 images into RAM")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()
    if (min(args.image_size, args.epochs, args.threads, args.batch_size) < 1 or args.image_size % PATCH
            or not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**63 - 1
            or (args.train_limit is not None and (args.train_limit < 1 or args.checkpoint))):
        parser.error(f"Use positive counts and learning rate, size divisible by {PATCH}, and train-limit only when fitting")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(args)


if __name__ == "__main__":
    main()
