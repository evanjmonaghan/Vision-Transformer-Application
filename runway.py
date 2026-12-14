import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from vit import ViTBackbone


# Preserve the full frame and keep labels in the original normalized coordinates
class RunwayDataset(Dataset):
    def __init__(self, root, rows, image_size=224):
        self.root, self.rows = root, rows
        self.image_size = image_size

    def __len__(self):
        return len(self.rows)

    def image(self, index):
        with Image.open(self.root / self.rows[index]["image"]) as image:
            return image.convert("RGB")

    def __getitem__(self, index):
        image = self.image(index).resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return TF.to_tensor(image), torch.tensor(self.rows[index]["box"], dtype=torch.float32)


# Predict ordered box corners from the class token
class RunwayDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ViTBackbone(224, 14, 192, 6, 6, 768)
        self.head = nn.Linear(192, 4)

    def forward(self, images):
        tokens = self.backbone(images)
        if tokens is None:
            return None
        points = self.head(tokens[:, 0]).sigmoid().reshape(-1, 2, 2)
        return torch.cat((points.amin(1), points.amax(1)), dim=1)


def paired_iou(pred, target):
    overlap = (torch.minimum(pred[:, 2:], target[:, 2:]) -
               torch.maximum(pred[:, :2], target[:, :2])).clamp_min(0).prod(1)
    area = (pred[:, 2:] - pred[:, :2]).prod(1) + (target[:, 2:] - target[:, :2]).prod(1)
    return overlap / (area - overlap).clamp_min(1e-8)


# Keep a spatial grid instead of pooling the whole approach into one token
class SpatialRunwayDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 8, 1), nn.AdaptiveAvgPool2d((28, 28)), nn.Flatten(),
        )
        self.head = nn.Linear(8 * 28 * 28, 4)

    def forward(self, images):
        points = self.head(self.features(images)).sigmoid().reshape(-1, 2, 2)
        return torch.cat((points.amin(1), points.amax(1)), dim=1)


def scores(ious):
    return {"mean_iou": ious.mean().item(), "iou_at_least_0_5": (ious >= 0.5).float().mean().item()}


@torch.no_grad()
def predict(model, loader):
    model.eval()
    predictions, labels = [], []
    for images, boxes in loader:
        predictions.append(model(images))
        labels.append(boxes)
    return torch.cat(predictions), torch.cat(labels)


# Draw labels in green and predictions in red on the original frames
def save_examples(dataset, boxes, output):
    for index in range(min(8, len(dataset))):
        image = dataset.image(index)
        draw = ImageDraw.Draw(image)
        scale = [image.width, image.height] * 2
        for box, color in ((dataset.rows[index]["box"], "lime"), (boxes[index].tolist(), "red")):
            draw.rectangle([v * s for v, s in zip(box, scale)], outline=color, width=4)
        image.save(output / f"test-{index:02d}.jpg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/lard-pilot/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/runway-pilot"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--model", choices=("vit", "spatial"), default="vit")
    args = parser.parse_args()
    splits = json.loads(args.manifest.read_text(encoding="utf-8"))
    airports = {key: {row["airport"] for row in splits[key]} for key in ("train", "val", "test")}
    if args.epochs < 1 or any(not group for group in airports.values()):
        return 1
    if sum(map(len, airports.values())) != len(set.union(*airports.values())):
        return 1
    torch.manual_seed(42)
    torch.set_num_threads(4)
    image_size = 448 if args.model == "spatial" else 224
    datasets = {key: RunwayDataset(args.manifest.parent, splits[key], image_size) for key in airports}
    loaders = {key: DataLoader(ds, batch_size=8, shuffle=key == "train") for key, ds in datasets.items()}
    model = SpatialRunwayDetector() if args.model == "spatial" else RunwayDetector()
    train_mean = torch.tensor([row["box"] for row in splits["train"]]).mean(0)
    # Start with the training-only average box rather than a random box
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(train_mean.clamp(1e-4, 1 - 1e-4).logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "best.pt"
    best, history = -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, boxes in loaders["train"]:
            pred = model(images)
            loss = nn.functional.l1_loss(pred, boxes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        pred, labels = predict(model, loaders["val"])
        record = {"epoch": epoch, "train_loss": total / len(datasets["train"]), **scores(paired_iou(pred, labels))}
        history.append(record)
        print(record, flush=True)
        if record["mean_iou"] > best:
            best = record["mean_iou"]
            torch.save({"weights": model.state_dict(), "epoch": epoch, "model": args.model}, checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["weights"])
    pred, labels = predict(model, loaders["test"])
    mean_box = train_mean.expand_as(labels)
    report = {
        "dataset": "DEEL-AI/LARD_V2", "source": splits["train"][0].get("config", "arcgis"),
        "seed": 42, "epochs": args.epochs,
        "learning_rate": 0.0001, "loss": "L1", "head_initialization": "training mean box",
        "model": args.model, "image_size": image_size,
        "counts": {key: len(ds) for key, ds in datasets.items()},
        "airports": {key: sorted(group) for key, group in airports.items()},
        "best_epoch": saved["epoch"], "history": history,
        "test": scores(paired_iou(pred, labels)),
        "mean_box_baseline": scores(paired_iou(mean_box, labels)),
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_examples(datasets["test"], pred, args.output)
    print(report["test"], report["mean_box_baseline"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
