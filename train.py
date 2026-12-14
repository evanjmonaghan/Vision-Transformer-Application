import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from cnn import small_cnn
from vit import VisionTransformer


def make_model(name):
    return VisionTransformer() if name == "vit" else small_cnn()


def cifar_loaders(root, seed, batch_size, download):
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    clean = transforms.Compose([transforms.ToTensor(), normalize])
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    training = datasets.CIFAR10(root, train=True, transform=augment, download=download)
    validation = datasets.CIFAR10(root, train=True, transform=clean)
    test = datasets.CIFAR10(root, train=False, transform=clean)
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(seed)).tolist()
    train_loader = DataLoader(
        Subset(training, order[5000:]), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return train_loader, DataLoader(Subset(validation, order[:5000]), batch_size=batch_size), DataLoader(test, batch_size=batch_size)


# Accumulate metrics by example so the short final batch is weighted correctly
def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_total, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            count += labels.numel()
            loss_total += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return {"loss": loss_total / count, "accuracy": correct / count}


def overfit_check(device, seed):
    torch.manual_seed(seed)
    model = VisionTransformer().to(device)
    images = torch.randn(8, 3, 32, 32)
    loader = DataLoader(TensorDataset(images, torch.arange(8)), batch_size=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = run_epoch(model, loader, device)
    for _ in range(60):
        run_epoch(model, loader, device, optimizer)
    end = run_epoch(model, loader, device)
    print(json.dumps({"before": start, "after": end}))
    return end["accuracy"] == 1 and end["loss"] < 0.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["vit", "cnn"], default="vit")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overfit-check", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        return 1
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.overfit_check:
        return 0 if overfit_check(device, args.seed) else 1

    train, validation, test = cifar_loaders(args.data, args.seed, args.batch_size, args.download)
    model = make_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    run = args.output / f"{args.model}-seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "best.pt"
    history = []
    best_accuracy = -1.0

    # Choose the checkpoint by validation accuracy and only then measure test accuracy
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train, device, optimizer)
        val_metrics = run_epoch(model, validation, device)
        record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save({"model": args.model, "weights": model.state_dict(), "epoch": epoch}, checkpoint)

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["weights"])
    report = {
        "config": vars(args) | {"output": str(args.output)},
        "torch": str(torch.__version__),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "selected_epoch": saved["epoch"],
        "history": history,
        "test": run_epoch(model, test, device),
    }
    (run / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["test"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
