# This turns the saved runway benchmark scores into a small comparison chart.

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "training-mean": "Training mean",
    "ViT-256": "Custom ViT · 256 training images",
    "ViT-1024": "Custom ViT · 1,024 training images",
}


def main():
    parser = argparse.ArgumentParser(
        description="Plot the ViT runway benchmark"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "saved results"
            / "runway-all-frames.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Choose a new output path")

    report = json.loads(args.input.read_text(encoding="utf-8"))
    values = [
        report["paired_airport_macro_px"][key]
        for key in LABELS
    ]
    colors = ["#8c98a8", "#5f8cb5", "#145d9c"]

    fig, ax = plt.subplots(
        figsize=(10.2, 4.1),
        layout="constrained",
    )
    bars = ax.barh(
        list(LABELS.values()),
        values,
        color=colors,
        height=0.58,
        zorder=3,
    )

    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.12)
    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=6,
        fontsize=10,
        color="#243444",
    )
    ax.set_title(
        "Runway corner error on the same "
        f"{report['common_scored_images']} test images",
        loc="left",
        pad=14,
        weight="bold",
    )
    ax.set_xlabel(
        "Mean corner error in native pixels, "
        "airports weighted equally · lower is better"
    )
    ax.grid(axis="x", alpha=0.23, zorder=0)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.output,
        dpi=160,
        facecolor="white",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
