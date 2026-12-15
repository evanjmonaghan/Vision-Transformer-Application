<!-- Explains the saved scores, training histories and chart -->

# Saved evaluation summaries

- `runway-all-frames.json`: results for both ViTs and the training-only mean baseline on all 192 test images. The airport-bootstrap intervals are descriptive for this frozen cohort.
- `runway-training.json`: training and validation history for the two custom ViT runs.
- `runway-comparison.png`: chart based on `runway-all-frames.json`. To regenerate it, activate the environment and run `python -m scripts.plot_runway_comparison --output /path/to/new.png` from the repository root.

These are summaries of prior runs, not bundled models or datasets. The paired JSON retains source run paths as provenance; those files can be regenerated with the commands in [`REPRODUCE.md`](../REPRODUCE.md) rather than being part of this checkout.
