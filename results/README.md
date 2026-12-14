# Saved evaluation summaries

- `cifar10.json`: the original three-epoch test metrics for ViT and CNN, including training and validation histories.
- `runway-all-frames.json`: all 192 images, including the two ViTs and the training-only mean baseline.
- `runway-matched.json`: audit recomputed from the saved native-coordinate predictions. It records each model's coverage and compares methods on the 186 frames with outputs from all of them. The airport-bootstrap intervals are descriptive for this frozen cohort.
- `runway-training.json`: training and validation history for the two custom ViT runs.
- `obstacles.json`: same-cohort detector AP, fixed-cutoff outcomes, and retrospective false-alarm budgets.
- `runway-comparison.png`: chart of `runway-matched.json`, with no source photos. Regenerate with `uv run --locked python plot_results.py --output /path/to/new.png`.

These are summaries of prior runs, not bundled models or datasets. The paired JSON retains source run paths as provenance; those files can be regenerated with the commands in [`REPRODUCE.md`](../REPRODUCE.md) rather than being part of this checkout.
