# Reproduce the runway experiment

Run from the repository root on Linux/WSL x86-64 with Python 3.11. Install the pinned CPU environment with `uv sync --locked`. The synthetic demo and test suite are offline. Commands below rebuild datasets and model checkpoints rather than redistributing them. Use fresh output directories. The reported runs used PyTorch 2.15.0+cpu with fixed seed 42 where training is involved.

## Runway corners

```bash
uv run --locked python lard_scale_data.py build
uv run --locked python lard_scale_data.py verify
manifest=data/lard-geometry-scale/manifest.json
for n in 256 1024; do
  uv run --locked python runway_vit.py --manifest "$manifest" --train-limit "$n" \
    --image-size 320 --epochs 24 --batch-size 12 --threads 4 --cache-images \
    --eval-split val --output "runs/vit-$n"
  uv run --locked python runway_vit.py --manifest "$manifest" \
    --eval-only "runs/vit-$n/best.pt" --batch-size 12 --threads 3 --cache-images \
    --eval-split test --output "runs/vit-$n-test"
done
```

The pinned ArcGIS build retrieves 1,376 original JPEGs (roughly 400 MB). It selects single-annotation images with four valid corners, retains the original airport assignments, and excludes airports from the exploratory pilot from the final test split. `verify` works offline: it checks the exact manifest SHA-256 (`15dd0b9e32cc384ce8f631c029da3add3ed30e5e1cce3510427a1f298bb473e6`), image bytes and decoded pixels, and airport/scenario separation. If you already have that manifest and its images, skip `build`.

Both models train for 24 epochs, so the larger run sees more optimizer updates. To recompute the comparison using all 192 test frames, score the two fitted models and compare them to the fixed average corners from the full training split:

```bash
uv run --locked python runway_scale_paired.py --manifest "$manifest" --split test \
  --model ViT-1024 runs/vit-1024-test/test_predictions.json \
  --model ViT-256 runs/vit-256-test/test_predictions.json \
  --model training-mean runs/vit-1024-test/test_train_mean.json \
  --output runs/paired-runway.json
uv run --locked python plot_results.py --input runs/paired-runway.json --output runs/paired-runway.png
```

The metric averages corner distances in native pixels, giving each test airport equal weight. Each test output directory contains `test-overview.png` with ground-truth and predicted corners, including best and worst examples.

## Sources and reuse

- [Vision Transformer paper (Dosovitskiy et al.)](https://arxiv.org/abs/2010.11929).
- [LARD V2 ArcGIS, pinned revision](https://huggingface.co/datasets/DEEL-AI/LARD_V2/tree/6c5a3818f491395f2b055d6d491d264574a280a1). Check the dataset terms before reuse.

This is a learning and evaluation project, not a system for operational flight, collision avoidance, or runway-incursion decisions.
