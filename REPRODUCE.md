<!-- Shows how to rerun the runway experiment -->

# Reproduce the runway experiment

## Setup

Run from the repository root on Linux/WSL x86-64 with `uv`:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip sync --python .venv/bin/python --require-hashes setup/requirements.txt
uv pip install --python .venv/bin/python --no-deps --require-hashes -r setup/torch-cpu.txt
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests
```

The tests don’t need datasets or model weights. Commands below rebuild the dataset and model checkpoints rather than redistributing them. Use fresh output directories. The reported runs used PyTorch 2.15.0+cpu and training seed 42.

## Runway corners

```bash
python -m scripts.lard_scale_data build
python -m scripts.lard_scale_data verify
manifest=data/lard-geometry-scale/manifest.json
for n in 256 1024; do
  python runway_vit.py --manifest "$manifest" --train-limit "$n" \
    --image-size 320 --epochs 24 --batch-size 12 --threads 4 --cache-images \
    --eval-split val --output "runs/vit-$n"
  python runway_vit.py --manifest "$manifest" \
    --eval-only "runs/vit-$n/best.pt" --batch-size 12 --threads 3 --cache-images \
    --eval-split test --output "runs/vit-$n-test"
done
```

The pinned ArcGIS build retrieves 1,376 original JPEGs (roughly 400 MB). It selects single-annotation images with four valid corners, retains the original airport assignments, and excludes airports from the exploratory pilot from the final test split. `verify` works offline: it checks the exact manifest SHA-256 (`15dd0b9e32cc384ce8f631c029da3add3ed30e5e1cce3510427a1f298bb473e6`), image bytes and decoded pixels, and airport/scenario separation. If you already have that manifest and its images, skip `build`.

Both models train for 24 epochs, so the larger run sees more optimizer updates. To recompute the comparison using all 192 test frames, score the two fitted models and compare them to the fixed average corners from the full training split:

```bash
python -m scripts.runway_scale_paired --manifest "$manifest" --split test \
  --model ViT-1024 runs/vit-1024-test/test_predictions.json \
  --model ViT-256 runs/vit-256-test/test_predictions.json \
  --model training-mean runs/vit-1024-test/test_train_mean.json \
  --output runs/paired-runway.json
python -m scripts.plot_runway_comparison --input runs/paired-runway.json --output runs/paired-runway.png
```

The metric averages corner distances in native pixels, giving each test airport equal weight. Each test output directory contains `test-overview.png` with ground-truth and predicted corners, including best and worst examples.

## Obstacle experiment

`obstacle_detection.py` contains a single-frame Faster R-CNN reference and the AP50 scorer for saved detections:

```bash
python obstacle_detection.py --image /path/to/nasa-frame.jpg
python obstacle_detection.py --predictions /path/to/frames.jsonl
```

The first command uses the torchvision COCO weights (downloaded if not cached). The second expects one record per frame with `frame_id`, `ground_truth`, and `predictions`; boxes are native-pixel `[x1, y1, x2, y2]`, labels are `aircraft`, `person`, or `ground_vehicle`, and predictions include `score`. The adapted SSDLite checkpoint, its training pipeline, and the full per-frame exports are not part of this checkout. The README reports results from the original saved runs, not from the single-frame command.

## Sources and reuse

- [Vision Transformer paper (Dosovitskiy et al.)](https://arxiv.org/abs/2010.11929).
- [LARD V2 ArcGIS, pinned revision](https://huggingface.co/datasets/DEEL-AI/LARD_V2/tree/6c5a3818f491395f2b055d6d491d264574a280a1). Check the dataset terms before reuse.

This is a learning and evaluation project, not a system for operational flight, collision avoidance, or runway-incursion decisions.
