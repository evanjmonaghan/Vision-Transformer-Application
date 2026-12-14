# Reproduce the experiments

Run from the repository root on Linux/WSL x86-64 with Python 3.11. Install the pinned CPU environment with `uv sync --locked`. The synthetic demo and test suite are offline. Commands below rebuild datasets and model checkpoints rather than redistributing them. Use fresh output directories. The reported runs used PyTorch 2.15.0+cpu with fixed seed 42 where training is involved.

## CIFAR-10 classification

```bash
uv run --locked python train.py --model vit --epochs 3 --download
uv run --locked python train.py --model cnn --epochs 3
```

The ViT and the smaller CNN use the same seeded 45,000/5,000 training/validation partition and the official 10,000-image test split. `train.py` chooses the checkpoint by validation accuracy. Outputs: `runs/vit-seed42/` and `runs/cnn-seed42/`.

## Runway corners

```bash
uv run --locked python lard_scale_data.py build
uv run --locked python lard_scale_data.py verify
manifest=data/lard-geometry-scale/manifest.json
for n in 256 1024; do
  uv run --locked python runway_vit_improve.py --manifest "$manifest" --train-limit "$n" \
    --image-size 320 --epochs 24 --batch-size 12 --threads 4 --cache-images \
    --eval-split val --output "runs/vit-$n"
  uv run --locked python runway_vit_improve.py --manifest "$manifest" \
    --eval-only "runs/vit-$n/best.pt" --batch-size 12 --threads 3 --cache-images \
    --eval-split test --output "runs/vit-$n-test"
done
uv run --locked python runway_scale_references.py cnn --output runs/runway-references
```

The pinned ArcGIS dataset build retrieves 1,376 JPEGs (roughly 400 MB), checks original object hashes and labels, and verifies the airport-disjoint splits. The manifest used for the saved results hashes to `15dd0b9e32cc384ce8f631c029da3add3ed30e5e1cce3510427a1f298bb473e6`. The custom runs use 24 epochs, not equal numbers of optimization steps. The CNN uses a different head and a 12-epoch schedule.

To rerun the external reference, obtain the leave-ArcGIS-out pose checkpoint `LOO_LARD_01_ArcGIS_poseN_s1024_AdamW_p15_batch64_best.pt` from the [pinned publisher repository](https://github.com/deel-ai-papers/Yolo_models_LARD_V2/tree/637d0543cd2c31b49273408b61c3ac833362dc16). Place it under `data/lard-yolo-weights/`. The runner checks SHA-256 `017c2f270fae63c8f97c7fd0152db21b5f924f991a733b40d5849469addd3047` and uses a weights-only allowlist. Use the documented Ultralytics dependency separately from the base environment:

```bash
uv run --locked --with 'ultralytics==8.4.63' python runway_scale_references.py yolo --output runs/runway-references
uv run --locked python runway_scale_references.py compare --output runs/runway-references
uv run --locked python runway_scale_paired.py --manifest "$manifest" --split test \
  --model ViT-1024 runs/vit-1024-test/test_predictions.json \
  --model ViT-256 runs/vit-256-test/test_predictions.json \
  --model CNN runs/runway-references/spatial_cnn/test-frames.jsonl \
  --model DEEL-YOLO11 runs/runway-references/yolo_pose/test-frames.jsonl \
  --model training-mean runs/vit-1024-test/test_train_mean.json \
  --output runs/paired-runway.json
uv run --locked python plot_results.py --input runs/paired-runway.json --output runs/paired-runway.png
```

For this comparison, missing YOLO detections are counted in coverage, not scored as zero error. The pixel metric compares all methods only where all emitted coordinates. Data-backed inference recreates overlays in the output folders.

## Airport obstacle detection and classification

```bash
uv run --locked python obstacle_detection.py
uv run --locked python obstacle_tiles.py
uv run --locked python aeroconf_train.py --epochs 3 --workers 8 --threads 2
uv run --locked python obstacle_compare.py --threads 3
uv run --locked python obstacle_compare.py \
  --compare runs/aerovit-obstacles runs/aerovit-obstacles-tiles \
            runs/aerovit-obstacles-finetuned runs/aerovit-obstacles-fasterrcnn \
  --output runs/paired-obstacles.json
uv run --locked --with 'pycocotools==2.0.10' python aeroconf_train_verify.py --output runs/aerovit-obstacles-finetuned
```

These runs download the pinned Aero-MOVE test and training material and torchvision COCO weights as needed. The 2,466 training frames are automatically labeled. A video-disjoint validation subset within those training frames was used to select three epochs, followed by a refit on all 2,466. The 254 hand-labeled test frames are from different source videos; eight test airports also appear in training. For qualitative examples, open each run's `annotated_examples.jpg`. The Faster R-CNN CPU run is substantially slower than the smaller detector and caches frame predictions for resumption.

## Sources and reuse

- [Vision Transformer paper (Dosovitskiy et al.)](https://arxiv.org/abs/2010.11929) and [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- [LARD V2 ArcGIS, pinned revision](https://huggingface.co/datasets/DEEL-AI/LARD_V2/tree/6c5a3818f491395f2b055d6d491d264574a280a1) and [DEEL YOLO references](https://github.com/deel-ai-papers/Yolo_models_LARD_V2). Check the respective terms before reuse.
- [Aero-MOVE NASA_Labeled_AEROCONF, pinned revision](https://huggingface.co/datasets/Aero-MOVE/NASA_Labeled_AEROCONF/tree/e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba): source frames from NASA Airborne Science Program; annotations from Aero-MOVE / Politecnico di Milano, dataset card CC BY-NC 4.0.
- [torchvision SSDLite320](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) and [torchvision Faster R-CNN ResNet-50 FPN v2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) supply the external COCO weights.

This is a learning and evaluation project, not a system for operational flight, collision avoidance, or runway-incursion decisions.
