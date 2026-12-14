# Vision Transformer Application · AeroViT

An applied computer-vision project by Evan Monaghan. I used this project to learn how a Vision Transformer works by implementing its core components in PyTorch, checking them against a reference, and adapting the backbone to predict runway corners. A separate airport-obstacle benchmark explores what changes when a scene can contain multiple objects of unknown classes. The project was developed with AI assistance; the pretrained models are external references, not my implementations.

![Runway corner error on the same 186 simulated test images](results/runway-comparison.png)

## 1. Implement and verify the transformer

A 32×32 RGB image becomes 64 nonoverlapping 4×4 patches, each with 48 values. A shared linear layer maps each patch to a 128-dimensional token. The model adds a learned class token and position embeddings, processes 65 tokens through four encoder blocks, and reads out 10 class logits from the class token. The model computes Q, K and V, scaled dot-product attention, and head recombination directly rather than calling PyTorch's `MultiheadAttention` in its forward pass.

- [`patch_extraction.py`](patch_extraction.py) and [`patch_embedding.py`](patch_embedding.py): turn pixels into tokens.
- [`vit.py`](vit.py#L20-L35): read the self-attention forward pass first; [`test_vit.py`](test_vit.py#L8-L23) copies the same weights into PyTorch's reference and checks agreement for one and four heads.
- [`train.py`](train.py) and [`results/cifar10.json`](results/cifar10.json): after three epochs, the ViT scored **53.07%** on the 10,000-image CIFAR-10 test split; the smaller CNN scored **49.78%**. This demonstrates learning in one run, not a parameter-matched architecture comparison.

## 2. Adapt it to runway corners

A simulator view contains one labeled runway. The hybrid model in [`runway_vit_improve.py`](runway_vit_improve.py#L28-L44) combines spatial tokens from the handwritten ViT with a shallow convolution branch for local detail. A decoder produces an 80×80 heatmap for each of four ordered corners. As a diagnostic, the earlier model often misplaced the entire runway rather than just drawing the wrong shape.

The frozen split comprises 1,024 training images, 160 validation images, and 192 test images from 32, 10, and 12 distinct airports, respectively. The 256-image control uses eight images per training airport. The ViT checkpoints were selected on validation before test evaluation. Lower is better; errors average airports equally in native 1024×1024 pixels.

| Method | Corner error on all 192 | Corner error on the same 186 | Valid geometry out of 192 |
|---|---:|---:|---:|
| Training-mean corners | 72.92 px | 73.58 px | 192 |
| Custom hybrid ViT, 256 train | 29.90 px | 29.19 px | 184 |
| Spatial CNN, 1,024 train | 18.42 px | 18.42 px | 186 |
| **Custom hybrid ViT, 1,024 train** | **12.17 px** | **11.97 px** | **190** |
| External DEEL YOLO11 pose | No prediction on 6 frames | 1.91 px | 186 |

The larger ViT run improved at all 12 test airports relative to its smaller counterpart, but it also had more optimizer updates. It did not match YOLO's accuracy on the frames where both predicted. The checkpoints differ in training data, model, and input resolution; prior publisher validation exposure is not established. This experiment tests 2D corners in synthetic images, not aircraft pose or landing safety. See the [saved matched audit](results/runway-matched.json).

## 3. Detect and classify obstacles in real images

This is a separate detector benchmark on 254 hand-labeled Aero-MOVE/NASA forward-camera frames (263 objects). A match must have the correct class and IoU ≥ 0.50. No obstacle result below comes from the custom ViT.

| Model | AP50 | Matches at confidence ≥ 0.25 | Empty-label frames flagged (of 181) |
|---|---:|---:|---:|
| COCO SSDLite | 1.06% | 5 | 22 |
| COCO SSDLite + crops | 7.65% | 26 | 78 |
| SSDLite adapted on 2,466 automatically labeled frames | 4.94% | 22 | 6 |
| External COCO Faster R-CNN | **51.82%** | **168** | 73 |

At the original cutoff, Faster R-CNN matched 29 of 41 people; the adapted SSDLite matched none. At a retrospective ceiling of 22 empty-label frames flagged, Faster R-CNN matched 119 objects and the adapted SSDLite matched 36. These thresholds were measured on the same test set, not validated for new footage. An empty label file does not certify that a scene was obstacle-free. See [`obstacle_detection.py`](obstacle_detection.py) and the [saved detector metrics](results/obstacles.json).

## Run it

For Linux/WSL x86-64 with Python 3.11 and `uv`:

```bash
uv sync --locked
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python -m pytest -q
uv run --locked python demo.py
```

The tests and synthetic demo require no datasets or model weights. The demo prints patch and token shapes, attention parity, and the runway heatmap shape; it is a smoke test, not a trained prediction. Follow [`REPRODUCE.md`](REPRODUCE.md) for data-backed training, artifacts, and source credits. Datasets, checkpoints, and raw footage are not included.
