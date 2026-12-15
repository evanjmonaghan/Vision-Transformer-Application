# Vision Transformer Application · AeroViT

An applied computer-vision project by Evan Monaghan. I implemented the core of a Vision Transformer (ViT) in PyTorch, checked the attention against PyTorch's reference, and adapted the backbone to predict four runway corners. The project was developed with AI assistance.

![Runway corner error on the same 192 simulated test images](results/runway-comparison.png)

## 1. Implement and verify the transformer

A 320×320 RGB runway image becomes 256 nonoverlapping 20×20 patches. A shared linear layer maps each patch to a 64-dimensional token. The model adds a learned class token and position embeddings, then processes all 257 tokens through three encoder blocks. The runway head uses the 256 spatial tokens, not the class token. The model computes Q, K and V, scaled dot-product attention, and head recombination directly rather than calling PyTorch's `MultiheadAttention` in its forward pass.

- [`vit.py`](vit.py) contains patch extraction, embeddings, attention, and the encoder in input-to-output order.
- [`test_vit.py`](test_vit.py#L8-L23) copies the same attention weights into PyTorch's reference and checks agreement for one and four heads.

## 2. Adapt it to runway corners

A simulator view contains one labeled runway. The hybrid model in [`runway_vit.py`](runway_vit.py#L32-L48) combines spatial tokens from the handwritten ViT with a shallow convolution branch for local detail. A decoder produces an 80×80 heatmap for each of four ordered corners.

Both runway ViTs trained from scratch on LARD. The frozen split comprises 1,024 training images, 160 validation images, and 192 test images from 32, 10, and 12 distinct airports, respectively. The 256-image control uses eight images per training airport. The ViT checkpoints were selected on validation before test evaluation. Lower is better; errors average airports equally in native 1024×1024 pixels.

| Method | Corner error on all 192 | Valid geometry out of 192 |
|---|---:|---:|
| Training-mean corners | 72.92 px | 192 |
| Custom hybrid ViT, 256 train | 29.90 px | 184 |
| **Custom hybrid ViT, 1,024 train** | **12.17 px** | **190** |

The larger ViT run improved at all 12 test airports, but it also had more optimizer updates, so this comparison does not isolate the effect of more data. The training-mean baseline always predicts the same four corners; its valid geometry does not imply accurate localization. This experiment tests 2D corners in synthetic images, not aircraft pose or landing safety. See [per-airport scores](results/runway-all-frames.json).

## Run it

For Linux/WSL x86-64 with Python 3.11 and `uv`:

```bash
uv sync --locked
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python -m pytest -q
uv run --locked python demo.py
```

The tests and synthetic demo require no datasets or model weights. The demo prints patch and token shapes, attention parity, and the runway heatmap shape; it is a smoke test, not a trained prediction. Follow [`REPRODUCE.md`](REPRODUCE.md) for data-backed training, artifacts, and source credits. Datasets, checkpoints, and raw footage are not included.
