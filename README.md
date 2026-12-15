<!-- Shows what I built, how I checked it, and what I found -->

# Vision Transformer Application

I started this project to understand how a Vision Transformer works by implementing its core in PyTorch, later adapting it to locate a runway in simulated approach images from the LARD V2 ArcGIS dataset. I also ran a separate experiment on obstacle detection(vehicles, aircraft, persons) in real airport footage. Some AI assistance was used to develop parts of the project and putting together this repo.

![Runway corner error on the same 192 simulated test images](saved%20results/runway-comparison.png)

## 1. vit.py

I wanted to see what happens between the image going in and the tokens coming out. This backbone script cuts an image into patches, turns each patch into a vector, and adds position information so the model knows where each patch came from, following the classic design of a visual transformer. The attention code computes the queries, keys and values directly rather than calling PyTorch’s layer. The end goal of this script was to have a working ViT that I could then use to apply to real-world scenarios, like runway safety. 

- [`vit.py`](vit.py) contains patch extraction, embeddings, attention, and the encoder in input-to-output order.
- [`tests/test_vit.py`](tests/test_vit.py#L10-L25) copies the same attention weights into PyTorch's reference and checks agreement for one and four heads.

## 2. Adapting the backbone to runway - runway_vit.py

Defining a runway as the rectangle strip of land targeted for aviation landings, the goal is for the model to learn where the runway is geographically given a simulated approach image, an output of 4 points on the input image, one for each corner of the runway rectangle. I used the ViT’s patch tokens for a coarse view of the scene with a small convolution branch to keep detail. The model combines the two and predicts four heatmaps, one for each runway corner. 
4
Both runway ViTs trained from scratch on LARD. The frozen split comprises 1,024 training images, 160 validation images, and 192 test images from 32, 10, and 12 distinct airports, respectively. The 256-image control uses eight images per training airport. The ViT checkpoints were selected on validation before test evaluation. Lower is better; errors average airports equally in native 1024×1024 pixels.

| Method | Corner error on all 192 | Valid geometry out of 192 |
|---|---:|---:|
| Training-mean corners | 72.92 px | 192 |
| Custom hybrid ViT, 256 train | 29.90 px | 184 |
| **Custom hybrid ViT, 1,024 train** | **12.17 px** | **190** |

The larger ViT run improved at all 12 test airports, but it also had more optimizer updates, so this comparison does not isolate the effect of more data. The training-mean baseline always predicts the same four corners; its valid geometry does not imply accurate localization. This experiment tests 2D corners in synthetic images, not aircraft pose or landing safety. See [per-airport scores](saved%20results/runway-all-frames.json).

## Run it

For Linux/WSL x86-64 with Python 3.11 and `uv`, run from the repository root:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip sync --python .venv/bin/python --require-hashes setup/requirements.txt
uv pip install --python .venv/bin/python --no-deps --require-hashes -r setup/torch-cpu.txt
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests
```

The tests require no datasets or model weights. The [scripts](scripts/) rebuild the dataset, compare the predictions, and generate the chart. Follow [`REPRODUCE.md`](REPRODUCE.md) to rerun the experiment, or browse the [saved results](saved%20results/README.md) without installing anything. Datasets and checkpoints are not included.
