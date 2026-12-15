<!-- Shows what I built, how I checked it, and what I found -->

# Vision Transformer Application

I started this project to understand how a Vision Transformer works by implementing its core in PyTorch, later adapting it to locate a runway in simulated approach images from the LARD V2 ArcGIS dataset. I also ran a separate experiment on obstacle detection(vehicles, aircraft, persons) in real airport footage. Some AI assistance was used to develop parts of the project and putting together this repo.

## 1. vit.py

I wanted to see what happens between the image going in and the tokens coming out. This backbone script cuts an image into patches, turns each patch into a vector, and adds position information so the model knows where each patch came from, following the classic design of a visual transformer. The attention code computes the queries, keys and values directly rather than calling PyTorch’s layer. The end goal of this script was to have a working ViT that I could then use to apply to real-world scenarios, like runway safety. 

- [`vit.py`](vit.py) contains patch extraction, embeddings, attention, and the encoder in input-to-output order.
- [`tests/test_vit.py`](tests/test_vit.py#L10-L25) copies the same attention weights into PyTorch's reference and checks agreement for one and four heads.

## 2. Adapting the backbone to runway - runway_vit.py

Defining a runway as the rectangle strip of land targeted for aviation landings, the goal is for the model to learn where the runway is geographically given a simulated approach image, an output of 4 points on the input image, one for each corner of the runway rectangle. I used the ViT’s patch tokens for a coarse view of the scene with a small convolution branch to keep detail. The model combines the two and predicts four heatmaps, one for each runway corner. 

![Labeled and predicted corners for two test frames: a close fit at LTBJ and a large localization miss at LFRS](saved%20results/runway-corner-examples.png)

These are two test predictions from the same model. At LTBJ, the predicted corners are almost on top of the labels. At LFRS, the model predicts a four-corner shape, but its center is about 287 px to the right and 80 px above the labeled runway. The figure plots the original corner coordinates without the background imagery. See the source frames for [LTBJ][ltbj] and [LFRS][lfrs].

## 3. A separate obstacle experiment

The runway model predicts four corners for one runway. Obstacles are a different problem: there can be zero, one, or several objects, and a detector has to find and classify each one. I tested pretrained detectors on real airport footage for this part. I didn’t use the ViT backbone for it, and the detector code isn’t included in this checkout.

## Results

I trained both runway models from scratch on LARD V2 ArcGIS and chose their checkpoints on validation. The test set has 192 images from 12 airports that were not used for training or validation. The metric averages corner distance in the original images’ pixels and gives each airport equal weight.

| Method | Mean corner error on all 192 frames |
|---|---:|
| Fixed training-mean corners | 72.92 px |
| Hybrid ViT, 256 training images | 29.90 px |
| Hybrid ViT, 1,024 training images | 12.17 px |

The larger run improved at all 12 test airports, but it also got more optimizer updates. This comparison doesn’t separate the effect of more images from the effect of more training steps.

I also compared the larger run with DEEL’s published YOLO11 pose model. On the same 186 frames where both models returned predictions, the ViT averaged **11.97 px** and YOLO11 averaged **1.91 px**. YOLO11 didn’t return a prediction on the other six frames. The training setups were different, and I haven’t established whether the published checkpoint had previously seen any of those frames. I use it as a reference for how much room my model had to improve, not as a controlled architecture comparison. See the [matched comparison][matched].

On 254 hand-labeled frames in the separate obstacle experiment, pretrained Faster R-CNN reached **51.82% AP50** and the adapted SSDLite reached **4.94% AP50**. Those scores are from the detectors, not the ViT. See the [earlier obstacle results][obstacles].

The runway results measure 2D corner localization in simulated images, not aircraft pose or landing safety. See the [per-airport scores](saved%20results/runway-all-frames.json) and [reproduction instructions](REPRODUCE.md).

[ltbj]: https://huggingface.co/datasets/DEEL-AI/LARD_V2/blob/6c5a3818f491395f2b055d6d491d264574a280a1/images/arcgis/LTBJ/LTBJ-16L-34R-16R-34L__10-smpl__10h39_057_ArcGIS.jpg
[lfrs]: https://huggingface.co/datasets/DEEL-AI/LARD_V2/blob/6c5a3818f491395f2b055d6d491d264574a280a1/images/arcgis/LFRS/LFRS-21-03__10-smpl__10h40_39_ArcGIS.jpg
[matched]: https://github.com/evanjmonaghan/Vision-Transformer-Application/blob/2564b4cdaf18d9a391a0e38710c5892e52198a81/results/runway-matched.json
[obstacles]: https://github.com/evanjmonaghan/Vision-Transformer-Application/blob/2564b4cdaf18d9a391a0e38710c5892e52198a81/results/obstacles.json
