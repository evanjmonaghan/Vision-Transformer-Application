<!-- Shows what I built, how I checked it, and what I found -->

# Vision Transformer Application

I started this project to understand how a Vision Transformer works by implementing its core in PyTorch, later adapting it to locate a runway in simulated approach images from the LARD V2 ArcGIS dataset, and then finally running a separate experiment on obstacle detection(vehicles, aircraft, persons) on real airport footage. Some AI assistance was used to develop parts of the project and putting together this repo.

## 1. vit.py

This backbone script cuts an image into patches, turns each patch into a vector, and adds position information so the model knows where each patch came from, following the classic design of a visual transformer. The attention code computes the queries, keys and values directly instead of calling PyTorch’s layer. There is no optimal reasoning behind this decision beyond learning. The end goal of this script was to have a working ViT that I can apply to real-world scenarios, like runway safety. 

- [`vit.py`](vit.py) contains patch extraction, embeddings, attention, and the encoder in input-to-output order.
- [`tests/test_vit.py`](tests/test_vit.py#L10-L25) copies the same attention weights into PyTorch's reference and checks agreement for one and four heads.

## 2. Adapting the backbone to runway - runway_vit.py

Defining a runway as the rectangle strip of land targeted for aviation landings, the goal is for the model to learn where the runway is geographically given a simulated approach image through 4 output points on the input image, one for each corner of the runway rectangle. I used the ViT’s patch tokens for a coarse view of the scene with a small convolution branch to keep detail. The model combines the two and predicts four heatmaps, one for each runway corner. 

![Two simulator frames side by side, with cyan labeled corners and dashed orange predictions](saved%20results/runway-frame-comparison.jpg)

Left ([LTBJ][ltbj]): the prediction overlaps the labeled runway with **1.66 px** mean corner error. Right ([LFRS][lfrs]): the predicted center is about **287 px right and 80 px above** the labeled runway, for a **297.84 px** mean corner error. Cyan is the label; dashed orange is the outputted prediction. Both images are test frames from the larger run. The frames are cropped at different zoom levels; errors use the original image pixels. Source: DEEL-AI LARD V2, Esri ArcGIS imagery. The crops and overlays were added for this comparison.

## 3. A separate obstacle experiment

In this obstacle experiment, there can be zero, one, or several objects. I tested pretrained Faster R-CNN and an adapted SSDLite on NASA forward-camera frames labeled for aircraft, people, and ground vehicles. Both of these models are convolutional and do not use the ViT. [`obstacle_detection.py`](obstacle_detection.py): map the pretrained detector’s classes and boxes: a match needs both the right class and at least 50% overlap by intersection over union. The script can run Faster R-CNN on one frame or score saved predictions from either model.

![A person and an aircraft in two views of the same NASA camera frame. Faster R-CNN matches both on the left; SSDLite draws only a smaller aircraft box on the right.](saved%20results/obstacle-frame-comparison.jpg)

Left: Faster R-CNN matched both obstacles. Right: adapted SSDLite missed the person obstacle, and its aircraft obstacle box reached **0.46 IoU**, below **0.50** needed for a match. Cyan boxes are labels, orange boxes are the outputted predictions.

Image: [NASA Airborne Science Program footage][nasa-frame]. Labels: Luca D’Addazio, Lorenzo Ursi, José Joaquín Mendoza Lopetegui, Andrea Pretti, Lorenzo Desiderato, and Mara Tanelli (Politecnico di Milano), [Aero-MOVE NASA_Labeled_AEROCONF][aeromove], [CC BY-NC 4.0][cc-by-nc]. Frame `3730_0_s0_00001`; cropped, resized, and overlaid for this noncommercial comparison.

## Results

The runway models were both trained from scratch on LARD V2 ArcGIS and their checkpoints were chosen on validation. The test set has 192 images from 12 unique airports that were not used for training.

| Method | Mean corner error on all 192 frames |
|---|---:|
| Fixed training-mean corners | 72.92 px |
| Hybrid ViT, 256 training images | 29.90 px |
| Hybrid ViT, 1,024 training images | 12.17 px |

'Mean corner error' averages corner distance in the original images’ pixels and gives each airport equal weight.
The larger run improved at all 12 test airports, but it also got more optimizer updates. Intuitively, this doesn’t separate the causal effect of more images from the effect of more training steps.

I also compared the larger run with DEEL’s published YOLO11 pose model. On the same 192 frames where both models returned predictions, the ViT averaged **11.97 px** and YOLO11 averaged **1.91 px**. The training setups were different, and I haven’t established whether the published checkpoint had previously seen any of those frames. I interpret this as a reference for how much the ViT model can improve. See the [matched comparison][matched].


On 254 hand-labeled frames in the obstacle experiment, pretrained Faster R-CNN reached **51.82% AP50**, adapted SSDLite reached **4.94% AP50**. At the 0.25 cutoff, Faster R-CNN matched **168 of 263** labeled objects versus **22 of 263** for SSDLite. Faster R-CNN also flagged more frames with empty labels: **73 of 181** versus **6 of 181** for the SSDLite. See the [saved obstacle results][obstacles].

Both of these experiments have lots of room for improvement. I am currently in the process learning how to improve, and scraping more data to train them on. After this I plan to look into prediction confidence and using foundational methods to improve architecture. 

[ltbj]: https://huggingface.co/datasets/DEEL-AI/LARD_V2/blob/6c5a3818f491395f2b055d6d491d264574a280a1/images/arcgis/LTBJ/LTBJ-16L-34R-16R-34L__10-smpl__10h39_057_ArcGIS.jpg
[lfrs]: https://huggingface.co/datasets/DEEL-AI/LARD_V2/blob/6c5a3818f491395f2b055d6d491d264574a280a1/images/arcgis/LFRS/LFRS-21-03__10-smpl__10h40_39_ArcGIS.jpg
[matched]: https://github.com/evanjmonaghan/Vision-Transformer-Application/blob/2564b4cdaf18d9a391a0e38710c5892e52198a81/results/runway-matched.json
[obstacles]: https://github.com/evanjmonaghan/Vision-Transformer-Application/blob/2564b4cdaf18d9a391a0e38710c5892e52198a81/results/obstacles.json
[aeromove]: https://huggingface.co/datasets/Aero-MOVE/NASA_Labeled_AEROCONF/tree/e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba
[nasa-frame]: https://asp-archive.arc.nasa.gov/SaSa/N426NA/video/2022-07-08/forward/N426NA-Forward-20220708T145233.mp4
[cc-by-nc]: https://creativecommons.org/licenses/by-nc/4.0/
