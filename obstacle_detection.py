"""Run the Faster R-CNN reference or score saved airport obstacle detections."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


COCO_TO_AIRPORT = {
    'airplane': 'aircraft', 'person': 'person', 'car': 'ground_vehicle',
    'bus': 'ground_vehicle', 'truck': 'ground_vehicle', 'motorcycle': 'ground_vehicle',
}
CLASSES = ('aircraft', 'person', 'ground_vehicle')


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def iou(a, b):
    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def match_frame(labels, predictions):
    used = set()
    matches = []
    for pred in sorted(predictions, key=lambda p: -p['score']):
        # A second detection of the same object is a false positive, not a second hit
        overlap, index = max(
            ((iou(pred['box'], gt['box']), i) for i, gt in enumerate(labels)
             if i not in used and pred['label'] == gt['label']),
            default=(0.0, -1),
        )
        index = index if index >= 0 and overlap >= 0.50 else None
        if index is not None:
            used.add(index)
        matches.append((pred, index))
    return matches


def ap101(matches, positives):
    tp, precision = [], []
    for rank, (_, index) in enumerate(sorted(matches, key=lambda m: -m[0]['score']), 1):
        tp.append((tp[-1] if tp else 0) + (index is not None))
        precision.append(tp[-1] / rank)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return mean(next((p for n, p in zip(tp, precision) if n * 100 >= step * positives), 0.0)
                for step in range(101))


def score_frames(frames, score=0.25):
    frames = sorted(frames, key=lambda f: f['frame_id'])
    if not frames or len({f['frame_id'] for f in frames}) != len(frames):
        raise ValueError('Expected a nonempty set of unique frames')
    positives = Counter(gt['label'] for f in frames for gt in f['ground_truth'])
    by_class = {c: [] for c in CLASSES}
    tp = fp = empty_flagged = 0
    for f in frames:
        matches = match_frame(f['ground_truth'], f['predictions'])
        for pred, index in matches:
            by_class[pred['label']].append((pred, index))
        kept = [(p, i) for p, i in matches if p['score'] >= score]
        tp += sum(i is not None for _, i in kept)
        fp += sum(i is None for _, i in kept)
        empty_flagged += bool(kept) and not f['ground_truth']
    # AP uses the full ranked predictions; 0.25 is only for the counts and example boxes
    aps = {c: ap101(by_class[c], positives[c]) for c in CLASSES if positives[c]}
    return dict(frames=len(frames), ap50=mean(aps.values()) if aps else None, ap50_by_class=aps,
                tp=tp, fp=fp, fn=sum(positives.values()) - tp, empty_frames_flagged=empty_flagged)


def detect(image_path, score=0.25):
    import torch
    from PIL import Image
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    torch.set_num_threads(2)
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.001,
                                      box_detections_per_img=300, progress=False).eval()
    with Image.open(image_path) as source:
        tensor = weights.transforms()(source.convert('RGB'))
    with torch.inference_mode():
        result = model([tensor])[0]
    categories = weights.meta['categories']
    counts = Counter()
    detections = []
    for box, label, confidence in zip(result['boxes'].tolist(), result['labels'].tolist(), result['scores'].tolist()):
        category = COCO_TO_AIRPORT.get(categories[label])
        if category and area(box) > 0 and confidence >= score and counts[category] < 100:
            detections.append(dict(box=box, label=category, score=confidence))
            counts[category] += 1
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image', type=Path, help='Run the pretrained Faster R-CNN reference on one JPEG')
    inputs.add_argument('--predictions', type=Path, help='JSONL with frame_id, ground_truth and ranked predictions')
    parser.add_argument('--score', type=float, default=0.25, help='Confidence threshold for shown detections and counts')
    args = parser.parse_args()
    if not 0 <= args.score <= 1:
        parser.error('Expected a score from 0 to 1')
    if args.image:
        result = detect(args.image, args.score)
    else:
        with args.predictions.open(encoding='utf-8') as handle:
            result = score_frames([json.loads(line) for line in handle if line.strip()], args.score)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
