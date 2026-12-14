import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import PIL
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor

from aeroconf_train_data import DEFAULT_DATA, development_split, prepare_train
from obstacle_data import CLASSES, prepare, sha256
from obstacle_detection import SCORE, WEIGHTS_SHA256, area, cap_predictions, evaluate, save_examples


SEED = 42
BATCH = 16
LEARNING_RATE = 0.001
SCALES = (0.035, 0.09, 0.18, 0.33, 0.58, 0.82, 1.0)
WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
COCO_GROUPS = (('__background__',), ('airplane',), ('person',), ('car', 'bus', 'truck', 'motorcycle'))
SIZE = 320
DEFAULT_OUTPUT = Path('runs/aerovit-obstacles-finetuned')


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def build_model(pretrained):
    if pretrained:
        path = Path(torch.hub.get_dir()) / 'checkpoints' / Path(urlparse(WEIGHTS.url).path).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(WEIGHTS.url, str(path), hash_prefix=WEIGHTS_SHA256, progress=False)
        if sha256(path.read_bytes()) != WEIGHTS_SHA256:
            raise ValueError('Initial COCO checkpoint hash mismatch')
    model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS if pretrained else None, weights_backbone=None, progress=False)
    model.backbone.requires_grad_(False)
    model.backbone.eval()
    category_indices = [[WEIGHTS.meta['categories'].index(label) for label in group] for group in COCO_GROUPS]
    old_anchors = model.anchor_generator.num_anchors_per_location()
    classifier = model.head.classification_head
    for block, n in zip(classifier.module_list, old_anchors):
        old = block[-1]
        new = nn.Conv2d(old.in_channels, n * len(category_indices), 1)
        if pretrained:
            with torch.no_grad():
                old_weights = old.weight.reshape(n, classifier.num_columns, old.in_channels, 1, 1)
                old_bias = old.bias.reshape(n, classifier.num_columns)
                new.weight.copy_(torch.stack([old_weights[:, group].mean(1) for group in category_indices], 1).flatten(0, 1))
                new.bias.copy_(torch.stack([old_bias[:, group].mean(1) for group in category_indices], 1).flatten())
        block[-1] = new
    classifier.num_columns = len(category_indices)
    model.anchor_generator = DefaultBoxGenerator([[2, 3] for _ in old_anchors], scales=list(SCALES))
    return model


def read_image(path):
    with Image.open(path) as image:
        return pil_to_tensor(image.convert('RGB')).float().div_(255)


def detection_rows(result):
    return cap_predictions([dict(box=b, label=CLASSES[i - 1], score=s) for b, i, s in zip(
        result['boxes'].tolist(), result['labels'].tolist(), result['scores'].tolist()) if area(b) > 0])


def batches(indices, size=BATCH):
    result = [indices[i:i + size] for i in range(0, len(indices), size)]
    if len(result) > 1 and len(result[-1]) == 1:
        result[-2:] = [result[-2] + result[-1]]
    return result


def targets_for(frame):
    boxes = torch.tensor([gt['box'] for gt in frame['ground_truth']], dtype=torch.float32).reshape(-1, 4)
    boxes *= torch.tensor([SIZE / frame['width'], SIZE / frame['height']] * 2)
    labels = torch.tensor([CLASSES.index(gt['label']) + 1 for gt in frame['ground_truth']], dtype=torch.long)
    return boxes, labels


def cache_features(model, root, frames):
    started = time.perf_counter()
    features = []
    with ThreadPoolExecutor(max_workers=3) as pool, torch.no_grad():
        for start in range(0, len(frames), BATCH):
            images = list(pool.map(read_image, [root / f['file_name'] for f in frames[start:start + BATCH]]))
            batch, _ = model.transform(images, None)
            result = list(model.backbone(batch.tensors.contiguous(memory_format=torch.channels_last)).values())
            if not features:
                features = [torch.empty((len(frames), *x.shape[1:]), dtype=torch.float16,
                                        memory_format=torch.channels_last) for x in result]
            for feature, value in zip(features, result):
                feature[start:start + len(images)].copy_(value)
            if (start + BATCH) % 320 == 0 or start + BATCH >= len(frames):
                print(f'Cached {min(start + BATCH, len(frames))}/{len(frames)} frozen backbone feature sets '
                      f'({time.perf_counter() - started:.1f}s)', flush=True)
    return features


def cached_batch(features, ids):
    return [feature[ids].to(dtype=torch.float32, memory_format=torch.channels_last) for feature in features]


def anchor_layout(model, sample_features):
    images = ImageList(torch.zeros((1, 3, SIZE, SIZE)), [(SIZE, SIZE)])
    return model.anchor_generator(images, sample_features)[0]


def make_targets(model, frames, anchors):
    classes = torch.zeros((len(frames), len(anchors)), dtype=torch.long)
    regression = torch.zeros((len(frames), len(anchors), 4))
    for i, frame in enumerate(frames):
        boxes, labels = targets_for(frame)
        if not len(boxes):
            continue
        assignment = model.proposal_matcher(box_iou(boxes, anchors))
        foreground = assignment >= 0
        selected = assignment[foreground]
        classes[i, foreground] = labels[selected]
        regression[i, foreground] = model.box_coder.encode_single(boxes[selected], anchors[foreground])
    return classes, regression


def loss_for(output, classes, targets):
    positive = classes > 0
    denominator = positive.sum().clamp(min=1)
    logits = output['cls_logits']
    per_anchor = F.cross_entropy(logits.transpose(1, 2), classes, reduction='none')
    # Keep three hard negatives on empty frames so every fitting frame contributes
    negative_count = (3 * positive.sum(1, keepdim=True)).clamp(min=3, max=classes.shape[1] - 1)
    ordered = per_anchor.detach().masked_fill(positive, -torch.inf).argsort(dim=1, descending=True)
    negative = (ordered.argsort(dim=1) < negative_count) & ~positive
    cls = per_anchor[positive | negative].sum() / denominator
    box = F.smooth_l1_loss(output['bbox_regression'][positive], targets[positive], reduction='sum') / denominator
    return cls, box


def fit_epoch(model, optimizer, features, train_targets, order):
    model.head.train()
    started = time.perf_counter()
    totals = torch.zeros(2, dtype=torch.float64)
    used = 0
    for batch_number, ids in enumerate(batches(order), 1):
        values = model.head(cached_batch(features, ids))
        cls, box = loss_for(values, train_targets[0][ids], train_targets[1][ids])
        loss = cls + box
        if not torch.isfinite(loss):
            raise RuntimeError('Encountered nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals += torch.stack((cls.detach(), box.detach())) * len(ids)
        used += len(ids)
        if batch_number % 50 == 0:
            print(f'  Trained on {used}/{len(order)} frames in this epoch ({time.perf_counter() - started:.1f}s)', flush=True)
    if used != len(order):
        raise RuntimeError('Incomplete epoch')
    return dict(frames=used, classification_loss=float(totals[0] / used),
                regression_loss=float(totals[1] / used), seconds=time.perf_counter() - started)


@torch.no_grad()
def score_development(model, anchors, features, frames, dev_indices):
    model.eval()
    runs = []
    for ids in batches(dev_indices):
        outputs = model.head(cached_batch(features, ids))
        shapes = [(SIZE, SIZE)] * len(ids)
        predictions = model.postprocess_detections(outputs, [anchors] * len(ids), shapes)
        predictions = model.transform.postprocess(predictions, shapes, [(frames[i]['height'], frames[i]['width']) for i in ids])
        runs.extend(dict(frames[i], predictions=detection_rows(r)) for i, r in zip(ids, predictions))
    metrics, _ = evaluate(runs, SCORE)
    keys = ('ap50', 'map50_95', 'precision', 'recall', 'negative_frame_false_alarm_rate', 'per_class')
    return {key: metrics[key] for key in keys}


def checked_test(train_frames, test_frames, baseline):
    if {f['image_sha256'] for f in train_frames} & {f['image_sha256'] for f in test_frames}:
        raise ValueError('Identical train/test image payload')
    matched_fields = ('frame_id', 'image_sha256', 'label_sha256', 'ground_truth')
    identity = lambda frames: [tuple(f[key] for key in matched_fields) for f in sorted(frames, key=lambda f: f['frame_id'])]
    if identity(baseline) != identity(test_frames):
        raise ValueError('Published test does not match the saved baseline frame cohort')


def inference(model, root, frames):
    model.eval()
    latencies = []
    with torch.inference_mode():
        for _ in range(3):
            model([torch.zeros(3, frames[0]['height'], frames[0]['width'])])
        for frame in frames:
            image = read_image(root / frame['file_name'])
            started = time.perf_counter()
            result = model([image])[0]
            elapsed = (time.perf_counter() - started) * 1000
            latencies.append(elapsed)
            frame['predictions'] = detection_rows(result)
            frame['latency_ms'] = elapsed
    return latencies


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    root, frames, train_info = prepare_train(args.train_data, args.workers)
    fit, dev = development_split(frames)
    dev_ids = {f['frame_id'] for f in dev}
    fit_indices = [i for i, f in enumerate(frames) if f['frame_id'] not in dev_ids]
    dev_indices = [i for i, f in enumerate(frames) if f['frame_id'] in dev_ids]
    if {f['image_sha256'] for f in fit} & {f['image_sha256'] for f in dev}:
        raise ValueError('Identical fit/development image payload')
    print(f"Training pool {len(frames)}; dev experiment {len(fit)} fit / {len(dev)} held out; mapped boxes {train_info['mapped_boxes']}", flush=True)
    with (args.output / 'training_frames.jsonl').open('x', encoding='utf-8') as handle:
        for f in frames:
            handle.write(json.dumps(dict(f, development_stage='dev' if f['frame_id'] in dev_ids else 'fit')) + '\n')
    config = dict(seed=SEED, threads=args.threads, batch_size=BATCH, development_epochs=args.epochs,
                  optimizer='AdamW', learning_rate=LEARNING_RATE, weight_decay=0.0001,
                  score_threshold=SCORE, anchor_scales=SCALES, freeze_backbone=True,
                  initialization_weights=WEIGHTS_SHA256, initialization_groups=COCO_GROUPS,
                  cache_dtype='float16', input_resolution=[SIZE, SIZE], min_empty_frame_negatives=3,
                  select='highest development mAP50-95, earlier epoch on ties',
                  refit='restart from the same COCO weights on all publisher train frames for the selected number of epochs')
    write_json(args.output / 'config.json', config)
    write_json(args.output / 'training_source.json', train_info)
    model = build_model(True).to(memory_format=torch.channels_last).eval()
    features = cache_features(model, root, frames)
    anchors = anchor_layout(model, cached_batch(features, [0]))
    targets = make_targets(model, frames, anchors)
    trace: dict[str, Any] = dict(dev=[], refit=[])
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
    for epoch in range(1, args.epochs + 1):
        shuffled = [fit_indices[i] for i in torch.randperm(len(fit_indices), generator=rng).tolist()]
        entry = fit_epoch(model, optimizer, features, targets, shuffled)
        dev_scores = score_development(model, anchors, features, frames, dev_indices)
        trace['dev'].append(dict(epoch=epoch, fit=entry, evaluation=dev_scores))
        write_json(args.output / 'training_history.json', trace)
        print(f"Dev epoch {epoch}: loss {entry['classification_loss'] + entry['regression_loss']:.4f} | AP50 {dev_scores['ap50']:.4f} | mAP50–95 {dev_scores['map50_95']:.4f}", flush=True)
    selected = max(trace['dev'], key=lambda row: row['evaluation']['map50_95'])['epoch']
    trace['selected_epochs'] = selected
    del model, optimizer
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = build_model(True).to(memory_format=torch.channels_last).eval()
    initial_head = {name: value.detach().clone() for name, value in model.head.named_parameters()}
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
    for epoch in range(1, selected + 1):
        shuffled = torch.randperm(len(frames), generator=rng).tolist()
        entry = fit_epoch(model, optimizer, features, targets, shuffled)
        trace['refit'].append(dict(epoch=epoch, **entry))
        write_json(args.output / 'training_history.json', trace)
        print(f"Refit epoch {epoch}: loss {entry['classification_loss'] + entry['regression_loss']:.4f} on all {entry['frames']} images", flush=True)
    updates = {name: float((value.detach() - initial_head[name]).abs().max()) for name, value in model.head.named_parameters()}
    if not all(any(delta > 0 for name, delta in updates.items() if name.startswith(prefix))
               for prefix in ('classification_head', 'regression_head')):
        raise RuntimeError('Both detection heads must update')
    trace['max_abs_parameter_updates'] = updates
    trace['seconds_through_refit'] = time.perf_counter() - started
    write_json(args.output / 'training_history.json', trace)
    state_bytes_path = args.output / 'ssdlite320_aeroconf.pt'
    torch.save(dict(state_dict=model.state_dict(), configuration=config, selected_epochs=selected, classes=CLASSES), state_bytes_path)
    digest = sha256(state_bytes_path.read_bytes())
    del model, features, targets, optimizer, initial_head
    model = load_detector(state_bytes_path)

    # Do not read any test labels or baseline predictions before fitting and checkpoint selection end
    test_root, test_frames, test_source = prepare(args.test_data)
    baseline = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    checked_test(frames, test_frames, baseline)
    metrics_base, _ = evaluate(baseline, SCORE)
    latencies = inference(model, test_root, test_frames)
    scores, matches = evaluate(test_frames, SCORE)
    with (args.output / 'frames.jsonl').open('x', encoding='utf-8') as handle:
        for frame in test_frames:
            handle.write(json.dumps(dict(frame, operating_point=matches[frame['frame_id']]), allow_nan=False) + '\n')
    examples = save_examples(args.output, test_root, test_frames, matches, SCORE, 'Aero-MOVE fine-tuned SSDLite320')
    scores.update(dataset={**test_source, 'publisher_train_used': True, 'frames': len(test_frames),
                           'boxes': sum(len(f['ground_truth']) for f in test_frames),
                           'source_videos': len({f['source_video_url'] for f in test_frames}),
                           'baseline_frame_hashes_and_ground_truth_match': True},
                  model=dict(name='ssdlite320_mobilenet_v3_large', fine_tuned=True, checkpoint_sha256=digest,
                             params=sum(p.numel() for p in model.parameters()),
                             head_params=sum(p.numel() for p in model.head.parameters()),
                             min_model_score=model.score_thresh, output_cap=model.detections_per_img),
                  training=dict(frames=len(frames), selected_epochs=selected, source=train_info['revision']),
                  baseline=dict(metrics_base, source=args.baseline.as_posix()),
                  latency_ms=dict(median=statistics.median(latencies),
                                  p95=statistics.quantiles(latencies, n=100, method='inclusive')[94],
                                  includes='model resize, batch-one forward and postprocessing; excludes JPEG decode and tensor conversion'),
                  environment=dict(platform=platform.platform(), python=platform.python_version(),
                                   torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                                   pillow=PIL.__version__, device='CPU', threads=args.threads), examples=examples)
    write_json(args.output / 'metrics.json', scores)
    print(f"Test AP50 {scores['ap50']:.5f} | mAP50–95 {scores['map50_95']:.5f} | recall {scores['recall']:.5f}", flush=True)


def load_detector(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if tuple(payload['classes']) != CLASSES or tuple(payload['configuration']['anchor_scales']) != SCALES:
        raise ValueError('Unexpected checkpoint configuration')
    model = build_model(False).to(memory_format=torch.channels_last).eval()
    model.load_state_dict(payload['state_dict'], strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description='Train CPU SSDLite detection heads and score the pinned hand-labeled split')
    parser.add_argument('--train-data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--test-data', type=Path, default=Path('data/aerovit-obstacles'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/aerovit-obstacles/frames.jsonl'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--threads', type=int, choices=range(1, 4), default=2)
    parser.add_argument('--workers', type=int, choices=range(1, 25), default=16)
    parser.add_argument('--epochs', type=int, choices=range(1, 9), default=3)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
