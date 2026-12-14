"""Run the official Faster R-CNN reference and compare saved obstacle runs."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from obstacle_detection import COCO_MAP, SCORE, area, cap_predictions, evaluate, match_frame, prepare, save_examples, sha256

ROOT = Path('runs')
BUDGETS = (22, 78)


def read_frames(directory):
    rows = [json.loads(line) for line in (directory / 'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    by_id = {r['frame_id']: r for r in rows}
    if len(rows) != len(by_id) or not rows:
        raise ValueError(f'Empty or duplicate frame IDs in {directory}')
    return by_id


def matched_budgets(frames, budgets=BUDGETS):
    positives = sum(len(frame['ground_truth']) for frame in frames)
    negatives = sum(not frame['ground_truth'] for frame in frames)
    if not positives or not negatives:
        raise ValueError('Need positive and empty-label frames')
    tp_events, total_events, alarm_events = Counter(), Counter(), Counter()
    for frame in frames:
        ground_truth = frame['ground_truth']
        matches, _ = match_frame(ground_truth, frame['predictions'], 0.50)
        total_events.update(row['score'] for row in matches)
        tp_events.update(row['score'] for row in matches if row['match_index'] is not None)
        # Each empty-label frame contributes its highest prediction score only once
        if not ground_truth and matches:
            alarm_events[max(row['score'] for row in matches)] += 1
    tp = total = alarms = 0
    points = [dict(threshold=None, matches=0, false_detections=0, empty_frames_with_predictions=0, recall=0., empty_alarm_rate=0.)]
    for threshold in sorted(total_events, reverse=True):
        tp += tp_events[threshold]
        total += total_events[threshold]
        alarms += alarm_events[threshold]
        points.append(dict(threshold=threshold, matches=tp, false_detections=total-tp,
                           empty_frames_with_predictions=alarms, recall=tp/positives, empty_alarm_rate=alarms/negatives))
    # These are retrospective curve points, not selected settings for new data
    best = {str(b): max((p for p in points if p['empty_frames_with_predictions'] <= b),
                       key=lambda p: (int(p['matches'] or 0), -int(p['empty_frames_with_predictions'] or 0),
                                      -int(p['false_detections'] or 0)))
            for b in budgets}
    return best


def compare(directories, output):
    if output.exists():
        raise FileExistsError(output)
    source = None
    results = {}
    for directory in directories:
        frames = read_frames(directory)
        identity = {key: (f['ground_truth'], f['image_sha256'], f['source_video_url']) for key, f in frames.items()}
        if source is not None and source != identity:
            raise ValueError(f'Labels or source changed in {directory}')
        source = identity
        scores, _ = evaluate(list(frames.values()))
        fixed = {key: scores[key] for key in ('ap50','map50_95','tp','fp','fn','precision','recall','negative_frames_with_fp','negative_frame_false_alarm_rate')}
        results[directory.name] = dict(fixed_confidence_025=fixed, retrospective_false_alarm_budgets=matched_budgets(list(frames.values())))
    if not source:
        raise ValueError('At least one nonempty run is required')
    obj = dict(frames=len(source), ground_truth=sum(len(value[0]) for value in source.values()),
               budget_definition='Maximum empty-label frames with at least one prediction, at varied confidence thresholds',
               caveat='Retrospective curves on the reused evaluation cohort, not operating thresholds selected on development data', models=results)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(obj, indent=2), flush=True)


def run_faster(data, reference, output, threads):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    if output.exists():
        raise FileExistsError(output)
    root, frames, source = prepare(data)
    earlier = read_frames(reference)
    if len(earlier) != len(frames) or any(any(earlier[f['frame_id']][k] != v for k, v in f.items()) for f in frames):
        raise ValueError('Unmatched cohort')
    torch.set_num_threads(threads)
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    print(f'Preparing Faster R-CNN: {weights.url}', flush=True)
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.001, box_detections_per_img=300, progress=False).eval()
    ckpt = Path(torch.hub.get_dir()) / 'checkpoints' / Path(urlparse(weights.url).path).name
    digest = sha256(ckpt.read_bytes())
    expected_prefix = ckpt.stem.rsplit('-', 1)[-1]
    if not digest.startswith(expected_prefix):
        raise ValueError('Checkpoint hash does not match the official URL prefix')
    # Preserve completed frames across CPU time limits without treating them as a finished run
    partial = output.with_name(output.name + '.partial')
    partial.mkdir(parents=True, exist_ok=True)
    signature = dict(weights_sha256=digest, torch=torch.__version__, torchvision=torchvision.__version__,
                     short_edge=list(model.transform.min_size), max_edge=model.transform.max_size,
                     score_floor=model.roi_heads.score_thresh, detection_cap=model.roi_heads.detections_per_img,
                     threads=threads, image_hashes={frame['frame_id']: frame['image_sha256'] for frame in frames})
    signature = json.loads(json.dumps(signature))
    manifest = partial / 'configuration.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError(f'Partial run does not match {output}; choose a new output directory')
    else:
        temp = manifest.with_suffix('.tmp')
        temp.write_text(json.dumps(signature, allow_nan=False), encoding='utf-8')
        temp.replace(manifest)
    transform, categories = weights.transforms(), weights.meta['categories']
    times = []
    with torch.inference_mode():
        model([torch.zeros(3, frames[0]['height'], frames[0]['width'])])
        for index, frame in enumerate(frames, 1):
            record = partial / f'{index:04d}.json'
            if record.exists():
                saved = json.loads(record.read_text(encoding='utf-8'))
                if saved['frame_id'] != frame['frame_id'] or saved['image_sha256'] != frame['image_sha256']:
                    raise ValueError(f'Mismatched partial frame: {record}')
                frame['predictions'] = saved['predictions']
                frame['latency_ms'] = saved['latency_ms']
                times.append(saved['latency_ms'])
                continue
            with Image.open(root / frame['file_name']) as raw:
                image = transform(raw.convert('RGB'))
            tick = time.perf_counter()
            prediction = model([image])[0]
            frame['latency_ms'] = (time.perf_counter() - tick) * 1000
            times.append(frame['latency_ms'])
            selected = []
            for box, label, score in zip(prediction['boxes'].tolist(), prediction['labels'].tolist(), prediction['scores'].tolist()):
                category = categories[label]
                if category in COCO_MAP and area(box) > 0:
                    selected.append(dict(box=box, label=COCO_MAP[category], coco_label=category, score=score))
            frame['predictions'] = cap_predictions(selected)
            state = {k: frame[k] for k in ('frame_id', 'image_sha256', 'predictions', 'latency_ms')}
            temp = record.with_suffix('.tmp')
            temp.write_text(json.dumps(state, allow_nan=False), encoding='utf-8')
            temp.replace(record)
            if index % 20 == 0 or index == len(frames):
                print(f'Faster R-CNN: {index}/{len(frames)}', flush=True)
    scores, by_frame = evaluate(frames)
    output.mkdir(parents=True)
    with (output / 'frames.jsonl').open('x', encoding='utf-8') as handle:
        for frame in frames:
            handle.write(json.dumps({**frame, 'operating_point': by_frame[frame['frame_id']]}, allow_nan=False) + '\n')
    scores.update(dataset={**source, 'frames': len(frames), 'boxes': sum(len(f['ground_truth']) for f in frames)},
                  model=dict(name='fasterrcnn_resnet50_fpn_v2', weights=weights.name, weights_url=weights.url, weights_sha256=digest,
                             short_edge=model.transform.min_size, max_edge=model.transform.max_size, score_floor=0.001,
                             model_detection_cap=300, fine_tuned=False, map=COCO_MAP),
                  latency_ms_median=statistics.median(times), threads=threads, torch=torch.__version__, torchvision=torchvision.__version__,
                  examples=save_examples(output, root, frames, by_frame, SCORE, 'Faster R-CNN ResNet-50 FPN v2'))
    (output / 'metrics.json').write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print({k: scores[k] for k in ('ap50','map50_95','tp','fp','fn','negative_frames_with_fp')}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/aerovit-obstacles'))
    parser.add_argument('--reference', type=Path, default=ROOT / 'aerovit-obstacles')
    parser.add_argument('--output', type=Path, default=ROOT / 'aerovit-obstacles-fasterrcnn')
    parser.add_argument('--threads', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--compare', type=Path, nargs='+')
    args = parser.parse_args()
    if args.compare:
        compare(args.compare, args.output)
    else:
        run_faster(args.data, args.reference, args.output, args.threads)


if __name__ == '__main__':
    main()
