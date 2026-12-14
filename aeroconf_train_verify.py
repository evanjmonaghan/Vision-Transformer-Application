import argparse
import contextlib
import io
import json
import math
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from obstacle_data import CLASSES, sha256


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def verify_score(rows, metrics):
    rows = sorted(rows, key=lambda f: f['frame_id'])
    image_ids = list(range(1, len(rows) + 1))
    empty_ids = {i for i, row in zip(image_ids, rows) if not row['ground_truth']}
    categories = [{'id': i + 1, 'name': label} for i, label in enumerate(CLASSES)]
    category_ids = {c['name']: c['id'] for c in categories}
    truth = cast(Any, COCO())
    annotations = []
    truth.dataset = dict(info={}, categories=categories,
                         images=[dict(id=i, width=f['width'], height=f['height']) for i, f in zip(image_ids, rows)],
                         annotations=annotations)
    preds = []
    for i, row in zip(image_ids, rows):
        for obj in row['ground_truth']:
            bounds = xywh(obj['box'])
            annotations.append(dict(id=len(annotations) + 1, image_id=i, category_id=category_ids[obj['label']],
                                    bbox=bounds, area=bounds[2] * bounds[3], iscrowd=0))
        for det in row['predictions']:
            preds.append(dict(image_id=i, category_id=category_ids[det['label']], bbox=xywh(det['box']), score=det['score']))
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        predictions = truth.loadRes(preds)
        evaluator = COCOeval(truth, predictions, 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval['precision'][:, :, :, 0, -1]
    values: dict[str, Any] = dict(ap50=float(evaluator.stats[1]), map50_95=float(evaluator.stats[0]), per_class={})
    false_alarm = set()
    per_class_point = {c['id']: {'tp': 0, 'fp': 0} for c in categories}
    for result in evaluator.evalImgs:
        if result is None or result['aRng'] != evaluator.params.areaRng[0]:
            continue
        selected = (np.asarray(result['dtScores']) >= metrics['score_threshold']) & ~result['dtIgnore'][0]
        tp = int(((result['dtMatches'][0] > 0) & selected).sum())
        fp = int(selected.sum()) - tp
        row = per_class_point[result['category_id']]
        row['tp'] += tp
        row['fp'] += fp
        if fp and result['image_id'] in empty_ids:
            false_alarm.add(result['image_id'])
    for i, label in enumerate(CLASSES):
        label_prec = precision[:, :, i]
        values['per_class'][label] = dict(ap50=float(label_prec[0][label_prec[0] >= 0].mean()),
                                           ap50_95=float(label_prec[label_prec >= 0].mean()),
                                           **per_class_point[i + 1])
        for key, value in values['per_class'][label].items():
            assert math.isclose(value, metrics['per_class'][label][key], abs_tol=1e-12), (label, key, value)
    values['negative_frames_with_fp'] = len(false_alarm)
    values['negative_frames'] = len(empty_ids)
    values['tp'] = sum(r['tp'] for r in per_class_point.values())
    values['fp'] = sum(r['fp'] for r in per_class_point.values())
    values['fn'] = len(annotations) - values['tp']
    for key in ('ap50', 'map50_95', 'tp', 'fp', 'fn', 'negative_frames', 'negative_frames_with_fp'):
        assert math.isclose(values[key], metrics[key], abs_tol=1e-12), (key, values[key], metrics[key])
    return values


def main():
    parser = argparse.ArgumentParser(description='Independently score saved Aero-MOVE detections with COCOeval')
    parser.add_argument('--output', type=Path, default=Path('runs/aerovit-obstacles-finetuned'))
    args = parser.parse_args()
    metrics = json.loads((args.output / 'metrics.json').read_text())
    history = json.loads((args.output / 'training_history.json').read_text())
    train = [json.loads(line) for line in (args.output / 'training_frames.jsonl').read_text().splitlines()]
    test = [json.loads(line) for line in (args.output / 'frames.jsonl').read_text().splitlines()]
    baseline = [json.loads(line) for line in Path(metrics['baseline']['source']).read_text().splitlines()]
    assert len(train) == len({f['frame_id'] for f in train}) == len({f['image_sha256'] for f in train}) == 2466
    assert len(test) == len({f['frame_id'] for f in test}) == len(baseline) == 254
    for field in ('image_sha256', 'source_video_url'):
        assert {f[field] for f in train}.isdisjoint(f[field] for f in test)
    for field in ('frame_id', 'image_sha256', 'label_sha256', 'ground_truth'):
        assert {r['frame_id']: r[field] for r in test} == {r['frame_id']: r[field] for r in baseline}
    assert len(history['refit']) == history['selected_epochs'] == metrics['training']['selected_epochs']
    assert all(r['frames'] == len(train) for r in history['refit'])
    digest = sha256((args.output / 'ssdlite320_aeroconf.pt').read_bytes())
    assert digest == metrics['model']['checkpoint_sha256']
    output = dict(pycocotools=version('pycocotools'), train_frames=len(train), test_frames=len(test),
                  checkpoint_sha256=digest, finetuned=verify_score(test, metrics),
                  untuned=verify_score(baseline, metrics['baseline']))
    (args.output / 'verification.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
