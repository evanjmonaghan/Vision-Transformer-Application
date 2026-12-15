# Compares corner errors on the same test images

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def identity(row):
    return row['source_split'], row['row']


def load_rows(path):
    text = path.read_text(encoding='utf-8')
    return [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix == '.jsonl' else json.loads(text)


def index(rows):
    indexed = {identity(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate source identity')
    return indexed


def score(cohort, rows):
    saved = index(rows)
    if saved.keys() != cohort.keys():
        raise ValueError('Prediction file does not contain the exact cohort')
    errors = {}
    valid_geometry = set()
    for key, label in cohort.items():
        row = saved[key]
        for field in ('image', 'airport', 'width', 'height', 'visible'):
            if row[field] != label[field]:
                raise ValueError(f'Cohort differs for {key}: {field}')
        if row['truth_px'] != label['corners_px'] or row.get('image_sha256', label['image_sha256']) != label['image_sha256']:
            raise ValueError(f'Image hash or ground truth differs for {key}')
        pred = row['pred_px']
        if pred is None:
            if row['pred_alignment'] is not None:
                raise ValueError(f'Invalid geometry without a prediction: {key}')
            continue
        if len(pred) != 4 or any(len(xy) != 2 or not all(math.isfinite(v) for v in xy) for xy in pred):
            raise ValueError(f'Invalid four-corner prediction: {key}')
        points = [math.dist(a, b) for a, b, visible in zip(pred, row['truth_px'], row['visible'], strict=True) if visible]
        if points:
            errors[key] = mean(points)
        if row['pred_alignment'] is not None:
            valid_geometry.add(key)
    return errors, valid_geometry


def airport_means(cohort, errors, keys):
    groups = defaultdict(list)
    for key in sorted(keys):
        groups[cohort[key]['airport']].append(errors[key])
    return {airport: mean(xs) for airport, xs in sorted(groups.items())}


def paired_summary(cohort, predictions, repeats=10000):
    if len(predictions) < 2:
        raise ValueError('Need at least two methods for a paired comparison')
    scored = {name: score(cohort, rows) for name, rows in predictions.items()}
    common = set.intersection(*(set(errors) for errors, _ in scored.values()))
    common_valid = common & set.intersection(*(valid for _, valid in scored.values()))
    overall = {}
    same_rows = {}
    for name, (errors, valid) in scored.items():
        by_airport = airport_means(cohort, errors, errors.keys())
        overall[name] = {'scored_images': len(errors), 'valid_geometry': len(valid),
                         'airport_macro_px_on_available': mean(by_airport.values()) if by_airport else None,
                         'by_airport_px': by_airport}
        same_rows[name] = airport_means(cohort, errors, common)
    paired = {}
    names = list(same_rows)
    for right_index, right in enumerate(names):
        for left in names[:right_index]:
            delta = [same_rows[left][a] - same_rows[right][a] for a in same_rows[left]]
            if not delta:
                continue
            rng = random.Random(42)
            draws = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(repeats))
            paired[f'{left} minus {right}'] = {'macro_delta_px': mean(delta),
                'descriptive_airport_bootstrap_95_pct_px': [draws[int(0.025 * repeats)], draws[int(0.975 * repeats)]]}
    return {'images': len(cohort), 'airports': len({r['airport'] for r in cohort.values()}),
            'common_scored_images': len(common), 'common_valid_geometry_images': len(common_valid),
            'overall': overall, 'paired_airport_means_px': same_rows,
            'paired_airport_macro_px': {name: mean(x.values()) if x else None for name, x in same_rows.items()},
            'paired_deltas': paired}


def main():
    parser = argparse.ArgumentParser(description='Independently compare native corner errors on matched images')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--model', nargs=2, action='append', metavar=('NAME', 'PREDICTIONS'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.read_bytes()
    cohort = index(json.loads(manifest)['splits'][args.split])
    models = {name: load_rows(Path(path)) for name, path in args.model}
    if len(models) != len(args.model):
        raise ValueError('Duplicate model name')
    result = paired_summary(cohort, models)
    result.update(split=args.split, manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  files={name: str(path) for name, path in args.model})
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print({key: result[key] for key in ('split', 'images', 'airports', 'common_scored_images', 'paired_airport_macro_px')})


if __name__ == '__main__':
    main()
