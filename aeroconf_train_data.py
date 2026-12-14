import argparse
import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image

from obstacle_data import CLASSES, MAX_BYTES, REVISION, SOURCE, parse_boxes, sha256


TRAIN_FRAMES = 2466
TRAIN_BOXES = 3826
CLASS_MAP = (2, 0, 0, 0, 2, 2, 0, None, 2, None, 2, 2, 2, 1, 2, 2, 2, None, None, None, None, None, 2)
DEFAULT_DATA = Path('data/aeroconf-train')


def fetch(root, relative):
    path = root / relative
    if not path.is_file():
        data = None
        for attempt in range(7):
            try:
                with urlopen(f'{SOURCE}/{relative}', timeout=25) as response:
                    data = response.read(MAX_BYTES + 1)
                break
            except (URLError, TimeoutError) as exc:
                if attempt == 6 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                retry_after = exc.headers.get('Retry-After', '') if isinstance(exc, HTTPError) else ''
                time.sleep(int(retry_after) if retry_after.isdigit() else min(35, 2**attempt))
        if data is None:
            raise RuntimeError(f'No payload returned for {relative}')
        if len(data) > MAX_BYTES:
            raise ValueError(f'Oversized source object: {relative}')
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.part')
        temp.write_bytes(data)
        temp.replace(path)
        return data
    return path.read_bytes()


def class_map(raw):
    items = re.findall(r'^  (\d+): (none|[012])(?:\s|$)', raw.decode(), flags=re.MULTILINE)
    if len(items) != len(CLASS_MAP) or [int(i) for i, _ in items] != list(range(len(CLASS_MAP))):
        raise ValueError('Invalid publisher class map')
    mapping = tuple(None if value == 'none' else int(value) for _, value in items)
    if mapping != CLASS_MAP:
        raise ValueError('Publisher class map changed')
    return mapping


def mapped_labels(raw, width, height, mapping):
    mapped, source = [], Counter()
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        class_id, *coords = line.split()
        source_id = int(class_id)
        if not 0 <= source_id < len(mapping):
            raise ValueError(f'Unexpected training class {source_id}')
        source[source_id] += 1
        mapped_id = mapping[source_id]
        checked = parse_boxes(' '.join([str(0 if mapped_id is None else mapped_id), *coords]), width, height)
        if mapped_id is not None:
            mapped.extend(checked)
    return mapped, source


def development_split(frames):
    # Split by a stable video hash without looking at any learning outcomes
    dev_videos = {row['source_video_url'] for row in frames
                  if int(hashlib.sha256(row['source_video_url'].encode()).hexdigest()[:8], 16) % 10 == 0}
    fit = [row for row in frames if row['source_video_url'] not in dev_videos]
    dev = [row for row in frames if row['source_video_url'] in dev_videos]
    return fit, dev


def prepare_train(data, workers):
    root = Path(data) / REVISION
    metadata = fetch(root, 'metadata.csv')
    groups = fetch(root, 'class_groups.yaml')
    yaml = fetch(root, 'data.yaml')
    mapping = class_map(groups)
    taxonomy = re.findall(r'^  (\d+): "([^"]+)"\s*$', yaml.decode(), flags=re.MULTILINE)
    if [int(i) for i, _ in taxonomy] != list(range(len(mapping))) or len({v for _, v in taxonomy}) != len(mapping):
        raise ValueError('Unexpected training taxonomy')
    all_rows = list(csv.DictReader(io.StringIO(metadata.decode())))
    rows = sorted((row for row in all_rows if row['split'] == 'train'), key=lambda row: row['file_name'])
    test_rows = [row for row in all_rows if row['split'] == 'test']
    if len(rows) != TRAIN_FRAMES or len({r['file_name'] for r in rows}) != TRAIN_FRAMES:
        raise ValueError('Incorrect train row count or duplicate filename')
    if len(test_rows) != 254:
        raise ValueError('Incorrect publisher test row count')
    if {r['source_video_url'] for r in rows} & {r['source_video_url'] for r in test_rows}:
        raise ValueError('Train/test video overlap')

    def load(row):
        path = PurePosixPath(row['file_name'])
        if (path.parts[:2] != ('images', 'train') or len(path.parts) != 3 or path.suffix != '.jpg'
                or row['labels'] != 'pseudo, 23 classes' or row['masked'] not in ('0', '1')):
            raise ValueError(f'Invalid source row: {row}')
        label_file = f'labels/train/{path.stem}.txt'
        raw = fetch(root, label_file)
        image = fetch(root, path.as_posix())
        with Image.open(io.BytesIO(image)) as im:
            if im.format != 'JPEG' or im.size != (1920, 1080):
                raise ValueError(f'Invalid image encoding or dimensions: {path}')
            width, height = im.size
            im.verify()
        try:
            boxes, counts = mapped_labels(raw, width, height, mapping)
        except ValueError as exc:
            raise ValueError(f'{label_file}: {exc}') from exc
        if sum(counts.values()) != int(row['boxes']):
            raise ValueError(f'Raw label count does not match metadata: {path}')
        return (dict(row, frame_id=path.stem, label_file=label_file, width=width, height=height,
                     image_sha256=sha256(image), label_sha256=sha256(raw), ground_truth=boxes), counts)

    frames, source_counts = [], Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(load, row) for row in rows]
        for future in as_completed(futures):
            frame, counts = future.result()
            frames.append(frame)
            source_counts.update(counts)
            if len(frames) % 200 == 0 or len(frames) == TRAIN_FRAMES:
                print(f'Validated {len(frames)}/{TRAIN_FRAMES} training image/label pairs', flush=True)
    if sum(source_counts.values()) != TRAIN_BOXES:
        raise ValueError('Unexpected publisher box count')
    frames.sort(key=lambda frame: frame['frame_id'])
    same_payload = len(frames) - len({f['image_sha256'] for f in frames})
    fit, dev = development_split(frames)
    if not fit or not dev or {f['source_video_url'] for f in fit} & {f['source_video_url'] for f in dev}:
        raise ValueError('Invalid source-video development split')
    group_counts = lambda rows: dict(Counter(b['label'] for r in rows for b in r['ground_truth']))
    info = dict(revision=REVISION, source=SOURCE, metadata_sha256=sha256(metadata), groups_sha256=sha256(groups),
                train_yaml_sha256=sha256(yaml), images=len(frames), labels=len(frames),
                source_class_counts={name: source_counts[int(i)] for i, name in taxonomy},
                category_map={name: None if mapped is None else CLASSES[mapped] for (_, name), mapped in zip(taxonomy, mapping)},
                source_boxes=TRAIN_BOXES, mapped_boxes=group_counts(frames),
                mapped_empty=sum(not f['ground_truth'] for f in frames),
                masked_images=sum(f['masked'] == '1' for f in frames), duplicate_image_payloads=same_payload,
                source_videos=len({r['source_video_url'] for r in frames}),
                dev=dict(frames=len(dev), source_videos=len({r['source_video_url'] for r in dev}), boxes=group_counts(dev)),
                fit=dict(frames=len(fit), source_videos=len({r['source_video_url'] for r in fit}), boxes=group_counts(fit)),
                shared_train_test_videos=[],
                shared_train_test_airports=sorted({r['airport'] for r in rows} & {r['airport'] for r in test_rows}))
    return root, frames, info


def main():
    parser = argparse.ArgumentParser(description='Fetch and validate the pinned Aero-MOVE training split')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--workers', type=int, choices=range(1, 25), default=16)
    args = parser.parse_args()
    root, frames, summary = prepare_train(args.data, args.workers)
    (root / 'train_frames.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in frames))
    (root / 'train_manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
