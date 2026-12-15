# This builds and verifies the frozen LARD runway dataset.
# The manifest and source files are pinned so a rerun stays reproducible.
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image

DATASET = 'DEEL-AI/LARD_V2'
REVISION = '6c5a3818f491395f2b055d6d491d264574a280a1'
CONFIG = 'arcgis'
CORNERS = ('TL', 'TR', 'BL', 'BR')
SPLITS = ('train', 'val', 'test')
SALT = 'aerovit-arcgis-scale-v1'
MANIFEST_SHA256 = '15dd0b9e32cc384ce8f631c029da3add3ed30e5e1cce3510427a1f298bb473e6'
HUB = 'https://huggingface.co'
RESOLVE = f'{HUB}/datasets/{DATASET}/resolve/{REVISION}/'
TREE = f'{HUB}/api/datasets/{DATASET}/tree/{REVISION}/'
CSV_PINS = {'train': (12126, 'dc75ff978bbe106d10b8df62a8b975e2597bdd1b'),
            'test': (11526, 'b62e2e6213de93237dfac351d6762c4bff8a32cc')}
# Airport count and images per airport
TARGETS = {'train': (32, 32), 'val': (10, 16), 'test': (12, 16)}
OFFICIAL = {'train': 'train', 'val': 'train', 'test': 'test'}
PILOT_TRAIN = frozenset('DTTA EDDK EGAA EGCC EKCH GCLP KBDL KBNA KEWR KFLL KMCO KMDW KORD'.split())
PILOT_VAL = frozenset('CYEG EIDW KCMH KMIA'.split())
PILOT_TEST = frozenset('CYVR CYYZ EDDF EDDV EGKK'.split())


def need(condition, message):
    if not condition:
        raise ValueError(message)


# Stable identifiers and image hashes go through these small helpers.
def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def priority(kind, value):
    return digest(f'{SALT}/{kind}/{value}'.encode())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    partial.write_bytes(data)
    partial.replace(path)


def save_json(path, data):
    atomic(path, (json.dumps(data, indent=2, allow_nan=False) + '\n').encode())


def get(url, cap) -> tuple[bytes, str]:
    # Network reads get a few short retries, with an absolute size limit.
    for attempt in range(4):
        try:
            request = Request(url, headers={'User-Agent': 'AeroViT-lard-scale/1.0'})
            with urlopen(request, timeout=25) as response:
                data = response.read(cap + 1)
                need(len(data) <= cap, f'Oversize payload: {url}')
                commit = response.headers.get('X-Repo-Commit')
                need(commit in (None, REVISION), f'Unexpected revision {commit}')
                return data, response.headers.get('Link', '')
        except (HTTPError, URLError, OSError) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504)):
                raise
            retry_after = exc.headers.get('Retry-After', '') if isinstance(exc, HTTPError) else ''
            time.sleep(min(30, int(retry_after)) if retry_after.isdigit() else 2 ** attempt)
    raise RuntimeError(f'Retry loop exhausted: {url}')


def load_csv(root, split):
    count, oid = CSV_PINS[split]
    name = f'metadata_arcgis_{split}.csv'
    path = root / 'source' / name
    exists = path.is_file()
    data = path.read_bytes() if exists else get(RESOLVE + name, 8_000_000)[0]
    git_blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    need(git_blob == oid, f'Publisher CSV blob mismatch: {path}')
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), delimiter=';'))
    need(len(rows) == count and all(None not in row for row in rows), f'Unexpected CSV rows: {path}')
    if not exists:
        atomic(path, data)
    return rows, {'filename': name, 'rows': count, 'git_blob_sha1': oid, 'sha256': digest(data)}


def corners_valid(points, width, height):
    if len(points) != 4 or not all(0 <= x < width and 0 <= y < height for x, y in points):
        return False
    tl, tr, bl, br = points
    cycle = [tl, tr, br, bl]
    turns = []
    for a, b, c in zip(cycle, cycle[1:] + cycle[:1], cycle[2:] + cycle[:2]):
        turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(t > 0 for t in turns) or all(t < 0 for t in turns)


def source_plan(root):
    # Read the official CSVs, then keep only valid, unique runway frames.
    source = {s: load_csv(root, s) for s in CSV_PINS}
    airports = {s: {r['airport'] for r in rows} for s, (rows, _) in source.items()}
    need(not airports['train'] & airports['test'], 'Official airport splits overlap')
    multiplicity = Counter(r['image'] for rows, _ in source.values() for r in rows)
    pools = {s: defaultdict(list) for s in source}
    for split, (rows, _) in source.items():
        for idx, r in enumerate(rows):
            path, airport = r['image'], r['airport']
            width, height = int(r['width']), int(r['height'])
            need(re.fullmatch(r'[A-Z0-9]{4}', airport) and
                 re.fullmatch(rf'images/arcgis/{airport}/[A-Za-z0-9_.-]+\.jpg', path) and
                 r['scenario'].startswith(airport + '-') and r['type'] == CONFIG and
                 r['original_dataset'] == 'Lard_V2_ArcGIS' and (width, height) == (1024, 1024) and
                 int(r['watermark_height']) == 0 and r['runway'], f'Invalid source identity: {split}/{idx}')
            if multiplicity[path] != 1:
                continue
            try:
                points = [[int(r[f'x_{k}']), int(r[f'y_{k}'])] for k in CORNERS]
            except (ValueError, TypeError):
                continue
            if not corners_valid(points, width, height):
                continue
            xs, ys = zip(*points)
            pools[split][airport].append(dict(
                image=path, source_image=path, source_split=split, row=idx, airport=airport,
                width=width, height=height, corners_px=points, visible=[True] * 4,
                box=[min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height],
                **{k: r[k] for k in ('scenario', 'runway', 'runway_in_cone', 'original_dataset',
                                    'along_track_distance', 'slant_distance', 'time')}))

    groups = {'val': choose_airports(pools['train'], 'val', PILOT_VAL, PILOT_TRAIN | PILOT_TEST),
              'test': choose_airports(pools['test'], 'test', frozenset(), PILOT_TEST)}
    groups['train'] = choose_airports(pools['train'], 'train', PILOT_TRAIN,
                                      PILOT_TEST | set(groups['val']))
    metadata = {s: item[1] for s, item in source.items()}
    return pools, groups, metadata


def choose_airports(pool, split, anchors, excluded):
    count, quota = TARGETS[split]
    eligible = {key for key, rows in pool.items() if len(rows) >= quota} - set(excluded)
    # Keep pilot assignments pinned even when an airport has too few eligible frames.
    # Such airports are omitted, not reassigned to the other development split.
    anchors = anchors & eligible
    other = sorted(eligible - anchors, key=lambda k: priority(split, k))
    chosen = sorted(anchors) + other[:count - len(anchors)]
    need(len(chosen) == count, f'Insufficient airports for {split}')
    return sorted(chosen)


def object_catalog(root, airport):
    cache = root / 'source' / 'objects' / f'{airport}.json'
    prefix = f'images/arcgis/{airport}/'
    start = TREE + prefix.rstrip('/')
    if cache.is_file():
        envelope = json.loads(cache.read_text())
        need(envelope['revision'] == REVISION and envelope['url'] == start, f'Wrong object catalog: {cache}')
        items = envelope['objects']
    else:
        items, visited = [], set()
        url = start
        while url:
            need(url not in visited and (url == start or url.startswith(start + '?')), 'Invalid catalog pagination')
            visited.add(url)
            body, link = get(url, 5_000_000)
            items.extend(json.loads(body))
            match = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = match.group(1) if match else None
        save_json(cache, {'revision': REVISION, 'url': start, 'objects': items})
    catalog = {}
    for item in items:
        if item['type'] != 'file' or not item['path'].endswith('.jpg'):
            continue
        name = item['path']
        sha, size = item['lfs']['oid'], item['lfs']['size']
        need(name.startswith(prefix) and name not in catalog and size == item['size'] and size > 0 and
             re.fullmatch('[0-9a-f]{64}', sha), f'Bad object metadata: {name}')
        catalog[name] = (sha, size)
    return airport, catalog


def candidate_plan(pools, groups, catalogs):
    records, hashes = {}, set()
    for split in TARGETS:
        chosen = []
        for airport in groups[split]:
            rows = pools[OFFICIAL[split]][airport]
            rows = sorted(rows, key=lambda row: priority('frame', row['source_image']))
            count = 0
            for row in rows:
                path = row['source_image']
                need(path in catalogs[airport], f'Publisher object missing: {path}')
                sha, size = catalogs[airport][path]
                if sha in hashes:
                    continue
                chosen.append(dict(row, image_sha256=sha, image_bytes=size))
                hashes.add(sha)
                count += 1
                if count == TARGETS[split][1]:
                    break
            need(count == TARGETS[split][1], f'Insufficient distinct frames: {split}/{airport}')
        records[split] = chosen
    return records


def download(root, row):
    path = root / row['image']
    if path.is_file():
        return  # The audit below still reads and checks every cached image.
    data, _ = get(RESOLVE + quote(row['source_image'], safe='/'), row['image_bytes'])
    need(len(data) == row['image_bytes'] and digest(data) == row['image_sha256'],
         f'Download differs from publisher: {path}')
    atomic(path, data)


def verify_image(root, row):
    path = root / row['image']
    data = path.read_bytes()
    need(len(data) == row['image_bytes'] and digest(data) == row['image_sha256'], f'File checksum mismatch: {path}')
    with Image.open(io.BytesIO(data)) as image:
        need(image.format == 'JPEG' and image.size == (row['width'], row['height']), f'Frame format/size mismatch: {path}')
        image.load()
        need(corners_valid(row['corners_px'], *image.size) and row['visible'] == [True] * 4,
             f'Bad keypoints: {path}')
        return digest(image.convert('RGB').tobytes())


def audit(root, records):
    unique = {field: set() for field in ('identity', 'image', 'image_sha256', 'rgb_sha256')}
    row_groups = {field: {} for field in ('airport', 'scenario')}
    with ThreadPoolExecutor(max_workers=2) as executor:
        for split, rows in records.items():
            counts = Counter()
            for row, rgb_hash in zip(rows, executor.map(lambda r: verify_image(root, r), rows), strict=True):
                ident = row['source_split'], row['row']
                need(ident[0] == OFFICIAL[split], f'Invalid official split: {ident}')
                for field, value in dict(identity=ident, image=row['image'], image_sha256=row['image_sha256'],
                                         rgb_sha256=rgb_hash).items():
                    need(value not in unique[field], f'Duplicate {field}: {row["image"]}')
                    unique[field].add(value)
                for field, owners in row_groups.items():
                    need(owners.setdefault(row[field], split) == split, f'{field} overlap: {row[field]}')
                counts[row['airport']] += 1
            n_airports, quota = TARGETS[split]
            need(len(counts) == n_airports and set(counts.values()) == {quota}, f'Wrong split balance: {split}')
            forbidden = {'train': PILOT_VAL | PILOT_TEST, 'val': PILOT_TRAIN | PILOT_TEST,
                         'test': PILOT_TRAIN | PILOT_VAL | PILOT_TEST}
            need(not set(counts) & forbidden[split], f'Pilot airport leakage: {split}')
            print(f'{split}: {len(rows)} JPEGs verified across {len(counts)} airports', flush=True)


def build_plan(root, executor):
    pools, groups, metadata = source_plan(root)
    airports = sorted(set().union(*groups.values()))
    catalogs = dict(executor.map(lambda airport: object_catalog(root, airport), airports))
    records = candidate_plan(pools, groups, catalogs)
    manifest = dict(dataset=DATASET, revision=REVISION, config=CONFIG, corner_order=list(CORNERS),
                    selection_id=SALT, source_metadata=metadata, splits=records)
    return (json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode()


def checked_manifest(data):
    need(digest(data) == MANIFEST_SHA256, 'Manifest differs from the reported cohort')
    return json.loads(data)['splits']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'verify'))
    parser.add_argument('--root', type=Path, default=Path('data/lard-geometry-scale'))
    parser.add_argument('--network-workers', type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    root = args.root
    path = root / 'manifest.json'
    if args.mode == 'verify':
        audit(root, checked_manifest(path.read_bytes()))
        return
    if path.exists():
        parser.error('Manifest is already frozen. Use verify, or choose a new root.')
    with ThreadPoolExecutor(max_workers=args.network_workers) as executor:
        manifest = build_plan(root, executor)
        records = checked_manifest(manifest)
        rows = [row for split in records.values() for row in split]
        for i, _ in enumerate(executor.map(lambda row: download(root, row), rows), 1):
            if i % 100 == 0 or i == len(rows):
                print(f'{i}/{len(rows)} JPEGs ready for audit', flush=True)
    audit(root, records)
    atomic(path, manifest)


if __name__ == '__main__':
    main()
