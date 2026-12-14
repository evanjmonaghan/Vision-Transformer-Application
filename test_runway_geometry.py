import copy
import json
import math

import pytest
import torch
from PIL import Image

from lard_geometry_subset import API, CONFIG, CORNERS, DATASET, REVISION, attach_annotations, corner_labels, sha256, source_windows, validate_splits
from runway_geometry import CornerDataset, CornerRegressor, alignment, corner_loss, decode, evaluate, frame_result, load_annotations


def test_corner_labels_keep_source_order_and_do_not_clip():
    row = {'width': 100, 'height': 50, 'x_TL': 61, 'y_TL': 10, 'x_TR': 80, 'y_TR': 11,
           'x_BL': -1, 'y_BL': 40, 'x_BR': 100, 'y_BR': None}
    assert corner_labels(row) == ([[61, 10], [80, 11], [-1, 40], None], [True, True, False, False])


def pilot(tmp_path):
    splits = {s: [dict(image=f'{src}-{i}.image', airport=airport, box=[0.2, 0.2, 0.7, 0.8], row=i,
                       source_split=src)] for i, (s, src, airport) in enumerate(
                           [('train', 'train', 'A'), ('val', 'train', 'B'), ('test', 'test', 'C')])}
    points = [[6, 4], [9, 4], [4, 16], [14, 16]]
    reference = {}
    for split in splits.values():
        for row in split:
            Image.new('RGB', (20, 20)).save(tmp_path / row['image'], format='PNG')
            source = dict(airport=row['airport'], width=20, height=20, runway='1', scenario='one',
                          image={'width': 20, 'height': 20}, runway_in_cone='IN_ODD')
            for key, (x, y) in zip(CORNERS, points):
                source[f'x_{key}'], source[f'y_{key}'] = x, y
            reference[row['source_split'], row['row']] = source
    return splits, reference


def test_cache_preserves_split_rows_and_rejects_tampering(tmp_path):
    splits, rows = pilot(tmp_path)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(splits))
    assert list(source_windows(splits)) == [('train', 0, [0, 1]), ('test', 2, [2])]
    enriched = attach_annotations(manifest, splits, rows)
    cache = dict(dataset=DATASET, config=CONFIG, revision=REVISION, endpoint=API, manifest_sha256=sha256(manifest),
                 corner_order=CORNERS, splits=enriched)
    path = tmp_path / 'annotations.json'
    path.write_text(json.dumps(cache))
    assert load_annotations(manifest, path)[0] == enriched
    dataset = CornerDataset(tmp_path, enriched['test'], 32)
    pixels, points, mask = dataset[0]
    assert pixels.shape == (3, 32, 32) and mask.all()
    stats, results = evaluate(dataset, points[None])
    assert stats['corner_px']['mean'] < 1e-6
    assert results[0]['pred_alignment'] is not None

    bad_mask = copy.deepcopy(cache)
    bad_mask['splits']['test'][0]['visible'][0] = False
    path.write_text(json.dumps(bad_mask))
    with pytest.raises(ValueError, match='in-frame mask'):
        load_annotations(manifest, path)
    path.write_text(json.dumps(cache))
    (tmp_path / splits['test'][0]['image']).write_bytes(b'not the original image')
    with pytest.raises(ValueError, match='Image bytes changed'):
        load_annotations(manifest, path)


def test_split_and_source_validation_fail_closed(tmp_path):
    splits, rows = pilot(tmp_path)
    manifest = tmp_path / 'manifest.json'
    overlap = copy.deepcopy(splits)
    overlap['val'][0]['airport'] = 'A'
    with pytest.raises(ValueError, match='Airports overlap'):
        validate_splits(overlap)
    wrong_source = copy.deepcopy(splits)
    wrong_source['test'][0]['source_split'] = 'train'
    with pytest.raises(ValueError, match='pilot identity'):
        validate_splits(wrong_source)
    rows['train', 0]['x_BL'] = 5
    with pytest.raises(ValueError, match='identity verification failed'):
        attach_annotations(manifest, splits, rows)


def test_decode_coordinates_use_grid_cell_xy_and_preserve_channel_order():
    fields = torch.zeros(2, 9, 3, 5)
    fields[0, 0, 1, 3] = 12
    fields[1, 0, 2, 1] = 9
    fields[0, 1:, 1, 3] = torch.tensor([-1, -0.5, 0.5, -0.5, -1.5, 0.5, 1, 0.5])
    assert torch.allclose(decode(fields), torch.tensor([[[0.5, 1/3], [0.8, 1/3], [0.4, 2/3], [0.9, 2/3]],
                                                        [[0.3, 2.5/3]] * 4]))


def test_corner_loss_ignores_invisible_coordinates_and_empty_examples():
    torch.manual_seed(2)
    field = torch.randn(2, 9, 4, 4, requires_grad=True)
    visible = torch.tensor([[True, False, True, False], [False] * 4])
    labels = torch.rand(2, 4, 2)
    loss = corner_loss(field, labels, visible)
    labels[~visible] = float('nan')
    assert corner_loss(field, labels, visible) == loss
    loss.backward()
    assert field.grad[1].count_nonzero() == 0
    assert field.grad[0, [3, 4, 7, 8]].count_nonzero() == 0
    assert field.grad[0, [0, 1, 2, 5, 6]].count_nonzero() > 0
    assert corner_loss(field, labels, torch.zeros_like(visible)) == 0


@pytest.mark.parametrize('model', ['spatial', 'vit'])
def test_trainable_spatial_fields(model):
    net = CornerRegressor(model, 32)
    images = torch.zeros(1, 3, 32, 32)
    fields = net(images)
    assert fields.shape == (1, 9, 8, 8)
    points = torch.tensor([[[0.45, 0.38], [0.55, 0.38], [0.40, 0.60], [0.60, 0.60]]])
    corner_loss(fields, points, torch.ones(1, 4, dtype=torch.bool)).backward()
    assert net.head.weight.grad.count_nonzero() > 0


def test_alignment_sign_scale_and_rejection():
    points = [(40, 20), (50, 20), (20, 70), (40, 70)]
    target = alignment(points, 100, 80)
    assert target['near_px'] == [30, 70] and target['far_px'] == [45, 20]
    assert target['offset_px'] == -20
    assert target['heading_deg'] == pytest.approx(16.69924423)
    assert alignment([points[0], points[1], points[3], points[2]], 100, 80) is None
    assert alignment([(40, 20)] * 4, 100, 80) is None
    assert alignment([(-1, 20), *points[1:]], 100, 80) is None
    assert alignment([points[0], points[1], (49, 21), points[3]], 100, 80) is None
    assert alignment([(100 - x, y) for x, y in [points[1], points[0], points[3], points[2]]], 100, 80)[
        'heading_deg'] == -target['heading_deg']


def test_missing_alignment_is_not_zero_error_and_native_px_are_used():
    row = dict(width=100, height=80, image='test-0.image', source_split='test', row=0, airport='A',
               corners_px=[[40, 20], [50, 20], None, [40, 70]], visible=[True, True, False, True])
    output = frame_result(row, [[0.43, 0.30], [0.5, 0.25], [0.3, 0.8], [0.4, 0.875]])
    assert output['corner_error_px'] == [5, 0, None, 0]
    assert output['truth_alignment'] is None and output['pred_alignment'] is not None
    assert output['offset_error_px'] is None and output['heading_error_deg'] is None
    assert math.isfinite(output['pred_alignment']['heading_deg'])
