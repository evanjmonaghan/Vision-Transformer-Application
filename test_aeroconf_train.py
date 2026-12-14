import json

import pytest
import torch

from aeroconf_train import (BATCH, SCALES, anchor_layout, batches, build_model, checked_test, load_detector,
                            loss_for, make_targets, targets_for)
from aeroconf_train_data import CLASS_MAP, class_map, development_split, mapped_labels
from obstacle_data import CLASSES


def test_publisher_class_grouping_and_ignored_boxes():
    raw_groups = '\n'.join(f'  {i}: {"none" if key is None else key} # comment' for i, key in enumerate(CLASS_MAP))
    groups = class_map(raw_groups.encode())
    labels, counts = mapped_labels(b'1 .5 .5 .2 .2\n13 .5 .5 .2 .2\n10 .5 .5 .2 .2\n19 .5 .5 .2 .2\n', 100, 50, groups)
    assert [item['label'] for item in labels] == list(CLASSES)
    assert sum(counts.values()) == 4
    assert labels[0]['box'] == [40, 20, 60, 30]
    with pytest.raises(ValueError):
        mapped_labels(b'19 .5 .5 nan .2\n', 100, 50, groups)
    with pytest.raises(ValueError):
        class_map(raw_groups.replace('  13: 1', '  13: 2').encode())


def test_grouped_split_and_batch_remainder_cover_every_frame():
    frames = [{'source_video_url': str(i // 4), 'frame_id': i} for i in range(800)]
    fit, dev = development_split(frames)
    assert fit and dev and len(fit) + len(dev) == len(frames)
    assert {f['source_video_url'] for f in fit}.isdisjoint(f['source_video_url'] for f in dev)
    for n in (BATCH, BATCH + 1, 3 * BATCH + 2):
        ids = list(range(n))
        chunks = batches(ids)
        assert all(len(part) > 1 for part in chunks)
        assert [i for part in chunks for i in part] == ids


def test_empty_frames_produce_classifier_gradient():
    cls = torch.zeros((1, 9, 4), requires_grad=True)
    box = torch.zeros((1, 9, 4), requires_grad=True)
    c, b = loss_for(dict(cls_logits=cls, bbox_regression=box), torch.zeros(1, 9, dtype=torch.long), torch.zeros_like(box))
    assert c > 0 and b == 0
    (c + b).backward()
    assert torch.count_nonzero(cls.grad.abs().sum(2)) == 3
    assert not torch.count_nonzero(box.grad)


def test_checkpoint_reloads_and_coordinate_layout_is_consistent(tmp_path):
    torch.set_num_threads(2)
    model = build_model(False).to(memory_format=torch.channels_last).eval()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    frames = [dict(width=1920, height=1080, ground_truth=[dict(label='aircraft', box=[150, 150, 175, 195])]),
              dict(width=1920, height=1080, ground_truth=[])]
    assert targets_for(frames[0])[0][0, 0].item() == 25.0
    with torch.inference_mode():
        features = list(model.backbone(torch.zeros(1, 3, 320, 320)).values())
        anchors = anchor_layout(model, features)
        labels, targets = make_targets(model, frames, anchors)
        assert labels.shape == (2, 3234) and targets.shape == (2, 3234, 4)
        assert labels[0].count_nonzero() >= 1 and labels[1].count_nonzero() == 0
        path = tmp_path / 'model.pt'
        torch.save(dict(state_dict=model.state_dict(), configuration={'anchor_scales': SCALES}, classes=CLASSES), path)
        loaded = load_detector(path)
        x = [torch.zeros(3, 100, 180)]
        a, b = model(x)[0], loaded(x)[0]
        for key in a:
            assert torch.equal(a[key], b[key])


def test_evaluation_cohort_identity_requires_exact_payloads():
    test = dict(frame_id='A', image_sha256='image', label_sha256='label', ground_truth=[])
    baseline = json.loads(json.dumps(test))
    checked_test([{'image_sha256': 'another'}], [test], [baseline])
    with pytest.raises(ValueError, match='Identical'):
        checked_test([{'image_sha256': 'image'}], [test], [baseline])
    with pytest.raises(ValueError, match='cohort'):
        checked_test([], [test], [dict(baseline, label_sha256='different')])
