# These tests exercise heatmaps, augmentation, dataset guards,
# one small training run, and native-pixel geometry scoring.

import json
import math
from argparse import Namespace

import pytest
import torch
from PIL import Image

from runway_vit import RunwayKeypointViT, decode, expanded_splits, keypoint_loss, run, training_subset, transform
from scripts.lard_scale_data import CORNERS, sha256
from scripts.runway_geometry import alignment, frame_result


def test_independent_corner_heatmaps_and_masked_loss():
    logits = torch.full((1, 4, 2, 3), -50.0)
    for channel, (x, y) in enumerate([(0, 0), (2, 0), (0, 1), (2, 1)]):
        logits[0, channel, y, x] = 50
    expected = torch.tensor([[[1/6, 1/4], [5/6, 1/4], [1/6, 3/4], [5/6, 3/4]]])
    torch.testing.assert_close(decode(logits), expected)
    logits = torch.zeros_like(logits, requires_grad=True)
    visible = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
    points = torch.where(visible[..., None], expected, torch.nan)
    loss = keypoint_loss(logits, points, visible)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[visible].abs().sum() > 0
    assert not logits.grad[~visible].any()
    logits.grad = None
    keypoint_loss(logits, torch.full_like(points, torch.nan), ~torch.ones_like(visible)).backward()
    assert not logits.grad.any()


def test_flip_translation_swaps_labels_and_masks():
    image = torch.zeros(1, 1, 8, 8)
    image[0, 0, 1, 2] = 1
    points = torch.tensor([[[2.5/8, 1.5/8], [5.5/8, 1.5/8], [0.5/8, 7.5/8], [6.5/8, 7.5/8]]])
    masks = torch.tensor([[True, True, True, False]])
    im, target, visible = transform(image, points, masks, torch.tensor([True]), torch.tensor([[1/8, 0.]]))
    assert im[0, 0, 1, 6] == 1
    torch.testing.assert_close(target[0, 1], torch.tensor([6.5/8, 1.5/8]))
    assert visible.tolist() == [[True, True, False, False]]


def test_spatial_output_at_two_resolutions():
    torch.set_num_threads(1)
    for size in (320, 400):
        with torch.inference_mode():
            logits = RunwayKeypointViT(size)(torch.zeros(1, 3, size, size))
        assert logits.shape == (1, 4, size // 4, size // 4)
        assert torch.isfinite(logits).all()


@pytest.fixture
def cohort(tmp_path):
    cases = (("train", "A", 0), ("train", "A", 1), ("train", "B", 2), ("train", "B", 3),
             ("val", "C", 4), ("test", "D", 5))
    splits = {s: [] for s in ("train", "val", "test")}
    root = tmp_path / "images"
    root.mkdir()
    for split, airport, index in cases:
        path = root / f"{index}.png"
        im = Image.new("RGB", (60, 40), color=(40 * index, 0, 15))
        im.putpixel((20 + index, 15), (255, 255, 255))
        im.save(path)
        splits[split].append({"row": index, "source_split": split, "airport": airport, "image": path.name,
                              "width": 60, "height": 40, "image_sha256": sha256(path),
                              "corners_px": [[25, 15], [28, 15], [24, 23], [30, 23]], "visible": [True] * 4})
    return tmp_path / "inline.json", root, {"splits": splits, "corner_order": list(CORNERS)}


def test_expanded_rejects_leakage_and_bad_masks(cohort):
    manifest, root, payload = cohort
    train, val = payload["splits"]["train"], payload["splits"]["val"][0]
    manifest.write_text(json.dumps(payload))
    loaded = expanded_splits(manifest, root)
    subset = training_subset(loaded["train"], 2, 42)
    assert subset == training_subset(loaded["train"][::-1], 2, 42)
    assert {r["airport"] for r in subset} == {"A", "B"}
    val["airport"] = train[0]["airport"].lower()
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="multiple splits"):
        expanded_splits(manifest, root)
    val["airport"] = "C"
    val["visible"][0] = False
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="in-frame mask"):
        expanded_splits(manifest, root)
    val["visible"][0] = True
    (root / val["image"]).write_bytes((root / train[0]["image"]).read_bytes())
    val["image_sha256"] = train[0]["image_sha256"]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="leaks across splits"):
        expanded_splits(manifest, root)


def test_expanded_fit_and_eval_only_preserve_real_fit_baseline(cohort):
    manifest, root, payload = cohort
    manifest.write_text(json.dumps(payload))
    fit = manifest.parent / "fit"
    args = Namespace(manifest=manifest, image_root=root, output=fit, checkpoint=None, eval_split="val",
                     train_limit=2, image_size=40, epochs=2, batch_size=2, threads=1, seed=42, lr=0.001,
                     device="cpu", cache_images=False, no_augment=True)
    fit_report = run(args)
    assert fit_report["train_used"] == 2
    assert set(fit_report["scores"]) == {"val"}
    assert not (fit / "test_predictions.json").exists()
    args.train_limit = None
    args.checkpoint = fit / "best.pt"
    args.output = manifest.parent / "score-val"
    eval_report = run(args)
    assert fit_report["scores"] == eval_report["scores"]
    assert eval_report["train_used"] == 2
    assert (args.output / "val_predictions.json").read_bytes() == (fit / "val_predictions.json").read_bytes()
    args.eval_split = "test"
    args.output = manifest.parent / "score-test"
    test_report = run(args)
    assert set(test_report["scores"]) == {"test"}
    assert test_report["scores"]["test"]["model"]["visible_corners"] == 4
    with Image.open(args.output / "test-overview.png") as image:
        image.verify()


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
