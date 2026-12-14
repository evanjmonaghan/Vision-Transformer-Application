import pytest

from obstacle_data import parse_boxes
from obstacle_detection import cap_predictions, evaluate, interpolated_ap, iou, match_frame


def gt(label="aircraft", box=(0, 0, 10, 10)):
    return dict(label=label, box=box)


def pred(score, label="aircraft", box=(0, 0, 10, 10)):
    return {**gt(label, box), "score": score}


def test_yolo_scaling_non_square_and_empty():
    box, = parse_boxes("2 0.25 0.50 0.50 0.50\n", 200, 100)
    assert box == {"label": "ground_vehicle", "box": [0, 25, 100, 75]}
    assert parse_boxes("\n", 200, 100) == []


@pytest.mark.parametrize("label", ["0 0.0 0.0 0.5 0.5", "3 0.5 0.5 0.5 0.5", "2 0.5 0.5 nan 0.5",
                                   "0 0.5 0.5 0.0 0.5"])
def test_malformed_labels_fail_closed(label):
    with pytest.raises(ValueError):
        parse_boxes(label, 200, 100)


def test_iou_and_class_aware_confidence_ordered_one_to_one_matching():
    labels = [gt(), gt("person")]
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (0, 0, 5, 10)) == 0.5
    ranked, missed = match_frame(labels, [pred(0.4), pred(0.9, "ground_vehicle"), pred(0.8, box=(0, 0, 5, 10))])
    assert [p["match_index"] for p in ranked] == [None, 0, None]
    assert ranked[1]["match_iou"] == 0.5
    assert missed == [1]


def test_match_falls_back_to_next_best_unused_box():
    ranked, missed = match_frame([gt(), gt(box=(2, 0, 12, 10))], [pred(0.9), pred(0.8)])
    assert [p["match_index"] for p in ranked] == [0, 1]
    assert missed == []


def test_ap_counts_unattained_recall_and_empty_predictions():
    # A false positive before one match yields precision one half through recall one half
    matches = [{"score": 0.9, "match_index": None}, {"score": 0.8, "match_index": 0}]
    assert interpolated_ap(matches, 2) == pytest.approx(0.5 * 51 / 101)
    assert interpolated_ap([], 2) == 0
    assert interpolated_ap(matches, 0) is None


def test_dataset_metrics_include_negative_frames_and_separate_ap_from_score_threshold():
    frames = [dict(frame_id="p", ground_truth=[gt()], predictions=[pred(0.24)]),
              dict(frame_id="n", ground_truth=[], predictions=[pred(0.25)]),
              dict(frame_id="n2", ground_truth=[], predictions=[])]
    scores, points = evaluate(frames)
    assert scores["ap50"] == pytest.approx(0.5)
    assert scores["map50_95"] == pytest.approx(0.5)
    assert (scores["tp"], scores["fp"], scores["fn"]) == (0, 1, 1)
    assert scores["negative_frame_false_alarm_rate"] == 0.5
    assert scores["per_class"]["person"]["ap50"] is None
    assert points["p"]["missed_gt_indices"] == [0]
    assert points["n"]["fp"] == 1


def test_cap_is_per_class_and_keeps_highest_scores_first():
    predictions = [pred(i / 101) for i in range(101)] + [pred(0.01, "person")]
    kept = cap_predictions(predictions)
    assert len(kept) == 101
    assert kept[0]["score"] == 100 / 101
    assert all(p["score"] > 0 for p in kept)
    assert any(p["label"] == "person" for p in kept)
