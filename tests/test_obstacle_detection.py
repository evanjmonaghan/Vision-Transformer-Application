import pytest

from obstacle_detection import score_frames


def test_obstacles_use_class_and_iou_and_only_count_each_label_once():
    plane = {'label': 'aircraft', 'box': [0, 0, 10, 10]}
    vehicle = {'label': 'ground_vehicle', 'box': [20, 20, 30, 30]}
    frames = [
        {'frame_id': 'a', 'ground_truth': [plane], 'predictions': [
            {**plane, 'label': 'person', 'score': 0.99},
            {**plane, 'box': [8, 8, 10, 10], 'score': 0.90},
            {**plane, 'score': 0.70}, {**plane, 'score': 0.60}]},
        {'frame_id': 'b', 'ground_truth': [vehicle], 'predictions': [{**vehicle, 'score': 0.10}]},
        {'frame_id': 'c', 'ground_truth': [], 'predictions': [{**plane, 'score': 0.50}]},
    ]
    scores = score_frames(frames)
    assert (scores['tp'], scores['fp'], scores['fn'], scores['empty_frames_flagged']) == (1, 4, 1, 1)
    assert scores['ap50_by_class'] == pytest.approx({'aircraft': 0.5, 'ground_vehicle': 1.0})
    assert scores['ap50'] == pytest.approx(0.75)
    assert score_frames(frames, score=0.05)['ap50'] == scores['ap50']


def test_duplicate_frames_are_rejected():
    frame = {'frame_id': 'a', 'ground_truth': [], 'predictions': []}
    with pytest.raises(ValueError, match='unique frames'):
        score_frames([frame, frame])
