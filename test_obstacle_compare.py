import pytest

from obstacle_compare import matched_budgets


def test_budgets_count_frames_not_boxes_and_take_score_ties_together():
    truth = dict(label='aircraft', box=[1, 1, 5, 6])
    hit = {**truth, 'score': 0.5}
    frames = [dict(ground_truth=[truth], predictions=[hit]),
              dict(ground_truth=[], predictions=[hit, {**hit, 'score': 0.4}]),
              dict(ground_truth=[], predictions=[hit])]
    scored = matched_budgets(frames, (0, 1, 2))
    assert scored['0']['matches'] == scored['1']['matches'] == 0
    assert scored['2']['matches'] == 1
    assert scored['2']['false_detections'] == 2
    assert scored['2']['empty_frames_with_predictions'] == 2
    assert scored['2']['threshold'] == 0.5


def test_budget_selection_keeps_one_to_one_matches_and_disallows_missing_populations():
    label = dict(label='person', box=[1, 1, 5, 6])
    frames = [dict(ground_truth=[label], predictions=[{**label, 'score': 0.9}, {**label, 'score': 0.8}]),
              dict(ground_truth=[], predictions=[])]
    zero = matched_budgets(frames, (0,))['0']
    assert zero['threshold'] == 0.9
    assert zero['matches'] == 1
    assert zero['recall'] == 1
    assert zero['false_detections'] == 0
    with pytest.raises(ValueError, match='positive and empty-label'):
        matched_budgets(frames[:1], (0,))
