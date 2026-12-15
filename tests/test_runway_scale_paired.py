# This checks that paired comparisons keep the same images,
# reject changed cohorts, and weight airports instead of frames.

from copy import deepcopy

import pytest

from scripts.runway_scale_paired import index, paired_summary


def row(number, airport):
    return dict(source_split='test', row=number, image=f'{number}.jpg', airport=airport,
                width=1024, height=1024, visible=[True] * 4, image_sha256=str(number),
                corners_px=[[0, 0], [1, 0], [0, 1], [1, 1]])


def prediction(target, shift):
    return {**target, 'truth_px': target['corners_px'],
            'pred_px': None if shift is None else [[x + shift, y] for x, y in target['corners_px']],
            'pred_alignment': None if shift is None else {}}


def test_airports_weighted_equally_and_missing_rows_not_given_zero_error():
    a, b, c = row(0, 'AA'), row(1, 'AA'), row(2, 'BB')
    full = [prediction(a, 5), prediction(b, 9), prediction(c, 1)]
    intermittent = [prediction(a, 2), prediction(b, None), prediction(c, 0)]
    result = paired_summary(index([a, b, c]), {'full': full, 'reference': intermittent}, repeats=100)
    assert result['common_scored_images'] == result['common_valid_geometry_images'] == 2
    assert result['overall']['full']['airport_macro_px_on_available'] == 4
    assert result['overall']['reference']['scored_images'] == 2
    assert result['paired_airport_macro_px'] == {'full': 3, 'reference': 1}


def test_cohort_identity_and_ground_truth_are_checked():
    actual = row(0, 'AA')
    correct = prediction(actual, 1)
    changed = deepcopy(correct)
    changed['truth_px'][0][0] = 999
    with pytest.raises(ValueError, match='ground truth differs'):
        paired_summary(index([actual]), {'a': [correct], 'b': [changed]})
    with pytest.raises(ValueError, match='exact cohort'):
        paired_summary(index([actual]), {'a': [correct], 'b': [prediction(row(1, 'AA'), 1)]})
