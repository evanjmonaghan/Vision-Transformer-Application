from obstacle_tiles import map_box, merge, tile_windows


def test_full_coverage_at_edges():
    windows = tile_windows(1920, 1080)
    assert len(windows) == 8
    assert (0, 0, 640, 640) in windows
    assert (1280, 440, 1920, 1080) in windows
    for x in range(1920):
        for y in (0, 639, 640, 1079):
            assert any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in windows)
    assert tile_windows(100, 200) == [(0, 0, 100, 200)]


def test_prediction_box_maps_to_full_image_and_clips():
    assert map_box([10, -2, 700, 20], (480, 440, 1120, 1080)) == [490, 440, 1120, 460]


def test_merge_keeps_strongest_box_without_suppressing_another_class():
    entries = [
        dict(box=[10, 10, 20, 20], score=0.5, label="aircraft"),
        dict(box=[10, 10, 20, 20], score=0.7, label="aircraft"),
        dict(box=[10, 10, 20, 20], score=0.6, label="ground_vehicle"),
    ]
    assert {p["score"] for p in merge(entries)} == {0.6, 0.7}
    assert merge([]) == []
