import torch

from runway_geometry import frame_result, summarize
from runway_yolo_comparison import local_corner_order, score_box, summarize_available_corners


def test_box_iou_and_native_pixel_errors():
    score = score_box([0.125, 0, 0.625, 0.5], [0, 0, 0.5, 0.5], (80, 40))
    assert score['iou'] == 0.6
    assert score['edge_mae_px'] == 5
    assert score['center_error_px'] == 10
    assert score_box(None, [0, 0, 0.5, 0.5], (80, 40)) == {
        'box': None, 'iou': 0, 'edge_mae_px': None, 'center_error_px': None,
    }


def test_pose_order_and_missing_predictions():
    raw = torch.tensor([[4, 2], [6, 2], [8, 9], [2, 9]])
    local = local_corner_order(raw)
    assert local.tolist() == [[4, 2], [6, 2], [2, 9], [8, 9]]
    row = dict(image='x', source_split='test', row=0, airport='A', width=10, height=10,
               visible=[True] * 4, corners_px=local.tolist())
    exact = frame_result(row, [[x / 10, y / 10] for x, y in local.tolist()])
    assert exact['pred_alignment'] is not None
    missing = dict(exact, pred_px=None, corner_error_px=[None] * 4, pred_alignment=None,
                   offset_error_px=None, heading_error_deg=None, endpoint_error_px=None)
    result = summarize_available_corners(summarize, [exact, missing])
    assert result['alignment_target_valid'] == 2 and result['alignment_prediction_valid'] == 1
    assert result['corner_px']['count'] == 4 and result['corner_px']['mean'] == 0
    assert missing['visible'] == [True] * 4
