import torch

from lard_subset import runway_box
from runway import RunwayDetector, SpatialRunwayDetector, paired_iou


def test_corner_conversion_and_clipping():
    row = dict(width=100, height=50, x_TL=-5, x_TR=70, x_BL=10, x_BR=80,
               y_TL=10, y_TR=12, y_BL=55, y_BR=50)
    assert runway_box(row) == [0, 0.2, 0.8, 1]
    assert runway_box(row | {"x_TL": None}) is None


def test_iou_known_overlap():
    first = torch.tensor([[0., 0., 0.5, 0.5], [0., 0., 0.5, 0.5]])
    second = torch.tensor([[0., 0., 0.5, 0.5], [0.25, 0., 0.75, 0.5]])
    torch.testing.assert_close(paired_iou(first, second), torch.tensor([1., 1 / 3]))


def test_detector_box_order_and_gradients():
    model = RunwayDetector()
    boxes = model(torch.randn(2, 3, 224, 224))
    assert boxes.shape == (2, 4)
    assert ((0 <= boxes) & (boxes <= 1)).all()
    assert (boxes[:, :2] <= boxes[:, 2:]).all()
    boxes.sum().backward()
    assert model.backbone.patches.projection.weight.grad is not None


def test_spatial_detector_outputs_ordered_boxes():
    model = SpatialRunwayDetector()
    boxes = model(torch.randn(2, 3, 448, 448))
    assert boxes.shape == (2, 4)
    assert ((0 <= boxes) & (boxes <= 1)).all()
    assert (boxes[:, :2] <= boxes[:, 2:]).all()
    boxes.sum().backward()
    assert model.features[0].weight.grad is not None
