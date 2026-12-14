import unittest
from copy import deepcopy

from runway_scale_references import compare, outcome, verify_frame


def fixture():
    truth = [[20, 10], [40, 10], [10, 50], [50, 50]]
    rows = [dict(image=f"{i}.jpg", source_split="test", row=i, airport="A" if i < 2 else "B",
                 width=100, height=100, visible=[True] * 4, corners_px=truth, image_sha256=str(i))
            for i in range(3)]
    shifted = [[(x + 10) / 100, y / 100] for x, y in truth]
    correct = [[x / 100, y / 100] for x, y in truth]
    crossed = [correct[i] for i in (0, 1, 3, 2)]
    methods = {
        "yolo_pose": [dict(outcome(r, p), confidence=0.8 if p else None, candidates=int(p is not None))
                      for r, p in zip(rows, (correct, None, correct), strict=True)],
        "spatial_cnn": [outcome(r, p) for r, p in zip(rows, (shifted, shifted, crossed), strict=True)],
        "train_mean": [outcome(r, correct) for r in rows],
    }
    return rows, methods


class MatchedReferencesTest(unittest.TestCase):
    def test_corner_and_geometry_masks_are_paired_not_model_specific(self):
        rows, methods = fixture()
        result = compare(rows, methods)
        self.assertEqual(result["overall"]["yolo_pose"]["emitted"], 2)
        self.assertEqual(result["overall"]["spatial_cnn"]["emitted"], 3)
        corners = result["on_common_emitted_corners"]
        self.assertEqual(corners["ids"], [["test", 0], ["test", 2]])
        self.assertEqual(corners["scores"]["spatial_cnn"]["corner_px"]["mean"], 15)
        aligned = result["on_common_valid_alignment"]
        self.assertEqual(aligned["ids"], [["test", 0]])
        self.assertEqual(aligned["scores"]["spatial_cnn"]["offset_px"]["mean"], 10)
        self.assertIsNone(methods["yolo_pose"][1]["pred_px"])
        self.assertEqual(methods["yolo_pose"][1]["corner_error_px"], [None] * 4)

    def test_swapped_identity_or_tampered_native_errors_fail(self):
        rows, methods = fixture()
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_frame(rows[0], methods["spatial_cnn"][1])
        changed = deepcopy(methods["spatial_cnn"][0])
        changed["heading_error_deg"] = 3
        with self.assertRaisesRegex(ValueError, "Metric mismatch"):
            verify_frame(rows[0], changed)

    def test_no_yolo_detections_remains_empty_not_zero_error(self):
        rows, methods = fixture()
        methods["yolo_pose"] = [dict(outcome(r, None), confidence=None, candidates=0) for r in rows]
        result = compare(rows, methods)
        self.assertEqual(result["overall"]["yolo_pose"]["emitted"], 0)
        self.assertEqual(result["on_common_emitted_corners"]["ids"], [])
        self.assertIsNone(result["on_common_emitted_corners"]["scores"]["spatial_cnn"]["corner_px"]["mean"])


if __name__ == "__main__":
    unittest.main()
