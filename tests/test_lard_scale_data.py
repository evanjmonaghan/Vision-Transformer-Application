# These checks cover airport selection, duplicate downloads,
# image verification, and pinned manifest data.

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from scripts import lard_scale_data as data


class LardScaleTests(unittest.TestCase):
    def test_native_corner_order_and_bounds(self):
        good = [[1, 1], [4, 1], [0, 7], [6, 7]]
        self.assertTrue(data.corners_valid(good, 8, 8))
        self.assertFalse(data.corners_valid([good[0], good[1], good[3], good[2]], 8, 8))
        self.assertFalse(data.corners_valid([*good[:3], [8, 7]], 8, 8))
        self.assertFalse(data.corners_valid([*good[:3], good[2]], 8, 8))

    def test_airport_selection_respects_quota_and_exclusions(self):
        pool = {a: [None] * n for a, n in {'ANCH': 2, 'EXCL': 3, 'SMAL': 1, 'ONLY': 2}.items()}
        with patch.object(data, 'TARGETS', {'train': (2, 2)}):
            self.assertEqual(data.choose_airports(pool, 'train', {'ANCH'}, {'EXCL'}), ['ANCH', 'ONLY'])
            with self.assertRaisesRegex(ValueError, 'Insufficient airports'):
                data.choose_airports(pool, 'train', {'ANCH'}, {'EXCL', 'ONLY'})

    def test_candidate_selection_skips_duplicate_jpeg_identity(self):
        same_sha = 'f' * 64
        catalogs = {'AAAA': {'train.jpg': (same_sha, 20)},
                    'BBBB': {'dup.jpg': (same_sha, 20), 'unique.jpg': ('3' * 64, 20)}}
        pools = {'train': {'AAAA': [{'source_image': 'train.jpg'}]},
                 'test': {'BBBB': [{'source_image': 'dup.jpg'}, {'source_image': 'unique.jpg'}]}}
        with (patch.object(data, 'TARGETS', {'train': (1, 1), 'test': (1, 1)}),
              patch.object(data, 'priority', side_effect=lambda kind, value: value)):
            selected = data.candidate_plan(pools, {'train': ['AAAA'], 'test': ['BBBB']}, catalogs)
        self.assertEqual(selected['test'][0]['source_image'], 'unique.jpg')

    def test_readback_rejects_wrong_hash_dimensions_and_labels(self):
        with tempfile.TemporaryDirectory(prefix='hermes-verify-') as temp:
            root = Path(temp)
            path = root / 'example.jpg'
            stream = io.BytesIO()
            Image.new('RGB', (8, 8), color='gray').save(stream, 'JPEG')
            payload = stream.getvalue()
            path.write_bytes(payload)
            row = dict(image=path.name, image_bytes=len(payload), image_sha256=data.digest(payload),
                       corners_px=[[1, 1], [5, 1], [1, 5], [5, 5]], width=8, height=8, visible=[True] * 4)
            self.assertRegex(data.verify_image(root, row), '^[0-9a-f]{64}$')
            with self.assertRaisesRegex(ValueError, 'format/size'):
                data.verify_image(root, dict(row, width=9))
            with self.assertRaisesRegex(ValueError, 'Bad keypoints'):
                data.verify_image(root, dict(row, corners_px=[[1, 1]] * 4))
            path.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, 'checksum'):
                data.verify_image(root, row)

    def test_pinned_csv_rejects_corruption(self):
        with tempfile.TemporaryDirectory(prefix='hermes-verify-') as temp:
            root = Path(temp)
            data.atomic(root / 'source' / 'metadata_arcgis_train.csv', b'image;airport\n')
            with self.assertRaisesRegex(ValueError, 'CSV blob mismatch'):
                data.load_csv(root, 'train')

    def test_manifest_must_match_pinned_bytes(self):
        payload = b'{"splits": {}}\n'
        with patch.object(data, 'MANIFEST_SHA256', data.digest(payload)):
            self.assertEqual(data.checked_manifest(payload), {})
            with self.assertRaisesRegex(ValueError, 'differs from the reported cohort'):
                data.checked_manifest(payload.rstrip())


if __name__ == '__main__':
    unittest.main()
