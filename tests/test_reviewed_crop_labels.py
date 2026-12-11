import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from auction_tycoon.revealed_matcher import collect_reconciled_crops, load_incremental_atlas
from tools.train_local_ai import load_r1_settlement_samples


STAMP = '20261211_101010'


class TestReviewedCropLabels(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        (self.data / 'settlements').mkdir()
        (self.data / 'review').mkdir()
        self.labels = self.data / 'review' / 'recognition_labels_20261211.jsonl'
        pixels = np.random.default_rng(10).integers(0, 255, (96, 142, 3), dtype=np.uint8)
        ok, png = cv2.imencode('.png', pixels)
        self.assertTrue(ok)
        self.png = png.tobytes()

    def _archive(self, entries):
        path = self.data / 'settlements' / 'dataset.jsonl'
        crops = {}
        items = []
        with path.open('w', encoding='utf-8') as stream:
            for col, price in entries:
                item = {'row': 0, 'col': col, 'grade': 'S', 'category': '战术装备', 'price': price,
                        'width': 3, 'height': 2, 'ambiguous': False}
                crop = self.data / 'crops' / f'S_战术装备_3x2_{price}' / f'{STAMP}_r0c{col}.png'
                crop.parent.mkdir(parents=True, exist_ok=True)
                crop.write_bytes(self.png)
                items.append(item)
                crops[col, price] = crop
            stream.write(json.dumps({'stamp': STAMP, 'reconciled': True, 'residual': 0, 'items': items}) + '\n')
        return crops

    def _write_reviews(self, *items, path=None):
        with (path or self.labels).open('w', encoding='utf-8') as stream:
            for col, price in items:
                stream.write(json.dumps({'stamp': STAMP, 'row': 0, 'col': col, 'width': 3, 'height': 2,
                                         'human_grade': 'S', 'human_category': '战术装备', 'human_price': price,
                                         'evidence': 'Independently compared with the in-game card'}) + '\n')

    def test_shared_uses_keep_the_old_pixels_apply_corrected_labels_and_veto_unknown_values(self):
        crops = self._archive([(1, 170_000), (2, 170_000), (3, 170_000), (4, 170_000)])
        self._write_reviews((1, 155_000), (2, None), (4, 12))
        expected = [
            (crops[1, 170_000], 'S', '战术装备', 3, 2, 155_000),
            (crops[3, 170_000], 'S', '战术装备', 3, 2, 170_000),
        ]

        self.assertEqual(list(collect_reconciled_crops(self.data)), expected)
        self.assertEqual([reference for reference, _ in load_r1_settlement_samples(self.data)], expected)
        atlas = load_incremental_atlas(self.data)
        self.assertEqual(atlas.prices.tolist(), [155_000, 170_000])
        self.assertEqual(len(atlas.source_paths), 2)
        self.assertEqual(len(collect_reconciled_crops(self.data, apply_reviews=False)), 4)
        self.assertTrue(all(crop.read_bytes() == self.png for crop in crops.values()))

    def test_cache_rebuilds_when_only_the_review_changes_and_reuses_current_file(self):
        self._archive([(1, 170_000)])
        old = load_incremental_atlas(self.data)
        self.assertEqual(old.prices.tolist(), [170_000])
        self._write_reviews((1, 155_000))
        updated = load_incremental_atlas(self.data)
        self.assertEqual(updated.source_paths.tolist(), old.source_paths.tolist())
        self.assertNotEqual(updated.manifest_sig, old.manifest_sig)
        self.assertEqual(updated.prices.tolist(), [155_000])

        with patch('auction_tycoon.revealed_matcher._build_incremental_atlas', side_effect=AssertionError):
            self.assertEqual(load_incremental_atlas(self.data).prices.tolist(), [155_000])

    def test_conflicting_current_review_blocks_older_confirmation_and_other_cells_remain_available(self):
        crops = self._archive([(1, 170_000), (2, 170_000), (3, 170_000)])
        self._write_reviews((1, 155_000), (2, 155_000))
        self._write_reviews((1, 170_000), (1, 155_000), (1, 170_000),
                            path=self.labels.with_name('recognition_labels.jsonl'))
        effective = collect_reconciled_crops(self.data)
        self.assertEqual([(row[0], row[-1]) for row in effective],
                         [(crops[2, 170_000], 155_000), (crops[3, 170_000], 170_000)])

    def test_latest_settlement_replaces_old_cells_and_failed_revision_vetoes_all(self):
        crops = self._archive([(1, 170_000), (2, 170_000), (3, 170_000)])
        dataset = self.data / 'settlements' / 'dataset.jsonl'
        old = json.loads(dataset.read_text(encoding='utf-8'))
        revised = dict(old, items=[dict(old['items'][0], ambiguous=True),
                                   dict(old['items'][1], price=155_000)])
        new_crop = crops[2, 170_000].parent.with_name('S_战术装备_3x2_155000') / crops[2, 170_000].name
        new_crop.parent.mkdir(parents=True)
        new_crop.write_bytes(self.png)
        with dataset.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(revised) + '\n')
        self.assertEqual(collect_reconciled_crops(self.data), ((new_crop, 'S', '战术装备', 3, 2, 155_000),))
        self.assertEqual([reference for reference, _ in load_r1_settlement_samples(self.data)],
                         [(new_crop, 'S', '战术装备', 3, 2, 155_000)])
        for invalid in (dict(revised, reconciled=False), dict(revised, residual=None),
                        {key: value for key, value in revised.items() if key != 'residual'}):
            with self.subTest(revision=invalid):
                dataset.write_text(json.dumps(old) + '\n' + json.dumps(invalid) + '\n', encoding='utf-8')
                self.assertEqual(collect_reconciled_crops(self.data), ())


if __name__ == '__main__':
    unittest.main()
