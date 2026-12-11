import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.local_ai import EmbeddingMatch
from auction_tycoon.settlement import segment_settlement_items, SettlementItem
from tools.review_settlement_labels import compare_row, latest_rows, REGRESSION_GOLD, write_blind_review


class Embedder:
    def match_crop(self, crop, grade, width, height, **kwargs):
        return EmbeddingMatch(105000, '日用服饰', grade, 0.83, 0.05)


class ReviewTests(unittest.TestCase):
    def test_diagnostics_preserve_decision_and_capture_candidates(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[290:338, 888:935] = (180, 180, 180)
        candidates = [('音像文件', 460000, 18, 24), ('日用服饰', 105000, 17, 25)]
        with patch('auction_tycoon.settlement._classify_settlement_grade', return_value='S'), \
             patch('auction_tycoon.settlement._atlas_matches', side_effect=lambda *a, **k: iter(candidates)):
            baseline = segment_settlement_items(image, embedder=Embedder())
            diagnostics = []
            observed = segment_settlement_items(image, embedder=Embedder(), diagnostics=diagnostics)
        self.assertEqual(baseline, observed)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]['sift_candidates'][0]['support'], 18)
        self.assertEqual(diagnostics[0]['sift_candidates'][1]['total'], 25)
        self.assertEqual(diagnostics[0]['r1']['margin'], 0.05)
        self.assertEqual(diagnostics[0]['pre_reconciliation']['price'], observed[1][0].price)

    def test_priority_and_gold_are_separate_from_original_labels(self):
        old = [{'row': 1, 'col': 0, 'grade': 'S', 'category': '音像文件', 'price': 460000}]
        cur = (SettlementItem(1, 0, 1, 2, 'S', '日用服饰', 105000, 0.9, False),)
        item = compare_row('20261206_152249', old, cur, [])[0]
        self.assertTrue(item['changed'])
        self.assertTrue(item['review_priority'])
        self.assertFalse(item['status_suspect'])
        self.assertEqual(item['original']['price'], 460000)
        self.assertEqual(item['independent_gold']['price'], 105000)
        self.assertEqual(item['gold_role'], 'regression_only')
        other = compare_row('unknown', old, cur, [])[0]
        self.assertIsNone(other['independent_gold'])
        self.assertEqual(len(REGRESSION_GOLD), 2)
        self.assertTrue(compare_row('unknown', old, (SettlementItem(1, 0, 1, 2, 'S', '音像文件', 460000, 0.1, True),), [])[0]['status_suspect'])

    def test_latest_duplicate_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'dataset.jsonl'
            path.write_text('\n'.join(json.dumps(x) for x in ({'stamp': 'a', 'n': 1}, {'stamp': 'a', 'n': 2})), encoding='utf-8')
            self.assertEqual(latest_rows(path)['a']['n'], 2)

    def test_blind_queue_hides_answers_and_excludes_regression_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            records = [
                {'stamp': 'a', 'row': 0, 'col': 0, 'review_priority': True, 'independent_gold': None,
                 'current': {'width': 1, 'height': 2, 'price': 123}, 'original': {'price': 456}},
                {'stamp': 'b', 'row': 0, 'col': 0, 'review_priority': False, 'independent_gold': None,
                 'current': {'width': 1, 'height': 1, 'price': 900000}, 'original': {}},
                {'stamp': 'c', 'row': 0, 'col': 0, 'review_priority': True, 'independent_gold': {'price': 5},
                 'current': {'width': 1, 'height': 1, 'price': 5}, 'original': {}},
            ]
            source, blind = tmp / 'source.jsonl', tmp / 'blind.jsonl'
            source.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            counts = write_blind_review(source, blind, tmp)
            self.assertEqual(counts['blind_review_items'], 2)
            results = [json.loads(s) for s in blind.read_text(encoding='utf-8').splitlines()]
            self.assertEqual({r['stamp'] for r in results}, {'a', 'b'})
            self.assertTrue(all('original' not in r and 'current' not in r and 'review_priority' not in r for r in results))
            self.assertTrue(all(r['human_price'] is None for r in results))


if __name__ == '__main__':
    unittest.main()
