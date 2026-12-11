from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from auction_tycoon.catalog_geometry import CatalogGeometryMatch, _support, verify_catalog_geometry
from auction_tycoon.local_ai import EmbeddingMatch
from auction_tycoon.revealed_matcher import _match_atlas_arrays
from auction_tycoon.screen import Text
from auction_tycoon.settlement import SettlementItem, SettlementSummary, parse_settlement_summary, reconcile_settlement
from auction_tycoon.valuation import load_catalog
from tools.evaluate_recognition_confidence import FixedThreshold, VisualEvidence


def _candidate_atlas(rotated_price, *, exact_price=1_200_000, exact_support=9):
    def match(_crop, _grade, width, height, **_kwargs):
        return {
            (1, 2): [('音像文件', exact_price, exact_support, 10), ('收藏纪念', 1_400_000, 5, 10),
                     ('音像文件', 1_300_000, 3, 5)],
            (2, 1): [('珠宝饰品', rotated_price, 9, 11)],
            (1, 1): [('日用服饰', 500, 20, 22)],
        }.get((width, height), ())

    return match


class TestSettlementPriceConflicts(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name('fixtures') / 'settlement_horizontal_seam.npz'
        with np.load(path) as fixture:
            self.image = fixture['image']

    def _read(self, match, *, embedder=None, total=1_200_500, geometry=None):
        texts = [Text('满载而归', 959, 237), Text(str(total), 516, 498), Text('700000', 733, 498)]
        diagnostics = []
        with patch('auction_tycoon.settlement._atlas_matches', side_effect=match), \
             patch('auction_tycoon.settlement.verify_catalog_geometry', return_value=geometry), \
             patch('auction_tycoon.settlement._classify_settlement_grade', return_value='S'):
            parsed = parse_settlement_summary(texts, self.image, embedder=embedder, diagnostics=diagnostics)
        self.assertTrue(parsed.ready)
        checked = reconcile_settlement(parsed, load_catalog())
        return diagnostics[0], checked

    def test_dispute_triggers_r1_and_survives_zero_residual(self):
        embedder = Mock()
        embedder.match_crop.side_effect = lambda _crop, _grade, _w, _h, *, min_similarity, **_kwargs: (
            EmbeddingMatch(1_300_000, '音像文件', 'S', .6055, .1152) if min_similarity < 0 else None
        )
        diag, checked = self._read(_candidate_atlas(980_000), embedder=embedder)
        self.assertTrue(checked.reconciled)
        self.assertEqual(checked.residual, 0)
        self.assertEqual(checked.items[0].price, 1_200_000)
        self.assertTrue(checked.items[0].ambiguous)
        self.assertTrue(diag['sift_price_conflict'])
        self.assertTrue(diag['r1_attempted'])
        self.assertFalse(diag['r1_used'])
        self.assertEqual(diag['r1']['price'], 1_300_000)
        self.assertIsNone(FixedThreshold().decision(VisualEvidence.from_export(diag)))
        historical = {key: value for key, value in diag.items() if key != 'sift_price_conflict'}
        self.assertEqual(FixedThreshold().decision(VisualEvidence.from_export(historical)), (1_200_000, '音像文件'))

    def test_r1_can_corroborate_the_exact_label_and_does_not_promote_a_different_label(self):
        for category, price, ambiguous in (('音像文件', 1_200_000, False), ('收藏纪念', 1_300_000, True)):
            with self.subTest(price=price):
                embedder = Mock()
                embedder.match_crop.return_value = EmbeddingMatch(price, category, 'S', .94, .24)
                diag, checked = self._read(_candidate_atlas(980_000), embedder=embedder)
                self.assertEqual(checked.items[0].price, 1_200_000)
                self.assertEqual(checked.items[0].ambiguous, ambiguous)
                self.assertEqual(diag['r1_used'], not ambiguous)
                expected = None if ambiguous else (1_200_000, '音像文件')
                self.assertEqual(FixedThreshold().decision(VisualEvidence.from_export(diag)), expected)

    def test_equal_price_and_stronger_or_low_value_exact_matches_keep_their_confirmation(self):
        for rotated, price, support in ((1_200_000, 1_200_000, 9), (980_000, 1_200_000, 10),
                                        (460_000, 300_000, 9)):
            with self.subTest(rotated=rotated, price=price, support=support):
                diag, checked = self._read(_candidate_atlas(rotated, exact_price=price, exact_support=support),
                                           total=price + 500)
                self.assertEqual(checked.items[0].price, price)
                self.assertFalse(checked.items[0].ambiguous)
                self.assertFalse(diag['sift_price_conflict'])
                self.assertFalse(diag['r1_attempted'])

    def test_non_degenerate_catalog_match_resolves_the_conflict_through_settlement(self):
        verification = CatalogGeometryMatch('音像文件', 1_300_000, 9, 10, 0)
        diag, checked = self._read(_candidate_atlas(980_000), geometry=verification, total=1_300_500)
        self.assertTrue(diag['catalog_geometry_attempted'])
        self.assertEqual(checked.items[0].price, 1_300_000)
        self.assertFalse(checked.items[0].ambiguous)
        self.assertEqual(FixedThreshold().decision(VisualEvidence.from_export(diag)), (1_300_000, '音像文件'))
        embedder = Mock()
        embedder.match_crop.return_value = EmbeddingMatch(980_000, '珠宝饰品', 'S', .94, .24)
        diag, checked = self._read(_candidate_atlas(980_000), embedder=embedder, geometry=verification)
        self.assertEqual(checked.items[0].price, 1_200_000)
        self.assertTrue(checked.items[0].ambiguous)
        self.assertIsNone(FixedThreshold().decision(VisualEvidence.from_export(diag)))

    def test_affine_support_discards_collapsed_reference_points(self):
        source = np.array([[0, 0], [20, 0], [0, 20], [20, 20], [10, 5], [4, 12]], dtype=np.float32)
        collapsed = np.repeat([[9.51, 62.58]], len(source), axis=0).astype(np.float32)
        self.assertEqual(_support(source, collapsed), 0)
        valid = source @ np.array([[.9, -.2], [.1, .8]], dtype=np.float32) + 15
        self.assertEqual(_support(source, valid), len(source))

    def test_crop_retries_require_two_agreeing_views_and_no_dissent(self):
        match = CatalogGeometryMatch('音像文件', 1_300_000, 9, 10, 0)
        other = replace(match, price=1_200_000)
        for votes, expected in (([match], None), ([match, match], match), ([match, match, other], None)):
            with self.subTest(votes=votes), patch('auction_tycoon.catalog_geometry._match_geometry',
                      side_effect=[None, *votes, *([None] * (6 - len(votes)))]):
                self.assertEqual(verify_catalog_geometry(self.image, 'S', 2, 3), expected)

    def test_repeated_sift_locations_cannot_inflate_geometric_support(self):
        locations = np.repeat(np.float32([[1, 1], [10, 1], [1, 10]]), 3, axis=0)
        descriptors = np.eye(len(locations), dtype=np.float32)
        arrays = (descriptors, locations, [0, len(locations)], np.array(['S']),
                  ['音像文件'], np.array([[2, 3, 6]]), [1_300_000])
        points = [Mock(pt=point) for point in locations]
        with patch('auction_tycoon.revealed_matcher.cv2.SIFT_create') as sift:
            sift.return_value.detectAndCompute.return_value = points, descriptors
            hits = list(_match_atlas_arrays(self.image, arrays, 'S', 2, 3, 6, 3))
        self.assertEqual(hits, [('音像文件', 1_300_000, 3, 9)])

    def test_missing_price_reconciles_only_with_a_complete_catalog_assignment(self):
        item = SettlementItem(0, 0, 1, 1, 'C')
        summary = SettlementSummary('won', 500, None, None, None, (), (item,), 1, (), True)
        solved = reconcile_settlement(summary, load_catalog())
        self.assertTrue(solved.reconciled)
        self.assertEqual(solved.items[0].price, 500)
        self.assertTrue(solved.items[0].ambiguous)
        incomplete = replace(summary, items=(item, replace(item, col=1)), total_cells=2)
        self.assertFalse(reconcile_settlement(incomplete, load_catalog(), max_changes=1).reconciled)


if __name__ == '__main__':
    unittest.main()
