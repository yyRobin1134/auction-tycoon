from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from auction_tycoon.board import BoardItem
from auction_tycoon.candidate_shadow import candidate_mean, alternative_price, calibrated_price
from auction_tycoon.hud import HudSnapshot, format_hud_lines
from auction_tycoon.revealed_matcher import recognize_revealed
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios


class TestCandidate(unittest.TestCase):
    def test_weight_preserves_fixed_price_and_discounts_tail(self):
        dist = SimpleNamespace(corrected=np.array([[100., 50.], [50000., 50.]]), weights=np.ones(2))
        first, second = candidate_mean(dist)
        self.assertTrue(100 < first < 25050)
        self.assertAlmostEqual(second, 50.)

    def test_gates(self):
        item = BoardItem(0, 0, 1, 1, 1, 'S', '收藏纪念', ((0, 0),), True)
        cat = load_catalog()
        dist = simulate_board_scenarios((item,), (), cat)
        self.assertIsNone(alternative_price(dist, cat, 5000000))
        dist = replace(dist, complete_categories=frozenset(('a', 'b')))
        self.assertIsNone(alternative_price(replace(dist, whole_value=object()), cat, 5000000))
        with patch('auction_tycoon.candidate_shadow._estimate', return_value=dict(mode='discounted', prediction=4500000)):
            self.assertIsNone(alternative_price(dist, cat, 7000000))
            self.assertIsNone(alternative_price(dist, cat, 4400000))
            self.assertEqual(alternative_price(dist, cat, 5000000)['prediction'], 4500000)

    def test_low_ceiling_requires_consistent_evidence(self):
        from auction_tycoon.facts import Fact
        item = BoardItem(0, 0, 1, 1, 1, 'C', None, ((0, 0),), True)
        cat = load_catalog()
        dist = simulate_board_scenarios((item,), (Fact('grade', 'A', 'highest_grade', 1),), cat)
        estimate = calibrated_price(dist, cat, 3000000, (item,))
        self.assertEqual(estimate['mode'], 'common_only')
        self.assertLess(estimate['non_z'], 300000)
        self.assertIsNone(calibrated_price(dist, cat, 3000000, (replace(item, grade='S'),)))
        self.assertIsNone(calibrated_price(replace(dist, whole_value=object()), cat, 3000000, (item,)))

    def test_common_board_requires_count_and_single_unknown(self):
        item = BoardItem(0, 0, 1, 1, 1, 'C', None, ((0, 0),), True)
        cat = load_catalog()
        board = tuple(replace(item, row=i//10, col=i%10, visible_cells=((i//10, i%10),),
                              grade='C' if i else None) for i in range(20))
        dist = simulate_board_scenarios(board, (), cat)
        dist = replace(dist, top_grades=('S',), whole={'count': 20})
        self.assertEqual(calibrated_price(dist, cat, 5000000, board)['mode'], 'common_only')
        self.assertIsNone(calibrated_price(replace(dist, whole={'count': 21}), cat, 5000000, board))
        self.assertIsNone(calibrated_price(dist, cat, 5000000, (board[0],) + board[:-1]))

    def test_s_artwork_needs_stronger_votes_at_both_scales(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        img[240:303, 270:333] = cv2.cvtColor(np.uint8([[[20, 190, 170]]]), cv2.COLOR_HSV2RGB)[0, 0]
        item = BoardItem(0, 0, 1, 1, 1, 'S', 'x', ((0, 0),), True, True)
        for hits, expected in [(19, False), (22, True)]:
            with patch('auction_tycoon.revealed_matcher._atlas_matches',
                       side_effect=[[('x', 850000, 18, 27)], [('x', 850000, hits, 30)]]):
                self.assertEqual(recognize_revealed(img, item) is not None, expected)

    def test_risk_adjustment_is_bounded_and_never_stacks(self):
        from auction_tycoon.candidate_shadow import risk_adjusted_price
        cat = load_catalog()
        item = BoardItem(0, 0, 1, 1, 1, 'C', None, ((0, 0),), True)
        board = (item,)
        dist = simulate_board_scenarios(board, (), cat)
        with patch('auction_tycoon.candidate_shadow.INTERCEPT', -10):
            self.assertEqual(risk_adjusted_price(dist, cat, 5000000, board)['prediction'], 4000000)
            self.assertIsNone(risk_adjusted_price(replace(dist, whole_value=object()), cat, 5000000, board))
            self.assertIsNone(risk_adjusted_price(dist, cat, 5000000, (replace(item, grade='Z'),)*2))
            prior = dict(mode='discounted', prediction=4500000)
            with patch('auction_tycoon.candidate_shadow.calibrated_price', return_value=prior):
                self.assertEqual(risk_adjusted_price(dist, cat, 5000000, board), prior)
        with patch('auction_tycoon.candidate_shadow.INTERCEPT', 10):
            self.assertIsNone(risk_adjusted_price(dist, cat, 5000000, board))

    def test_hud_comparison_leaves_cap_alone(self):
        base = HudSnapshot(prediction=6000000, bid_cap=4000000, r2_used=True)
        lines = format_hud_lines(replace(base, candidate_prediction=5000000))
        self.assertIn('预测 600.0万  试算 500.0万', lines[1])
        self.assertEqual(lines[2:], format_hud_lines(base)[2:])

    def test_small_artwork_requires_agreement(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        img[240:303, 270:333] = cv2.cvtColor(np.uint8([[[125, 130, 130]]]), cv2.COLOR_HSV2RGB)[0, 0]
        item = BoardItem(0, 0, 1, 1, 1, 'A', 'x', ((0, 0),), True, True)
        for second, expected in [([('x', 100, 13, 20)], 100), ([('x', 200, 13, 20)], None),
                                 ([('x', 100, 13, 20), ('x', 200, 11, 20)], None), ([], None)]:
            with patch('auction_tycoon.revealed_matcher._atlas_matches',
                       side_effect=[[('x', 100, 8, 12)], second]):
                result = recognize_revealed(img, item)
                self.assertEqual(result.price if result else None, expected)
        self.assertIsNone(recognize_revealed(img, replace(item, revealed=False)))
