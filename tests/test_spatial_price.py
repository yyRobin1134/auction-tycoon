import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.spatial_price import (calibrate, cached_estimate, coordinates, estimate, features,
                                            load, shadow, unit_bounds)
from tools.spatial_training import simulate, train, truth_facts


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.board = [dict(row=6, col=0, grade='A', category='工业物资', cells=1, exact_price=None)]
        self.facts = [dict(scope='category', group='工业物资', metric='complete', value=1)]
        self.records = [dict(board=self.board, facts=self.facts,
                             items=[dict(row=6, col=0, grade='A', category='工业物资',
                                         width=1, height=1, price=p)], actual=p)
                        for p in (300000, 320000, 340000)]

    def test_visibility_and_reconciliation(self):
        x, y = simulate(self.records, 4, 1)
        np.testing.assert_array_equal(x, np.tile(features(self.board, self.facts), (12, 1)))
        np.testing.assert_array_equal(y, [300000, 320000, 340000] * 4)
        self.records[0]['actual'] += 1
        with self.assertRaises(ValueError):
            simulate(self.records, 1, 1)

    def test_conditional_clue_effect(self):
        model = train(self.records, 2, 42)
        self.assertAlmostEqual(estimate(model, self.board, self.facts), .32)
        extra = dict(scope='grade', group='A', metric='total', value=340000)
        self.assertGreater(estimate(model, self.board, self.facts + [extra]), .32)
        self.assertIn(340000, truth_facts(self.records[-1]['items']))

    def test_no_future_or_ambiguous_precision(self):
        facts = [dict(scope='all', group='', metric='per_cell', value=54248)]
        tokens = [dict(first_screen_sequence=5, raw_token='54,248.37')]
        meta = {'all||per_cell': {'54248': tokens}}
        self.assertIsNone(unit_bounds(self.board, facts, meta, 4))
        self.assertEqual(unit_bounds(self.board, facts, meta, 5), (4990850, 4990850))
        tokens.append(dict(first_screen_sequence=6, raw_token='54,248.36'))
        self.assertIsNone(unit_bounds(self.board, facts, meta, 6))

    def test_bounded_display_and_missing_quotes(self):
        b = 5000000
        out = shadow(self.board, self.facts, b, 4600000)
        self.assertIn('aa60_sim', out)
        self.assertLessEqual(abs(np.log(out['aa60'] / b)), .150001)
        self.assertEqual(shadow(self.board, self.facts, b, 600000)['aa60'], b)
        self.assertNotIn('aa60', shadow(self.board, self.facts, b, None))
        self.assertNotIn('aa60', shadow(self.board, self.facts, b, 50000000))
        self.assertEqual(shadow([], [], b, 4600000), {})
        cached_estimate.cache_clear()
        with patch('auction_tycoon.spatial_price.load', side_effect=OSError):
            self.assertEqual(shadow(self.board, self.facts, b, 4600000), {})

    def test_anonymous_pool_fallback_and_position(self):
        point = coordinates(self.board, 3000000, 4100000, 6)
        self.assertEqual(calibrate(np.empty((0, 5)), point), 3)
        self.assertEqual(calibrate(np.tile(np.r_[point, 9], (30, 1)), point), 3)
        self.assertGreater(point[-1], 0)
        self.assertEqual(load()['history'].shape[1], 5)
