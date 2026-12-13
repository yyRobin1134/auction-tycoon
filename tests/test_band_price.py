from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from auction_tycoon.band_price import band_price, combine, evidence_level, load_model
from auction_tycoon.board import BoardItem
from auction_tycoon.hud import HudSnapshot, format_hud_lines
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios
from tools.audit_band_price import aggregate


class TestBandPrice(unittest.TestCase):
    def test_grade_and_shape_thresholds(self):
        def board(n, cells):
            return [SimpleNamespace(grade='A', cells=cells)] * n
        self.assertEqual(evidence_level(board(14, 6)), '有限')
        self.assertEqual(evidence_level(board(24, 4)), '一般')
        self.assertEqual(evidence_level(board(25, 2)), '一般')
        self.assertEqual(evidence_level(board(25, 4)), '充分')
        self.assertEqual(evidence_level(board(35, None)), '有限')

    def test_forecast_preserves_total_and_does_not_change_simulation(self):
        item = BoardItem(0, 0, 1, 1, 1, 'A', None, ((0, 0),), True)
        catalog = load_catalog()
        dist = simulate_board_scenarios((item,), (), catalog)
        source = dist.projected.copy()
        self.assertIsNone(band_price(replace(dist, whole_value=object()), catalog, 5000000, (item,)))
        self.assertIsNone(band_price(replace(dist, weights=dist.weights * 0), catalog, 5000000, (item,)))
        self.assertGreater(band_price(dist, catalog, 5000000, (item,)), 0)
        np.testing.assert_array_equal(dist.projected, source)
        self.assertEqual(len(load_model()[1]), 9)

    def test_held_out_labels_cannot_change_counts(self):
        item = dict(grade='S', category='x', width=1, height=2, price=70000)
        rows = [dict(stamp=str(i), reconciled=True, residual=0, items=[item], blind_box_value=y)
                for i, y in enumerate([4000000, 9000000, 11000000])]
        self.assertEqual(aggregate(rows, {'0', '1'}), aggregate(rows[:2], {'0', '1'}))
        self.assertEqual(aggregate(rows, {'0','1'})['sizes'], [1, 1])

    def test_safety_bounds_and_hud(self):
        self.assertEqual(combine([0], [-20, 0], 5000000, 4000000), 4000000)
        self.assertEqual(combine([0], [20, 0], 5000000, 0), 6750000)
        snap = HudSnapshot(prediction=5000000, candidate_prediction=4600000, bid_cap=3000000)
        lines = format_hud_lines(replace(snap, evidence_level='有限'))
        self.assertIn('信息有限', lines[0])
        self.assertEqual(lines[1:], format_hud_lines(snap)[1:])
