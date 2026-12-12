from fractions import Fraction
import base64
import unittest

import cv2
import numpy as np

from auction_tycoon.fact_precision import average_precision, subtotal_band, subtotal_options
from auction_tycoon.facts import parse_fact_detail
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import View
from auction_tycoon.strategy import Evidence, Limits
from tools.audit_average_constraints import _observed_precision, reachable_counts


class TestFactPrecision(unittest.TestCase):
    def test_catalog_sums_match_exhaustive_search(self):
        from itertools import product
        prices = (10, 16, 28)
        for known in ((), (16,), (10, 28)):
            for low in range(0, 114):
                bands = {n: (low, low + 2) for n in range(1, 5)}
                expected = [n for n in bands if n >= len(known) and any(
                    low <= sum(known) + sum(items) <= low + 2
                    for items in product(prices, repeat=n - len(known)))]
                self.assertEqual(reachable_counts(bands, prices, known), expected)
        self.assertEqual(reachable_counts({2: (20, 20), 3: (20, 20)}, (10,)), [2])

    def test_grouping_and_decimal_resolution(self):
        grouped = average_precision('1,234.25')
        self.assertEqual((grouped.center, grouped.quantum, grouped.decimal_places, grouped.separators),
                         (Fraction(4937, 4), Fraction(1, 100), 2, ',.'))
        ten_thousand = average_precision('0.25万')
        self.assertEqual((ten_thousand.center, ten_thousand.quantum), (2500, 100))
        self.assertTrue(average_precision('889.000').ambiguous_separator)
        self.assertIsNone(subtotal_band(average_precision('889.000'), 1))

    def test_integer_subtotal_intersects_price_grid_and_keeps_denominators(self):
        precision = average_precision('388143')
        self.assertEqual(subtotal_band(precision, 7, price_step=50), (2_717_000, 2_717_000))
        self.assertEqual(subtotal_band(precision, 7, price_step=50, known_subtotal=2_717_000),
                         (2_717_000, 2_717_000))
        self.assertIsNone(subtotal_band(precision, 7, price_step=50, fixed_floor=2_717_001))
        self.assertEqual(subtotal_options(precision, (6, 7, 14), (200_000, 300_050)),
                         {7: (2_717_000, 2_717_000), 14: (5_434_000, 5_434_000)})

    def test_capture_retains_original_glyphs_and_honors_replay_cutoff(self):
        source = '所有S级藏品的平均单件价值为１，２３４．２５'
        row = parse_fact_detail(source)
        self.assertEqual((row.fact.value, row.raw_token, row.source_text), (1234, '1,234.25', source))
        recorder = MatchRecorder(Limits())
        key = ('grade', 'S', 'per_item')
        for frame in (15, 15, 16):
            recorder.record_fact_raw(key, row.fact.value, row.raw_token, row.grouped, source_text=row.source_text,
                                     screen_sequence=frame)
        record = {'fact_display_precision': recorder.fact_display_precision}
        captured = _observed_precision(record, {'screen_sequence': 15}, *key, 1234)
        prior = _observed_precision(record, {'screen_sequence': 14}, *key, 1234)
        self.assertEqual((captured[0].quantum, captured[1], captured[2][0]['first_screen_sequence']),
                         (Fraction(1, 100), 'captured_token', 15))
        self.assertNotIn('last_screen_sequence', captured[2][0])
        self.assertEqual((prior[0].quantum, prior[1]), (1, 'historical_integer_assumption'))

    def test_final_caches_do_not_claim_a_new_board_source(self):
        recorder = MatchRecorder(Limits())
        view = View('final', Evidence(), round_no=4, seconds=8)
        for capture, source in ((14, 13), (15, 13), (16, 16)):
            recorder.record_final_state(view, None, None, None, None, (), (),
                                        screen_sequence=capture, board_source_sequence=source)
        entries = [(row['screen_sequence'], row['board_source_sequence']) for row in recorder.final_snapshots]
        self.assertEqual(entries, [(14, 13), (16, 16)])

    def test_terminal_blind_crop_keeps_first_and_last_board_area(self):
        recorder = MatchRecorder(Limits())
        for source in (2, 4, 6):
            screen = np.full((1080, 1920, 3), 200, dtype=np.uint8)
            screen[237:918, 267:1080] = source
            recorder.record_terminal_board_crop(screen, source)
        rows = recorder._build_payload()['terminal_board_images']
        self.assertEqual([row['board_source_sequence'] for row in rows], [2, 6])
        for row in rows:
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(row['png']), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (681, 813, 3))
            self.assertTrue((decoded == row['board_source_sequence']).all())
