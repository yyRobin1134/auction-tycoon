from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

import numpy as np

from test_1210_e1_to_e5 import _make_app
from auction_tycoon.screen import View
from auction_tycoon.settlement import SettlementSummary, reconcile_settlement, segment_settlement_items
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import ENTRY_FEE, STARTING_BID, Evidence
from auction_tycoon.valuation import final_bid_tail_limit, load_catalog, simulate_board_scenarios


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'


class Test1212G1ToG4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_g1_horizontal_artwork_and_real_seam(self) -> None:
        with np.load(FIXTURES / 'settlement_horizontal_seam.npz') as data:
            image = data['image']
        cells, items = segment_settlement_items(image, match_items=False)
        self.assertEqual(cells, 3)
        self.assertEqual([(x.row, x.col, x.width, x.height) for x in items], [(0, 0, 1, 2), (2, 0, 1, 1)])

        def atlas(_crop, _grade, width, height, **_):
            if (width, height) == (1, 2):
                return [('exact', 100, 10, 12)]
            if (width, height) == (2, 1):
                return [('rotated', 200, 30, 32)]
            return []

        with patch('auction_tycoon.settlement._atlas_matches', side_effect=atlas):
            _, items = segment_settlement_items(image)
        self.assertEqual((items[0].category, items[0].price, items[0].ambiguous), ('exact', 100, False))

    def test_g1_real_085906_disk_reconciles(self) -> None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with np.load(FIXTURES / 'settlement_085906_disk.npz') as data:
            image[290:393, 990:1042] = data['disk_rgb']
        cells, items = segment_settlement_items(image)
        self.assertEqual((cells, len(items)), (2, 1))
        item = items[0]
        self.assertEqual((item.row, item.col, item.width, item.height), (0, 2, 1, 2))
        self.assertEqual((item.grade, item.category, item.price), ('S', '战术装备', 170_000))
        summary = SettlementSummary('lost', 170_000, None, None, None, (), items, cells, (), True)
        result = reconcile_settlement(summary, self.catalog)
        self.assertEqual((result.reconciled, result.residual), (True, 0))

    def test_g2_085906_tail_limit_is_monotone_without_hidden_z(self) -> None:
        snap = json.loads((FIXTURES / 'final_085906.json').read_text(encoding='utf-8'))
        dist = simulate_board_scenarios(_parse_board(snap['board']), _parse_facts(snap['facts']), self.catalog)
        self.assertEqual((dist.cells, dist.inferred), (43, 15))
        self.assertFalse(np.any(dist.unseen_z_count[dist.weights > 0]))
        caps = [final_bid_tail_limit(dist, dist.weights, dist.projected, ENTRY_FEE + snap['spend'],
                                    snap['balance'], 500_000, 0, coverage_cells=cells)
                for cells in range(43, 76)]
        self.assertEqual(caps, sorted(caps))
        self.assertGreater(caps[0], 6_530_212)
        self.assertLess(caps[-1], 10_650_500 - ENTRY_FEE - snap['spend'])
        possible_hidden_z = dist.unseen_z_count.copy()
        possible_hidden_z[np.flatnonzero(dist.weights > 0)[0]] = 1
        uncertain = replace(dist, unseen_z_count=possible_hidden_z)
        uncertain_cap = final_bid_tail_limit(uncertain, dist.weights, dist.projected, ENTRY_FEE + snap['spend'],
                                              snap['balance'], 500_000, 0, coverage_cells=75)
        self.assertLess(uncertain_cap, caps[-1])

    def test_g3_early_frames_adjust_draft_without_submitting(self) -> None:
        for seconds in (12, 5, 4):
            with self.subTest(seconds=seconds), TemporaryDirectory() as directory:
                app, clicks = _make_app(self.catalog, Path(directory))
                now = monotonic()
                view = self.final_view(seconds, draft=1_100_000)
                app.handle_final(view, view, now)
                self.assertEqual(clicks, [view.add])
                self.assertEqual(app.final_remaining, 5)
                self.assertIsNotNone(app.pending_adjustment)
                self.assertIsNone(app.pending_bid)
                aligned = replace(view, draft=1_600_000)
                app.handle_final(aligned, aligned, now + 0.2)
                self.assertEqual(clicks, [view.add])
                self.assertIn('最后 3 秒', app.last_final_wait[0])

    def test_g3_recent_raise_at_three_seconds_waits_and_does_not_reset(self) -> None:
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(self.catalog, Path(directory))
            now = monotonic()
            at_three = self.final_view(3)
            app.handle_final(at_three, at_three, now)
            app.handle_final(at_three, at_three, now + 1.49)
            self.assertEqual(clicks, [])
            self.assertEqual(app.final_remaining, 5)
            self.assertIn('短暂观望', app.last_final_wait[0])
            self.assertEqual(app.last_rival_raise_at, now)
            app.handle_final(at_three, at_three, now + 1.5)
            self.assertEqual(clicks, [at_three.confirm])
            self.assertEqual(app.final_remaining, 4)

    def test_g3_two_seconds_bypasses_recent_raise_observation(self) -> None:
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(self.catalog, Path(directory))
            now = monotonic()
            before = self.final_view(3)
            app.handle_final(before, before, now)
            at_two = replace(before, seconds=2)
            app.handle_final(at_two, before, now + 0.1)
            self.assertEqual(clicks, [at_two.confirm])
            self.assertEqual(app.pending_bid.amount, 1_600_000)
            self.assertEqual(app.final_remaining, 4)

    @staticmethod
    def final_view(seconds: int, *, draft: int = 1_600_000) -> View:
        return View('final', Evidence(whole_total=4_600_000), round_no=4, seconds=seconds, spend=12_000,
                    balance=6_000_000, highest=1_100_000, starting=STARTING_BID, draft=draft,
                    remaining=5, leader_is_self=False, add=(100, 100), subtract=(150, 100), confirm=(300, 100))

    def test_reserve_last_bid_during_extensions(self):
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(self.catalog, Path(directory))
            now = monotonic()
            view = replace(self.final_view(3), remaining=1)
            for second, offset in [(3, 0), (3, 1.6), (2, 1.75), (2, 1.95), (2, 2.15)]:
                frame = replace(view, seconds=second)
                app.handle_final(frame, frame, now + offset)
                self.assertEqual(clicks, [])
                self.assertEqual(app.final_remaining, 1)
            app.handle_final(frame, frame, now + 2.25)
            self.assertEqual(clicks, [view.confirm])
            self.assertEqual(app.final_remaining, 0)
            self.assertEqual(app.recorder.final_snapshots[-1]['bid_window_seconds'], 2)

    def test_slow_capture_does_not_delay_last_bid(self):
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(self.catalog, Path(directory))
            view = replace(self.final_view(2), remaining=1)
            app.handle_final(view, view, monotonic())
            self.assertEqual(clicks, [view.confirm])

    def test_december_bid_windows(self):
        from auction_tycoon.strategy import final_bid_window
        self.assertEqual(final_bid_window(5, 600_000, 7_600_000), 2)
        self.assertEqual(final_bid_window(1, 6_100_000, 7_600_000), 2)
        self.assertEqual(final_bid_window(1, 6_600_000, 6_600_000), 3)
        self.assertEqual(final_bid_window(0, 6_100_000, 7_600_000), 0)
