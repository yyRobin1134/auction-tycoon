from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from test_1210_e1_to_e5 import _make_app
from auction_tycoon.live_price import LiveBook, LiveEstimator, guarded_cap, layout_key
from auction_tycoon.screen import View
from auction_tycoon.strategy import Evidence
from auction_tycoon.tier_completion import final_trial
from auction_tycoon.valuation import load_catalog


class LivePriceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=2, round_no=2, seconds=15, screen_sequence=11,
                          rival_highest_seen=5_600_000, terminal_shadow=dict(aa68=6_250_000),
                          facts=[dict(scope='category', group=group, metric='complete', value=1)
                                 for group in ('工业物资', '音像文件')],
                          board=[dict(row=0, col=0, grade='A'), dict(row=8, col=2, grade='S')])

    def test_exact_repricing_against_independent_full_draws(self):
        for stage in (2, 3, 4):
            frame = dict(self.frame, round_no=stage, z_card_offered=True)
            book = LiveBook(dict(frame, rival_highest_seen=None), {})
            for quote in (4_600_000, 8_100_000):
                fresh = final_trial([dict(frame, rival_highest_seen=quote)], {})
                live = book.predict(6_250_000, quote)
                self.assertIsNotNone(live)
                for k in ('aa74', 'aa74_base', 'effective_samples'):
                    self.assertEqual(live[k], fresh['board_balance'][k], (stage, quote, k))

    def test_nonblocking_poll_repricing_and_invalidation(self):
        live = LiveEstimator()
        pending = Future()
        source = dict(self.frame, rival_highest_seen=None)
        with patch('auction_tycoon.live_price._WORKER.submit', return_value=pending) as submit:
            self.assertIsNone(live.poll(source, {}))
            self.assertIsNone(live.poll(self.frame, {}))
            submit.assert_called_once()
            book = Mock(key=layout_key(source, {}))
            book.predict.return_value = dict(aa74=5_100_000)
            pending.set_result(book)
            self.assertEqual(live.poll(self.frame, {})['sequence'], 2)
            newer = dict(self.frame, sequence=5)
            self.assertEqual(live.poll(newer, {})['sequence'], 5)
            book.predict.assert_called_once_with(6_250_000, 5_600_000)
            live.poll(dict(newer, rival_highest_seen=6_100_000), {})
            book.predict.assert_called_with(6_250_000, 6_100_000)
            self.assertIsNone(live.poll(dict(newer, seconds=0), {}))
            self.assertIsNone(live.poll(dict(newer, seconds=1, z_card_offered=True), {}))
            self.assertIsNone(live.poll(dict(newer, board=[dict(row=1, col=2)]), {}))
            self.assertEqual(submit.call_count, 2)
            live.close()
            self.assertIsNone(live.result)

    def test_precision_only_changes_at_first_observation(self):
        fact = dict(scope='grade', group='A', metric='per_item', value=12625)
        frame = dict(self.frame, facts=self.frame['facts']+[fact])
        meta = {'grade|A|per_item': {'12625': [dict(raw_token='12625.0', first_screen_sequence=12)]}}
        self.assertEqual(layout_key(frame, meta), layout_key(frame, {}))
        self.assertNotEqual(layout_key(frame, meta), layout_key(dict(frame, screen_sequence=12), meta))

    def test_background_failure_falls_back(self):
        future = Future()
        future.set_exception(ValueError('bad model'))
        estimator = LiveEstimator()
        with patch('auction_tycoon.live_price._WORKER.submit', return_value=future):
            estimator.poll(self.frame, {})
            with self.assertLogs('auction_tycoon.live_price', level='WARNING'):
                self.assertIsNone(estimator.poll(self.frame, {}))
            self.assertIsNone(estimator.poll(self.frame, {}))

    def test_limit_never_increases_or_creates_a_bid(self):
        for cap in (0, None, 3_000_000):
            self.assertEqual(guarded_cap(cap, 10_000_000, 120_000, 500_000), cap)
        self.assertEqual(guarded_cap(5_000_000, 4_000_000, 120_000, 500_000), 3_380_000)
        self.assertEqual(guarded_cap(5_000_000, 4_000_000, 0, 500_000), 3_400_000)
        self.assertEqual(guarded_cap(5_000_000, None, 0, 500_000), 5_000_000)
        self.assertEqual(guarded_cap(5_000_000, 4_000_000, 120_000), 3_880_000)
        self.assertEqual(guarded_cap(3_750_000, 4_000_000, 120_000), 3_750_000)

    def test_real_decision_rejects_overpriced_click_and_publishes_price(self):
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(load_catalog(), Path(directory))
            view = View('final', Evidence(board_prediction=7_600_000, board_bid_value=6_200_000),
                        round_no=2, seconds=1, spend=12_000, balance=8_000_000,
                        highest=4_100_000, starting=600_000, draft=4_600_000, remaining=5,
                        leader_is_self=False, add=(100, 100), subtract=(150, 100), confirm=(300, 100))
            app.hud = Mock()
            app.ctx.controller = Mock()
            app._live_estimator = Mock()
            app._live_estimator.poll.return_value = dict(aa74=4_500_000)
            app.handle_final(view, view, monotonic())
            self.assertEqual(clicks, [])
            self.assertEqual(app.final_hud_cap, 4_388_000)
            self.assertEqual(app.hud.update.call_args.args[0].prediction, 4_500_000)
            self.assertEqual(app.recorder.final_snapshots[-1]['live_price']['cap'], app.final_hud_cap)
            app._live_estimator.poll.return_value = dict(aa74=8_500_000)
            changed = replace(view)
            app.handle_final(changed, view, monotonic())
            self.assertFalse(clicks, 'must still honor the preceding lower limit')
            app.handle_final(replace(view), changed, monotonic())
            self.assertEqual(clicks, [view.confirm])
            app._reset_live_price()
            self.assertIsNone(app._live_price)
