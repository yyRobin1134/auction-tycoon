import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.hidden_tail import context, load, trial
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import View
from auction_tycoon.strategy import Evidence, Limits
from tools.train_hidden_tail import evaluate
from tools.spatial_training import simulate


class HiddenTailTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(
            terminal_shadow={'aa63': 6_000_000}, seconds=2, round_no=2,
            rival_highest_seen=5_100_000, facts=[],
            board=[dict(row=7, col=5, cells=1, grade='A', category='工业物资'),
                   dict(row=0, col=1, cells=2, grade='B', category=None)])

    def test_no_settlement_or_unobserved_price(self):
        result = trial(self.frame)
        self.assertIn('aa68', result)
        self.assertEqual(result['aa68'], 6_000_000)
        high = trial(dict(self.frame, rival_highest_seen=6_100_000))
        self.assertLessEqual(abs(high['aa68'] - 6_000_000), 1_200_000)
        self.frame.update(actual=3_000_000, settlement={'blind_box_value': 3_000_000})
        self.frame['board'][0]['price'] = 3_000_000
        self.frame['board'].reverse()
        self.assertEqual(trial(self.frame), result)

    def test_hidden_rows_and_padding_do_not_leak(self):
        table = load()['table']
        visible = np.array([[[3, 2, 1, 0, 6]]])
        padded = np.array([[[0, 0, 0, 0, 4], [3, 2, 1, 0, 6], [0, 0, 0, 0, 9]]])
        closed = np.zeros((1, 6), bool)
        np.testing.assert_array_equal(context(table, visible, closed), context(table, padded, closed))

    def test_no_overwrite_of_stronger_evidence(self):
        for change in (dict(seconds=0), dict(rival_highest_seen=None), dict(board=[]),
                       dict(valuation=dict(whole_total=7_000_000)),
                       dict(facts=[dict(scope='all', metric='per_cell', value=12345)])):
            self.assertEqual(trial(dict(self.frame, **change)), {})
        with patch('auction_tycoon.hidden_tail.load', side_effect=FileNotFoundError):
            self.assertEqual(trial(self.frame), {})

    def test_forbid_training_overlap(self):
        with self.assertRaises(ValueError):
            evaluate(dict(trained_through='20261215'), [dict(stamp='20261214')])

    def test_masked_prices_only_reach_targets(self):
        item = dict(grade='S', category='工业物资', width=1, height=1, row=0, col=0)
        layouts = [dict(items=[dict(item, price=p)], actual=p, board=[], facts=[])
                   for p in (400000, 600000)]
        labels = []
        x, y = simulate(layouts, 2, 47, on_mask=lambda _, hidden: labels.extend(hidden))
        np.testing.assert_array_equal(labels, y)
        np.testing.assert_array_equal(x[0], x[1])

    def test_diagnostics_are_not_actions(self):
        rec = MatchRecorder(Limits())
        view = View('buy', Evidence(), round_no=2, seconds=8, spend=6000)
        rec.check_snipe(view, 'unstable')
        rec.check_snipe(view, 'unstable')
        rec.check_snipe(view, 'no_private_advantage')
        self.assertEqual(len(rec._build_payload()['snipe_checks']), 2)
        self.assertEqual(rec.snipe_events, [])
