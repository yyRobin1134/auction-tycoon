import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.tier_completion import estimate, final_trial, load
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.strategy import Limits
from tools.audit_generation_rules import replay
from tools.evaluate_completion import summarize
from tools.check_tier_trials import pair
from tools.tier_layouts import simulate_layouts, pack, remask, WIDTH


class TierCompletionTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=5, seconds=1, rival_highest_seen=6100000,
                          round_no=2, terminal_shadow=dict(aa63=6000000, aa68=6200000),
                          board=[dict(row=0, col=0, width=1, height=1, cells=1, grade='A'),
                                 dict(row=7, col=1, grade='S')], facts=[])

    def test_shadow_is_live_only(self):
        trial = final_trial([self.frame])
        self.assertEqual(trial['aa70_base'], 6200000)
        self.assertEqual(trial['weight'], .15)
        self.assertTrue(3e6 <= trial['aa70'] <= 12e6)
        self.assertLessEqual(trial['p_below_5m'] + trial['p_at_least_8m'], 1.0001)
        # A settlement and a newer sold frame must not alter the forecast.
        changed = dict(self.frame, actual=3100000, settlement={'blind_box_value': 3100000})
        sold = dict(self.frame, seconds=0, sequence=6, board=[])
        self.assertEqual(trial, final_trial([changed, sold]))
        self.assertFalse(final_trial([sold]))
        self.assertFalse(final_trial([changed, dict(self.frame, board=[])]))

    def test_skip_missing_or_stronger_evidence(self):
        for patch_data in (dict(seconds=0), dict(round_no=None), dict(rival_highest_seen=0),
                           dict(board=[]), dict(valuation=dict(whole_total=4000000)),
                           dict(terminal_shadow=dict(aa63=5e6, aa60_cell_bounds=[4e6, 6e6])),
                           dict(facts=[dict(scope='all', group='', metric='per_cell', value=48000)])):
            self.assertEqual(estimate(load(), dict(self.frame, **patch_data)), {})
        with patch('auction_tycoon.tier_completion.load', side_effect=FileNotFoundError):
            self.assertEqual(final_trial([self.frame]), {})
        with self.assertRaises(ValueError):
            load().complete(self.frame, 5, 0)
        self.assertFalse(final_trial([dict(self.frame, board=self.frame['board']*2)]))

    def test_save_does_not_mutate_snapshots(self):
        rec = MatchRecorder(Limits())
        rec.final_snapshots.append(self.frame)
        before = json.dumps(self.frame)
        with tempfile.TemporaryDirectory() as folder:
            with patch('auction_tycoon.recorder.render_match_review', return_value='ok'):
                result = json.loads(rec.flush(Path(folder)).read_bytes())
            self.assertEqual(result['tier_trial']['sequence'], 5)
            self.assertEqual(json.dumps(self.frame), before)
            self.assertIsNone(rec.flush(Path(folder)))

    def test_fallback_kept_in_denominator(self):
        s = summarize([[4e6, 5e6, 5e6, True, False, .5, True],
                       [5e6, 5e6, 5e6, False, True, 0, False]])
        self.assertEqual(s['all']['new'], 12.5)
        self.assertEqual(s['early']['applied'], 0)

    def test_future_record_pairs_only_same_snapshot(self):
        record = dict(blind_box_value=4000000, items=[dict(row=0, col=0, price=4000000)])
        payload = dict(plugin_version='1.2.56', final_snapshots=[self.frame])
        self.assertEqual(pair(payload, record, 'abc')[1:5], [6200000, 6200000, True, False])
        payload['tier_trial'] = dict(sequence=5, through='abc', aa70_base=6200000, aa70=5600000)
        self.assertEqual(pair(payload, record, 'abc')[1:5], [6200000, 5600000, True, True])
        self.assertEqual(pair(payload, record, 'xyz'), 'mismatch')
        payload['tier_trial']['sequence'] = 3
        self.assertEqual(pair(payload, record, 'abc'), 'mismatch')

    def test_synthetic_items_reconcile(self):
        items = [dict(row=0, col=k, width=1, height=1, price=400000,
                      grade='S', category='收藏纪念') for k in range(10)]
        rows = [dict(items=items, actual=4000000)]
        draws = simulate_layouts(rows, 4, 1, fresh=0)
        for row in draws:
            self.assertEqual(len(list(replay(row['items']))), 10)
            self.assertEqual(sum(i['price'] for i in row['items']), row['actual'])
        truth = pack(rows)
        empty = np.zeros((1, WIDTH), bool)
        closed = np.zeros((1, 6), bool)
        keep = np.zeros((1, WIDTH, 5), bool)
        frame, hidden = remask(truth, empty, keep, closed, np.random.default_rng(4))
        self.assertFalse(frame.any())
        self.assertEqual(hidden[0], 4000000)
        closed[:, 4] = True
        frame, hidden = remask(truth, empty, keep, closed, np.random.default_rng(4))
        self.assertEqual(hidden[0], 0)
        self.assertFalse(frame[:, :, 4].any())
        np.testing.assert_array_equal(frame[:, :, :4], truth[:, :, :4])
