import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.audit_public_replays import audit, read_logs, score, snapshot, visible


class PublicReplayTests(unittest.TestCase):
    def setUp(self):
        self.item = dict(r=0, c=0, w=1, h=1, dashed=True, rarity='U', category='战术装备',
                         exact_value=500, full_info=False)
        self.state = dict(stage='final_bid', max_round_seen=3, bid_step=500_000, my_bid=6_000_000,
                          bids=[6_000_000, 5_500_000], board=dict(items=[self.item]),
                          text_clues=['工业物资藏品的平均单件价值为68，006.25。'])
        self.log = dict(match_id='match_20261208_012345', tier='mid',
                        valuation_trace=[dict(timer=2, state=self.state)],
                        settled_board=dict(status='partial'), settle=dict(box_value=5_000_000))

    def test_trace_has_no_settlement_or_future_leakage(self):
        frame = snapshot(self.log['valuation_trace'])
        self.assertEqual(frame['round_no'], 3)
        self.assertEqual(frame['rival_highest_seen'], 5_500_000)
        self.assertEqual(frame['facts'][0]['value'], 68006)
        self.assertIsNone(frame['board'][0]['exact_price'])
        self.assertIsNone(frame['board'][0]['width'])
        self.assertIsNone(frame['board'][0]['grade'])
        extra = dict(self.state, bids=[12_000_000], text_clues=[], max_round_seen=4)
        self.assertEqual(frame, snapshot(self.log['valuation_trace'] +
                                         [dict(timer=0, state=extra), dict(timer=4, state=extra)]))
        self.assertIsNone(snapshot([dict(timer=3, state=dict(self.state, bid_step=250_000))]))
        with self.assertRaises(ValueError):
            visible(dict(self.item, c=11, w=2, dashed=False))

    def test_archive_and_missing_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'input.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('test/backtest_data/user/1_log.json', json.dumps(self.log))
                archive.writestr('test/2_log.json', 'invalid')
                archive.writestr('test/backtest_data/nolog.py', 'ignored')
            self.assertEqual(list(read_logs(path)), [self.log])
        logs = [self.log, self.log, dict(self.log, match_id='match_20261208_022222', valuation_trace=[])]
        rows, stats = audit(logs)
        self.assertEqual(stats['scoreable'], 1)
        self.assertEqual(stats['paired_layout'], 0)
        self.assertEqual(stats['duplicate'], 1)
        self.assertEqual(stats['missing_snapshot'], 1)
        self.assertEqual(stats['tier_conflict'], 1)
        self.assertFalse(rows[0]['items'])

        class NoSamples:
            def complete(self, *args):
                raise ValueError('no candidates')
        result = score(NoSamples(), rows, 32, 1)
        self.assertEqual(result['fallback'], 1)
        self.assertEqual(result['all']['n'], 1)
        self.assertAlmostEqual(result['all']['mape'], 10.)
