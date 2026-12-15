import unittest

from auction_tycoon.spatial_price import packed_trial, unit_bounds
from auction_tycoon.recorder import last_active_trial


class TestPackedTrial(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=1, seconds=2, screen_sequence=42, round_no=4,
                          terminal_shadow=dict(aa61=8000000, aa60_sim=5000000),
                          rival_highest_seen=6000000, board=[dict(visible_cells=[[9, 8]])],
                          facts=[dict(scope='all', metric='per_cell', value=50924)])
        self.meta = {'all||per_cell': {'50924': [dict(raw_token='50,923.5', first_screen_sequence=42)]}}

    def test_packed_extent(self):
        frame = self.frame
        self.assertIsNone(unit_bounds(frame['board'], frame['facts'], self.meta, 42))
        self.assertEqual(packed_trial(frame, self.meta), 6059900)
        self.assertEqual(frame['terminal_shadow']['aa61'], 8000000)
        frame['screen_sequence'] = 41
        self.assertEqual(packed_trial(frame, self.meta), 7400000)

    def test_limits(self):
        frame = self.frame
        self.assertEqual(packed_trial(dict(frame, round_no=2), {}), 8000000)
        frame['rival_highest_seen'] = 10000000
        self.assertEqual(packed_trial(frame, {}), 8000000)
        frame['terminal_shadow']['aa60_sim'] = 20000000
        self.assertEqual(packed_trial(frame, {}), 8600000)
        frame['terminal_shadow']['aa60_cell_bounds'] = [8000000, 8000000]
        self.assertEqual(packed_trial(frame, self.meta), 8000000)

    def test_ignore_overlay(self):
        frame = self.frame
        frame['terminal_shadow']['aa63'] = 6059900
        expired = dict(frame, seconds=0, sequence=2)
        self.assertIsNone(last_active_trial([], expired))
        self.assertIs(last_active_trial([frame, expired], dict(expired, seconds=None)), frame)
        self.assertIs(last_active_trial([], frame), frame)
