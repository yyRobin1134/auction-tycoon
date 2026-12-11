from types import SimpleNamespace
import unittest

import numpy as np

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_frames import ClueFrameTrace
from auction_tycoon.clue_policy import expected_opening_unknowns
from auction_tycoon.voi import _eval_partition_cv, _max_cells_value_answers
from tools.audit_clue_and_terminal import _pulse_candidates


class TestClueFramesAndRandomValue(unittest.TestCase):
    def test_largest_price_uses_all_tied_targets_and_preserves_missing(self):
        dist = SimpleNamespace(
            item_cells=np.array([[4, 4, 1], [4, 4, 1], [4, 4, 1], [0, 0, 0], [4, 4, 1]]),
            corrected=np.array([[30, 30, 80], [30, 60, 80], [60, 0, 80], [0, 0, 0], [60, 30, 80]]),
            unseen_z_count=np.zeros(5), unseen_z_cells=np.zeros(5), unseen_z_price=np.zeros(5),
            non_z_missing=np.zeros(5), max_cells=4, non_z_density=100,
        )
        self.assertEqual(_max_cells_value_answers(dist), [(30, 30), (30, 60), (None, 60), (None,), (30, 60)])

    def test_answer_weights_preserve_scenario_folds(self):
        groups = np.repeat([0, 1, 0, 1], 4)
        lookup = np.array([[0, 100, -100], [0, -100, 100]])
        context = SimpleNamespace(values=groups, weights=np.ones(16), pnl=lookup[groups], bid_choices=3)
        deterministic = [(int(group),) for group in groups]
        half_informative = [(int(group), None) for group in groups]
        self.assertEqual(_eval_partition_cv(context, deterministic, random_answers=True), 100)
        self.assertEqual(_eval_partition_cv(context, half_informative, random_answers=True), 50)
        self.assertEqual(_eval_partition_cv(context, [(0, 1)] * 16, random_answers=True), 0)

    def test_opening_count_uses_requested_attribute_and_known_total(self):
        known = BoardItem(0, 0, 1, 1, 1, 'C', None, ((0, 0),), True)
        no_hidden = SimpleNamespace(whole={'count': 1})
        self.assertEqual(expected_opening_unknowns('随机显示4件藏品的品质', (known,), no_hidden), 0)
        self.assertEqual(expected_opening_unknowns('随机显示4件藏品的品类', (known,), no_hidden), 1)

    def test_local_clip_detects_pulse_and_leaves_dropped_frames_unknown(self):
        trace = ClueFrameTrace()
        before = np.full((1080, 1920, 3), 60, dtype=np.uint8)
        pulse = before.copy()
        pulse[237:305, 267:403] = 210     # Two tiles of one outline.
        trace.observe(before, 0.0, 20, 'buy', 1, outline_stable=True, hud_origin_sequence=3)
        trace.mark('buy_action', action_id='clue-1')
        trace.observe(pulse, .25, 21, 'buy', 1, outline_stable=False, hud_origin_sequence=3)
        trace.observe(before, .50, 22, 'buy', 1, outline_stable=True, hud_origin_sequence=4)
        trace.observe(before, 3.10, 40, 'buy', 1, outline_stable=True, hud_origin_sequence=5)
        clip = trace.windows[0]
        self.assertEqual(clip['action_id'], 'clue-1')
        self.assertEqual(len(clip['frames']), 3)
        self.assertEqual(_pulse_candidates(clip['frames']), [(0, 0), (0, 1)])
        self.assertIsNone(_pulse_candidates([*clip['frames'][:2], {**clip['frames'][2], 'sequence': 23}]))
        self.assertEqual(_pulse_candidates([clip['frames'][0], {**clip['frames'][1],
                                                 'board_jpeg': clip['frames'][0]['board_jpeg']},
                                           clip['frames'][2]]), [])
