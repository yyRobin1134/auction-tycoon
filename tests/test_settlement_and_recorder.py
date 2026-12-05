from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem, revealed_target_item
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import ClueCard, Text, View
from auction_tycoon.settlement import SettlementItem, SettlementSummary, parse_settlement_summary, save_settlement_sample
from auction_tycoon.strategy import Clue, Evidence, Limits
from auction_tycoon.valuation import BoardValue


class TestSettlementAndRecorder(unittest.TestCase):
    def test_revealed_target_item_handles_new_and_upgraded_item(self) -> None:
        existing = BoardItem(0, 0, 2, 2, 4, 'S', None, ((0, 0), (0, 1), (1, 0), (1, 1)), True, False)
        new_item = BoardItem(2, 0, 1, 2, 2, 'Z', '战术装备', ((2, 0), (3, 0)), True, False)
        self.assertEqual(revealed_target_item((existing,), (existing, new_item)), new_item)
        upgraded = replace(existing, category='音像文件', revealed=True)
        self.assertEqual(revealed_target_item((existing,), (upgraded,)), upgraded)

    def test_settlement_summary_ready_and_incomplete(self) -> None:
        incomplete = [
            Text('BID IOST', 960, 188),
            Text('盲盒价值', 517, 461),
            Text('1,050,000', 516, 498),
            Text('获拍者花费', 733, 462),
            Text('6,247,000', 733, 498),
        ]
        s0 = parse_settlement_summary(incomplete, None, match_items=False)
        self.assertFalse(s0.ready)
        self.assertEqual(s0.blind_box_value, 1_050_000)

        complete = [
            Text('失之交臂', 959, 237),
            Text('7,452,100', 516, 498),
            Text('6,247,000', 733, 498),
            Text('+1,205,100', 623, 596),
            Text('1P', 489, 742),
            Text('-147,000', 490, 775),
            Text('2P', 625, 742),
            Text('-118,000', 626, 775),
            Text('3P', 759, 742),
            Text('-145,000', 761, 775),
        ]
        s1 = parse_settlement_summary(complete, None, match_items=False)
        self.assertTrue(s1.ready)
        self.assertEqual(s1.outcome, 'lost')
        self.assertEqual(s1.blind_box_value, 7_452_100)
        self.assertEqual(s1.winner_spend, 6_247_000)
        self.assertEqual(s1.winner_profit, 1_205_100)
        self.assertEqual(s1.own_pnl, -147_000)
        self.assertEqual(s1.rival_pnls, (-118_000, -145_000))

    def test_recorder_and_dataset_persistence(self) -> None:
        recorder = MatchRecorder(Limits(auto_actions=True))
        bv = BoardValue(5, 18, 5, (('S', 8),), 1_000_000, 3_800_000, None, 2_000_000, 4_500_000)
        card = ClueCard(0, '随机显示1件最高价值藏品的轮廓、品质和品类', 6_000, None, 'available')
        view = View('buy', Evidence(), round_no=1, spend=0, clues=(Clue(0, card.text, 6_000, (100, 100)),), clue_cards=(card,))
        recorder.record_clue_round(view, {0: '优先选择'}, 0, bv, ())
        recorder.record_clue_settlement('buy', 1, card.text, 6_000, 6_000, 0, bv, ())
        final_view = View('final', Evidence(), round_no=4, seconds=12, spend=6_000, balance=9_000_000,
                          highest=4_100_000, remaining=5, leader_is_self=False)
        recorder.record_final_state(final_view, 4_500_000, 5_106_000, 106_000, bv, (), ())
        recorder.record_bid_attempt(4_600_000, True)
        summary = SettlementSummary(
            outcome='won', blind_box_value=7_500_000, winner_spend=4_706_000, winner_profit=2_794_000,
            own_pnl=2_794_000, rival_pnls=(-120_000, -110_000, -100_000),
            items=(SettlementItem(0, 0, 1, 2, 'Z', '战术装备', 1_100_000, 0.9, False),),
            total_cells=100, grade_counts=(('Z', 1),), ready=True,
        )
        recorder.record_settlement(summary)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            match_path = recorder.flush(data_dir)
            self.assertIsNotNone(match_path)
            payload = json.loads(match_path.read_text('utf-8'))
            self.assertEqual(payload['rival_max_bid'], 4_100_000)
            self.assertEqual(payload['settlement']['blind_box_value'], 7_500_000)
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ds = save_settlement_sample(data_dir, recorder.stamp, blank, summary, {'rival_max_bid': 4_100_000})
            rows = [json.loads(line) for line in ds.read_text('utf-8').splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['z_count'], 1)
            self.assertTrue((data_dir / 'crops' / 'Z_战术装备_1x2_1100000' / f'{recorder.stamp}_r0c0.png').is_file())


if __name__ == '__main__':
    unittest.main()
