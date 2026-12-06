from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import Fact
from auction_tycoon.strategy import Clue
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios
from auction_tycoon.voi import VoiEvaluation, evaluate_clue_voi


class Test125Z1ToZ2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_z1_category_and_grade_outline_voi_1607_replay(self) -> None:
        # Exact 16:07:26 Round-1 buy state (cells=2, 工业物资 complete)
        board_1607 = (
            BoardItem(6, 11, 1, 1, 1, 'B', '工业物资', ((6, 11),), True, False),
            BoardItem(8, 10, 1, 1, 1, 'C', '工业物资', ((8, 10),), True, False),
        )
        facts_1607 = (Fact('category', '工业物资', 'complete', 1),)
        dist = simulate_board_scenarios(board_1607, facts_1607, self.catalog)
        bv = estimate_board(board_1607, facts_1607, self.catalog)

        # Category outline for open high-value category 收藏纪念 must exceed 6,000 cleanly
        ev_collect = evaluate_clue_voi('显示收藏纪念类藏品的轮廓', 6_000, dist, board_1607, facts_1607, self.catalog, round_no=1)
        self.assertTrue(ev_collect.supported)
        self.assertGreater(ev_collect.voi, 6_000)
        self.assertGreater(ev_collect.net_value, 0)

        # Round-1 buy plan selects 显示收藏纪念类藏品的轮廓 (slot 0) rather than skipping empty-handed
        clues = (
            Clue(0, '显示收藏纪念类藏品的轮廓', 6_000, (100, 100)),
            Clue(1, '随机显示1件藏品的轮廓和品类', 6_000, (101, 100)),
            Clue(2, '随机显示5件藏品的品类', 6_000, (102, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv.cells, board_1607, facts_1607, bv, dist, self.catalog,
            remaining=100_000, clue_budget=100_000, round_no=1,
        )
        self.assertEqual(plan.chosen, clues[0])

        # Grade outlines: Z/S informative; C non-informative
        ev_z = evaluate_clue_voi('显示z级藏品的轮廓', 6_000, dist, board_1607, facts_1607, self.catalog, round_no=1)
        ev_s = evaluate_clue_voi('显示s级藏品的轮廓', 6_000, dist, board_1607, facts_1607, self.catalog, round_no=1)
        ev_c = evaluate_clue_voi('显示c级藏品的轮廓', 6_000, dist, board_1607, facts_1607, self.catalog, round_no=1)
        self.assertGreater(ev_z.voi, 20_000)
        self.assertGreater(ev_s.voi, 6_000)
        self.assertEqual(ev_c.voi, 0)

        # T5 regression guard: completed category or accounted confirmed grade stays VOI=0
        ev_done_cat = evaluate_clue_voi('显示工业物资类藏品的轮廓', 6_000, dist, board_1607, facts_1607, self.catalog, round_no=1)
        self.assertEqual(ev_done_cat.voi, 0)

        s_board = (BoardItem(0, 0, 2, 2, 4, 'S', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),)
        s_facts = (Fact('grade', 'S', 'count', 1),)
        s_dist = simulate_board_scenarios(s_board, s_facts, self.catalog)
        ev_done_s = evaluate_clue_voi('显示s级藏品的轮廓', 6_000, s_dist, s_board, s_facts, self.catalog, round_no=1)
        self.assertEqual(ev_done_s.voi, 0)

    def test_z2_round1_extreme_low_coverage_opening_floor_and_isolation(self) -> None:
        board_2 = (
            BoardItem(6, 11, 1, 1, 1, 'B', '工业物资', ((6, 11),), True, False),
            BoardItem(8, 10, 1, 1, 1, 'C', '工业物资', ((8, 10),), True, False),
        )
        facts_done_ind = (Fact('category', '工业物资', 'complete', 1),)
        dist = simulate_board_scenarios(board_2, facts_done_ind, self.catalog)
        bv = estimate_board(board_2, facts_done_ind, self.catalog)

        # Synthetic zero-VOI pool matching Round 1 opening buy:
        # slot 0 = redundant finished category outline (must stay blocked!)
        # slot 1 = 1-item reveal (< 3 items, not opening map clue)
        # slot 2 = 5-item reveal (qualifies as Z2 opening map clue <= 6,000!)
        clues_mix = (
            Clue(0, '显示工业物资类藏品的轮廓', 6_000, (100, 100)),
            Clue(1, '随机显示1件藏品的轮廓和品类', 6_000, (101, 100)),
            Clue(2, '随机显示5件藏品的品类', 6_000, (102, 100)),
        )
        zero_rank = {
            0: VoiEvaluation(clues_mix[0].text, 'category_工业物资_outline_complete', 0, -6_000, 'completed', True),
            1: VoiEvaluation(clues_mix[1].text, 'reveal_1_OC', 0, -6_000, 'zero', True),
            2: VoiEvaluation(clues_mix[2].text, 'reveal_5_C', 0, -6_000, 'zero', True),
        }
        with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=zero_rank):
            # 1) round_no=1 & visible=2 < 20 -> buys non-redundant 5-item opening card at 6,000 cap
            plan_r1 = select_clue_plan(
                clues_mix, clues_mix, 2, board_2, facts_done_ind, bv, dist, self.catalog,
                remaining=100_000, clue_budget=100_000, round_no=1,
            )
            self.assertEqual(plan_r1.chosen, clues_mix[2])
            self.assertEqual(plan_r1.price_limits[clues_mix[2].text], 6_000)

            # 2) Same pool at round_no=2 -> strict isolation, stays None
            plan_r2 = select_clue_plan(
                clues_mix, clues_mix, 2, board_2, facts_done_ind, bv, dist, self.catalog,
                remaining=100_000, clue_budget=100_000, round_no=2,
            )
            self.assertIsNone(plan_r2.chosen)

            # 3) Same pool at round_no=1 with visible=20 >= 20 -> strict isolation, stays None
            plan_v20 = select_clue_plan(
                clues_mix, clues_mix, 20, board_2, facts_done_ind, bv, dist, self.catalog,
                remaining=100_000, clue_budget=100_000, round_no=1,
            )
            self.assertIsNone(plan_v20.chosen)

            # 4) Price > 6,000 stays skipped even in Round 1 < 20 cells
            clues_8k = (Clue(2, '随机显示5件藏品的品类', 8_000, (102, 100)),)
            zero_8k = {2: VoiEvaluation(clues_8k[0].text, 'reveal_5_C', 0, -8_000, 'zero', True)}
            with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=zero_8k):
                plan_8k = select_clue_plan(
                    clues_8k, clues_8k, 2, board_2, facts_done_ind, bv, dist, self.catalog,
                    remaining=100_000, clue_budget=100_000, round_no=1,
                )
                self.assertIsNone(plan_8k.chosen)


if __name__ == '__main__':
    unittest.main()
