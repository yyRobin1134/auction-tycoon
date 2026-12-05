from dataclasses import replace
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import assess_clue, select_clue_plan
from auction_tycoon.facts import Fact
from auction_tycoon.strategy import Clue, choose_clue
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios


def _item(row: int, col: int, w: int, h: int, grade: str | None, category: str | None, price: int | None = None) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, True, price is not None, price)


class TestCluePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_1917_highest_value_limit_accepts_18000(self) -> None:
        board = (
            _item(0, 0, 3, 4, 'S', '收藏纪念'),
            _item(0, 3, 1, 2, 'S', None),
            _item(0, 4, 3, 2, 'S', '收藏纪念'),
            _item(0, 8, 4, 3, 'S', '收藏纪念'),
            _item(4, 11, 1, 1, 'S', '音像文件'),
            _item(5, 11, 1, 2, 'S', '音像文件'),
            _item(6, 10, 1, 2, 'S', '收藏纪念'),
            _item(7, 11, 1, 1, 'S', '收藏纪念'),
        )
        facts = (Fact('grade', 'S', 'count', 11), Fact('grade', 'C', 'count', 2))
        bv = estimate_board(board, facts, self.catalog)
        clues = (
            Clue(0, '随机显示4件藏品的轮廓', 4_000, (100, 100), None),
            Clue(1, '随机显示1件最高价值藏品的轮廓、品质和品类', 18_000, (101, 100), 12_000),
            Clue(2, '随机显示5件藏品的轮廓', 5_000, (102, 100), None),
        )
        assessments = {c.text: assess_clue(c.text, bv.cells, board, facts, bv, self.catalog, 100_000) for c in clues}
        priorities = {t: p for t, (p, _, _) in assessments.items()}
        limits = {t: lim for t, (_, _, lim) in assessments.items() if lim is not None}
        self.assertGreaterEqual(limits[clues[1].text], 18_000)
        picked = choose_clue(clues, remaining=84_000, budget=100_000, tracked_slot=1, reserved=6_000,
                             priorities=priorities, price_limits=limits)
        self.assertEqual(picked, clues[1])

    def test_1838_and_1951_controls_preserved(self) -> None:
        # 18:38 R2: highest complete info beats ordinary 3-item outline+category at 6,000
        clues_1838 = (
            Clue(0, '随机显示3件藏品的轮廓和品类', 6_000, (100, 100)),
            Clue(1, '所有b级藏品的总占格数为?格', 6_000, (101, 100)),
            Clue(2, '随机显示1件最高品质的藏品的完整信息', 6_000, (102, 100)),
        )
        assessments = {c.text: assess_clue(c.text, 21, (), (Fact('grade', 'S', 'cells', 40),), None, self.catalog, 100_000)
                       for c in clues_1838}
        picked = choose_clue(
            clues_1838, remaining=94_000, budget=100_000,
            priorities={t: p for t, (p, _, _) in assessments.items()},
            price_limits={t: lim for t, (_, _, lim) in assessments.items() if lim is not None},
        )
        self.assertEqual(picked, clues_1838[2])

        # 19:51 R2: 13-item coverage with grade+category chooses 3-item full info over 6-item partial at 6,000
        geometry = (
            (0, 0, 2, 2, 'A'), (0, 2, 2, 2, 'A'), (0, 4, 2, 2, 'A'), (0, 6, 3, 1, 'A'), (0, 9, 2, 1, 'A'),
            (2, 0, 2, 1, 'B'), (2, 2, 2, 1, 'B'), (2, 4, 2, 1, 'B'), (3, 0, 3, 1, 'C'), (3, 3, 2, 1, 'C'),
            (4, 0, 2, 2, 'S'), (4, 2, 3, 1, 'S'), (5, 2, 2, 1, None),
        )
        groups = ('工业物资',) * 9 + ('珠宝饰品',) * 3 + ('音像文件',)
        board_1951 = tuple(_item(*row, grp) for row, grp in zip(geometry, groups))
        facts_1951 = (Fact('grade', 'A', 'cells', 33), Fact('category', '珠宝饰品', 'complete', 1))
        clues_1951 = (
            Clue(0, '随机显示3件藏品的完整信息', 6_000, (100, 100)),
            Clue(1, '随机显示6件藏品的轮廓、品质和品类', 6_000, (101, 100)),
            Clue(2, '随机显示2件藏品的品质和轮廓', 6_000, (102, 100)),
        )
        assess_1951 = {c.text: assess_clue(c.text, 37, board_1951, facts_1951, None, self.catalog, 100_000)
                       for c in clues_1951}
        self.assertEqual((assess_1951[clues_1951[0].text][0], assess_1951[clues_1951[0].text][2]), (4, 15_000))
        picked_1951 = choose_clue(
            clues_1951, remaining=94_000, budget=100_000,
            priorities={t: p for t, (p, _, _) in assess_1951.items()},
            price_limits={t: lim for t, (_, _, lim) in assess_1951.items() if lim is not None},
        )
        self.assertEqual(picked_1951, clues_1951[0])

    def test_highest_grade_question_skipped_when_z_on_board(self) -> None:
        board = (_item(0, 0, 1, 2, 'Z', '战术装备'),)
        p, _, _ = assess_clue('本场藏品的最高品质为?', 2, board, (), None, self.catalog, 100_000)
        self.assertEqual(p, 0)

    def test_voi_selection_and_dual_ranking_with_fallback(self) -> None:
        board = (
            _item(0, 0, 3, 4, 'S', '收藏纪念'),
            _item(0, 3, 1, 2, 'S', None),
            _item(0, 4, 3, 2, 'S', '收藏纪念'),
            _item(0, 8, 4, 3, 'S', '收藏纪念'),
            _item(4, 11, 1, 1, 'S', '音像文件'),
            _item(5, 11, 1, 2, 'S', '音像文件'),
            _item(6, 10, 1, 2, 'S', '收藏纪念'),
            _item(7, 11, 1, 1, 'S', '收藏纪念'),
        )
        facts = (Fact('grade', 'S', 'count', 11), Fact('grade', 'C', 'count', 2))
        bv = estimate_board(board, facts, self.catalog)
        dist = simulate_board_scenarios(board, facts, self.catalog)
        clues = (
            Clue(0, '随机显示4件藏品的轮廓', 4_000, (100, 100)),
            Clue(1, '随机显示1件最高价值藏品的轮廓、品质和品类', 18_000, (101, 100)),
            Clue(2, '随机显示5件藏品的轮廓', 5_000, (102, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv.cells, board, facts, bv, dist, self.catalog,
            remaining=94_000, clue_budget=100_000,
        )
        self.assertTrue(plan.used_voi)
        self.assertEqual(plan.chosen, clues[1])
        self.assertGreater(plan.voi_evals[1].net_value, 0)
        self.assertEqual(len(plan.voi_ranking), 3)
        self.assertEqual(len(plan.legacy_ranking), 3)

        # Missing scenario_dist cleanly falls back to legacy selection
        fallback = select_clue_plan(
            clues, clues, bv.cells, board, facts, bv, None, self.catalog,
            remaining=94_000, clue_budget=100_000,
        )
        self.assertFalse(fallback.used_voi)
        self.assertEqual(fallback.chosen, clues[1])

        # 19:51 R2 (37 格、约 21 件未见): VOI 优先 6 件多属性，且 3 件完整高于 2 件轮廓品质
        geometry = (
            (0, 0, 2, 2, 'A'), (0, 2, 2, 2, 'A'), (0, 4, 2, 2, 'A'), (0, 6, 3, 1, 'A'), (0, 9, 2, 1, 'A'),
            (2, 0, 2, 1, 'B'), (2, 2, 2, 1, 'B'), (2, 4, 2, 1, 'B'), (3, 0, 3, 1, 'C'), (3, 3, 2, 1, 'C'),
            (4, 0, 2, 2, 'S'), (4, 2, 3, 1, 'S'), (5, 2, 2, 1, None),
        )
        groups = ('工业物资',) * 9 + ('珠宝饰品',) * 3 + ('音像文件',)
        board_1951 = tuple(_item(*row, grp) for row, grp in zip(geometry, groups))
        facts_1951 = (Fact('grade', 'A', 'cells', 33), Fact('category', '珠宝饰品', 'complete', 1))
        dist_1951 = simulate_board_scenarios(board_1951, facts_1951, self.catalog)
        clues_1951 = (
            Clue(0, '随机显示3件藏品的完整信息', 6_000, (100, 100)),
            Clue(1, '随机显示6件藏品的轮廓、品质和品类', 6_000, (101, 100)),
            Clue(2, '随机显示2件藏品的品质和轮廓', 6_000, (102, 100)),
        )
        plan_1951 = select_clue_plan(
            clues_1951, clues_1951, 37, board_1951, facts_1951, estimate_board(board_1951, facts_1951, self.catalog),
            dist_1951, self.catalog, remaining=94_000, clue_budget=100_000,
        )
        self.assertTrue(plan_1951.used_voi)
        self.assertEqual(plan_1951.chosen, clues_1951[1])
        self.assertGreater(plan_1951.voi_evals[1].net_value, 0)
        self.assertGreater(plan_1951.voi_evals[0].voi, plan_1951.voi_evals[2].voi)

        # check-060 R4 (48 格已有 12 件完整品质品类、仅缺图案价格): VOI 优先 2 件完整信息
        board_r4 = (
            tuple(_item(0, col * 2, 2, 2, grade, '工业物资') for col, grade in enumerate(('S', 'S', 'A', 'A', 'B', 'C')))
            + tuple(_item(2, col * 2, 2, 2, grade, '收藏纪念') for col, grade in enumerate(('A', 'A', 'S', 'C', 'B', 'A')))
        )
        dist_r4 = simulate_board_scenarios(board_r4, (), self.catalog)
        clues_r4 = (
            Clue(0, '随机显示2件藏品的完整信息', 6_000, (100, 100)),
            Clue(1, '随机显示3件藏品的轮廓和品类', 6_000, (101, 100)),
        )
        plan_r4 = select_clue_plan(
            clues_r4, clues_r4, 48, board_r4, (), estimate_board(board_r4, (), self.catalog),
            dist_r4, self.catalog, remaining=70_000, clue_budget=100_000,
        )
        self.assertEqual(plan_r4.chosen, clues_r4[0])
        self.assertGreater(plan_r4.voi_evals[0].net_value, plan_r4.voi_evals[1].net_value)

        # 已确认信息在 VOI 下返回 0 且跳过购买
        z_board = (_item(0, 0, 1, 2, 'Z', '战术装备', 1_100_000),)
        z_facts = (Fact('all', '', 'max_price', 1_100_000),)
        z_clues = (
            Clue(0, '本场藏品的最高品质为?级', 6_000, (100, 100)),
            Clue(1, '随机显示1件最高价值藏品的完整信息', 6_000, (101, 100)),
        )
        plan_done = select_clue_plan(
            z_clues, z_clues, 2, z_board, z_facts, estimate_board(z_board, z_facts, self.catalog),
            simulate_board_scenarios(z_board, z_facts, self.catalog), self.catalog, remaining=90_000, clue_budget=100_000,
        )
        self.assertIsNone(plan_done.chosen)
        self.assertEqual(plan_done.voi_evals[0].voi, 0)
        self.assertEqual(plan_done.voi_evals[1].voi, 0)


if __name__ == '__main__':
    unittest.main()
