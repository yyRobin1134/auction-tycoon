from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

import numpy as np

from test_1210_e1_to_e5 import _make_app
from auction_tycoon.app import ClueSettlement, PendingPurchase
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import Fact, is_highest_shape_clue
from auction_tycoon.screen import ClueCard, View
from auction_tycoon.settlement import (GRID_DX, GRID_DY, GRID_X0, GRID_Y0, SettlementSummary,
                                       reconcile_settlement, segment_settlement_items)
from auction_tycoon.strategy import Clue, Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import build_voi_context, evaluate_clue_voi


ROOT = Path(__file__).resolve().parents[1]
HIGHEST_VALUE_OUTLINE_CATEGORY = '随机显示1件最高价值藏品的轮廓和品类'
HIGHEST_VALUE_CATEGORY = '随机显示1件最高价值藏品的品类'


class Test1211F1ToF4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture = json.loads((ROOT / 'tests/fixtures/buy_082456.json').read_text(encoding='utf-8'))
        cls.board = tuple(
            BoardItem(r, c, w, h, w * h, grade, category,
                      tuple((rr, cc) for rr in range(r, r + h) for cc in range(c, c + w)),
                      True, highest_quality=highest)
            for r, c, w, h, grade, category, highest in fixture['board']
        )
        cls.facts = tuple(Fact(*args) for args in fixture['facts'])
        cls.clues = tuple(Clue(slot, title, price, (0, 0)) for slot, title, price in fixture['cards'])
        cls.catalog = load_catalog()
        cls.dist = simulate_board_scenarios(cls.board, cls.facts, cls.catalog)

    def test_f1_reconstructed_56_cell_buy_selects_the_whole_box_outline(self) -> None:
        value = summarize_distribution(self.dist)
        self.assertEqual(value.cells, 56)
        plan = select_clue_plan(
            self.clues, self.clues, value.cells, self.board, self.facts, value, self.dist, self.catalog,
            90_000, 100_000, decision_cost=110_000, round_no=3, phase='buy',
        )
        all_outline = self.clues[2]
        self.assertEqual(plan.chosen, all_outline)
        self.assertEqual(plan.voi_evals[all_outline.slot].kind, 'all_outline')
        self.assertGreater(plan.voi_evals[all_outline.slot].voi, 500_000)
        self.assertIsNone(next(row['limit'] for row in plan.legacy_ranking if row['slot'] == all_outline.slot))
        constrained = build_voi_context(self.dist, self.catalog, bid_ceiling=600_000)
        exhausted = evaluate_clue_voi(all_outline.text, all_outline.price, self.dist, self.board,
                                       self.facts, self.catalog, context=constrained)
        self.assertEqual(exhausted.voi, 0)

    def test_f1b_full_box_reveal_retains_information_at_14_and_30_cells(self) -> None:
        # Partial boards with a known Z silhouette whose price is still widely uncertain.
        cases = (
            (14, (5, 8, 9), (2, 0)),
            (30, (1, 4, 5, 7, 10, 11, 13, 14, 17, 18), (7, 8)),
        )
        for coverage, indices, z_pos in cases:
            with self.subTest(coverage=coverage):
                board = tuple(
                    replace(item, grade='Z', category=None) if (item.row, item.col) == z_pos else item
                    for item in (self.board[idx] for idx in indices)
                )
                dist = simulate_board_scenarios(board, (), self.catalog)
                self.assertEqual(dist.cells, coverage)
                self.assertIsNotNone(dist.premium_range)
                self.assertGreaterEqual(dist.premium_range[3] - dist.premium_range[2], 1_000_000)
                context = build_voi_context(dist, self.catalog)
                outline, grade, outline_and_grade, complete = (
                    evaluate_clue_voi(f'显示所有藏品的{fields}', 6_000, dist, board, (), self.catalog, context=context).voi
                    for fields in ('轮廓', '品质', '轮廓和品质', '完整信息')
                )
                self.assertGreater(outline, 6_000)
                self.assertGreater(grade, 0)
                self.assertGreaterEqual(outline_and_grade, max(outline, grade))
                self.assertGreaterEqual(complete, outline_and_grade)

    def test_f1_scoped_templates_and_closed_outline(self) -> None:
        titles = {
            '显示所有藏品的轮廓': 'all_outline',
            '显示所有藏品的轮廓和品质': 'all_grade_outline',
            '显示所有藏品的品质': 'all_grade',
            '揭示全部藏品的品类': 'all_category',
            '显示所有藏品的完整信息': 'all_complete',
            '显示收藏纪念类藏品的品质': 'category_收藏纪念_grade_known',
            '显示收藏纪念类藏品的完整信息': 'category_收藏纪念_complete',
            '显示所有S级藏品的品类': 'grade_S_category',
            '显示所有Z级藏品的品类': 'grade_Z_category',
            '显示所有S级藏品的完整信息': 'grade_S_complete',
            '显示所有占格恰好为1格的藏品的轮廓': 'size_1_outline',
            '显示所有占格恰好为6格的藏品的品质': 'size_6_grade',
            '显示所有占格恰好为6格的藏品的品类': 'size_6_category',
            '随机显示1件最高品质藏品的品质和轮廓': 'highest_shape',
        }
        ctx = build_voi_context(self.dist, self.catalog)
        for title, kind in titles.items():
            with self.subTest(title=title):
                ev = evaluate_clue_voi(title, 6_000, self.dist, self.board, self.facts, self.catalog, context=ctx)
                self.assertTrue(ev.supported)
                self.assertEqual(ev.kind, kind)
        self.assertFalse(is_highest_shape_clue('随机显示1件最高品质藏品的完整信息'))
        closed = self.facts + (Fact('all', '', 'cells', 56),)
        dist = simulate_board_scenarios(self.board, closed, self.catalog)
        ev = evaluate_clue_voi('显示所有藏品的轮廓', 6_000, dist, self.board, closed, self.catalog)
        self.assertEqual((ev.kind, ev.voi), ('all_outline_known', 0))

    def test_f2_confirmed_unbound_purchase_does_not_buy_its_category_twice(self) -> None:
        with TemporaryDirectory() as directory:
            app, clicks = _make_app(self.catalog, Path(directory))
            now = monotonic()
            app.pending_purchase = PendingPurchase(HIGHEST_VALUE_OUTLINE_CATEGORY, 6_000, 0, now, 1, 0)
            waiting = View('buy', Evidence(), round_no=1, seconds=15, spend=0)
            self.assertFalse(app.handle_clue(waiting, waiting, now))
            self.assertFalse(app.revealed_hv_fields)
            paid = replace(waiting, purchases=1, clue_cards=(
                ClueCard(0, HIGHEST_VALUE_OUTLINE_CATEGORY, None, None, 'purchased'),
            ))
            self.assertTrue(app.handle_clue(paid, waiting, now))
            self.assertEqual(app.revealed_hv_fields, {'outline', 'category'})
            self.assertIsNone(app.highest_outline_offer)
            self.assertEqual(clicks, [])
            chosen = (Clue(0, HIGHEST_VALUE_CATEGORY, 20_000, (10, 10)),
                      Clue(1, '显示收藏纪念类藏品的轮廓', 1, (20, 20)))
            dist = simulate_board_scenarios(self.board, (), self.catalog)
            plan = select_clue_plan(
                chosen, chosen, dist.cells, self.board, (), summarize_distribution(dist), dist, self.catalog,
                94_000, 100_000, round_no=1, phase='clue', revealed_hv_fields=app.revealed_hv_fields,
            )
            self.assertEqual(plan.voi_evals[0].kind, 'highest_value_known')
            self.assertEqual(plan.voi_evals[0].voi, 0)
            self.assertEqual(plan.chosen, chosen[1])
            full = evaluate_clue_voi('随机显示1件最高价值藏品的完整信息', 6_000, dist, self.board, (), self.catalog,
                                    revealed_hv_fields=app.revealed_hv_fields)
            self.assertEqual(full.kind, 'highest_value')
            app.handle_init()
            self.assertFalse(app.revealed_hv_fields)

    def test_f2_only_a_won_clue_marks_its_attributes(self) -> None:
        with TemporaryDirectory() as directory:
            app, _ = _make_app(self.catalog, Path(directory))
            lost = View('final', Evidence(), round_no=1, spend=6_000)
            won = replace(lost, spend=26_000)
            for view, fields in ((lost, set()), (won, {'outline', 'category'})):
                app.clue_settlement = ClueSettlement(1, 20_000, 6_000, HIGHEST_VALUE_OUTLINE_CATEGORY)
                app.clue_reserved = 20_000
                app.settle_clue_reservation(view, view)
                self.assertEqual(app.revealed_hv_fields, fields)

    def test_f3_dark_icon_does_not_split_case_but_full_divider_splits_adjacent_items(self) -> None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for c0 in (0, 3):
            x0 = round(GRID_X0 + c0 * GRID_DX)
            x2 = round(GRID_X0 + (c0 + 2) * GRID_DX) - 4
            y0, y1 = round(GRID_Y0), round(GRID_Y0 + GRID_DY) - 4
            image[y0:y1, x0:x2] = (185, 115, 225)
            seam = round(GRID_X0 + (c0 + 1) * GRID_DX) - 2
            image[y0 + (8 if c0 == 0 else 0):y1, seam - 2:seam + 3] = 0
        cells, items = segment_settlement_items(image, match_items=False)
        self.assertEqual(cells, 4)
        self.assertEqual([(item.row, item.col, item.width, item.height, item.grade) for item in items],
                         [(0, 0, 2, 1, 'A'), (0, 3, 1, 1, 'A'), (0, 4, 1, 1, 'A')])

    def test_f3_real_063745_case_matches_catalog_and_reconciles(self) -> None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with np.load(ROOT / 'tests/fixtures/settlement_063745_case.npz') as data:
            image[342:393, 888:990] = data['case_rgb']
        cells, items = segment_settlement_items(image)
        self.assertEqual((cells, len(items)), (2, 1))
        item = items[0]
        self.assertEqual((item.row, item.col, item.width, item.height), (1, 0, 2, 1))
        self.assertEqual((item.grade, item.category, item.price), ('A', '工业物资', 82_000))
        summary = SettlementSummary('lost', 82_000, None, None, None, (), items, cells, (), True)
        result = reconcile_settlement(summary, self.catalog)
        self.assertEqual((result.reconciled, result.residual), (True, 0))
