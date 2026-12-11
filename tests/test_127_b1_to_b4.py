from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import Fact
from auction_tycoon.local_ai import EmbeddingMatch
from auction_tycoon.revealed_matcher import collect_reconciled_crops
from auction_tycoon.settlement import (
    GRID_DX,
    GRID_DY,
    GRID_X0,
    GRID_Y0,
    SettlementItem,
    SettlementSummary,
    reconcile_dataset_file,
    reconcile_settlement,
    save_settlement_sample,
    segment_settlement_items,
)
from auction_tycoon.strategy import Clue
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios
from auction_tycoon.voi import build_voi_context, evaluate_clue_voi


def _item(
    row: int, col: int, w: int, h: int, grade: str | None, category: str | None,
    *, confirmed: bool = True, price: int | None = None,
) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, confirmed, price is not None, price)


class Test127B1ToB4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_b1_z_outline_when_accounted_zero_or_partial_exact(self) -> None:
        base_board = (
            _item(0, 0, 2, 2, 'A', '日用服饰'),
            _item(0, 2, 2, 2, 'B', '工业物资'),
            _item(2, 0, 3, 2, 'A', '战术装备'),
            _item(2, 3, 2, 3, 'S', '收藏纪念'),
        )
        facts = (Fact('grade', 'Z', 'count', 2),)

        # Case 1: Z count=2, 0 Z visible on board -> accounted_grades contains 'Z' and unseen_z_count == 0
        dist_0z = simulate_board_scenarios(base_board, facts, self.catalog)
        self.assertIn('Z', dist_0z.accounted_grades)
        bv_0z = estimate_board(base_board, facts, self.catalog)
        ev_0z = evaluate_clue_voi('显示所有z级藏品的轮廓', 6_000, dist_0z, base_board, facts, self.catalog, round_no=1)
        self.assertEqual(ev_0z.kind, 'grade_Z_outline')
        self.assertGreater(ev_0z.voi, 20_000)

        clues = (
            Clue(0, '随机显示2件藏品的轮廓、品质和品类', 6_000, (100, 100)),
            Clue(1, '显示所有z级藏品的轮廓', 6_000, (101, 100)),
            Clue(2, '随机显示1件藏品的品类', 6_000, (102, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv_0z.cells, base_board, facts, bv_0z, dist_0z, self.catalog,
            remaining=94_000, clue_budget=100_000, round_no=1, phase='buy',
        )
        self.assertEqual(plan.chosen, clues[1])

        # Case 2: 1 Z exact_price already confirmed on board, 2nd Z still hidden
        board_1exact = base_board + (_item(5, 0, 1, 2, 'Z', '音像文件', price=1_150_000),)
        dist_1z = simulate_board_scenarios(board_1exact, facts, self.catalog)
        ev_1z = evaluate_clue_voi('显示所有z级藏品的轮廓', 6_000, dist_1z, board_1exact, facts, self.catalog, round_no=2)
        self.assertEqual(ev_1z.kind, 'grade_Z_outline')
        self.assertGreater(ev_1z.voi, 20_000)

        # Negative guard: both Zs visible and outline_confirmed -> VOI == 0
        board_2z = board_1exact + (_item(5, 1, 1, 1, 'Z', '日用服饰'),)
        dist_2z = simulate_board_scenarios(board_2z, facts, self.catalog)
        ev_2z = evaluate_clue_voi('显示所有z级藏品的轮廓', 4_000, dist_2z, board_2z, facts, self.catalog, round_no=2)
        self.assertEqual(ev_2z.kind, 'grade_Z_outline_known')
        self.assertEqual(ev_2z.voi, 0)

    def test_b2_exact_orientation_priority_tie_ambiguity_and_dirty_crop_guard(self) -> None:
        # 1) Exact orientation (2x1 音像文件 1.5M) must beat 90-degree rotated (1x2 珠宝饰品 1.5M)
        z_missing = SettlementItem(6, 7, 2, 1, 'Z', '战术装备', 1_200_000, 0.55, True)
        known = SettlementItem(0, 0, 3, 2, 'C', '音像文件', 30_000, 0.99, False)
        summary = SettlementSummary(
            outcome='lost',
            blind_box_value=1_530_000,
            winner_spend=1_400_000,
            winner_profit=130_000,
            own_pnl=-100_000,
            rival_pnls=(),
            items=(known, z_missing),
            total_cells=8,
            grade_counts=(('C', 1), ('Z', 1)),
            ready=True,
        )
        rec = reconcile_settlement(summary, self.catalog)
        self.assertTrue(rec.reconciled)
        self.assertEqual(rec.residual, 0)
        fixed = rec.items[1]
        self.assertEqual(fixed.category, '音像文件')
        self.assertEqual(fixed.price, 1_500_000)
        self.assertTrue(fixed.ambiguous)

        # 2) Same-dimension tied cross-category candidates keep ambiguous=True and never write/collect dirty Z crops
        tied_1x1_z = [
            row for row in self.catalog
            if row.grade == 'Z' and row.width == 1 and row.height == 1 and row.price == 850_000
        ]
        # Synthetic ambiguous 1x1 Z price matching >= 2 categories (or verify any tied multi-category case):
        dup_catalog = self.catalog + (
            replace(self.catalog[0], grade='Z', category='日用服饰', width=1, height=1, cells=1, price=777_000),
            replace(self.catalog[0], grade='Z', category='珠宝饰品', width=1, height=1, cells=1, price=777_000),
        )
        z_tied = SettlementItem(0, 0, 1, 1, 'Z', '工业物资', 600_000, 0.40, True)
        sum_tied = SettlementSummary(
            outcome='lost',
            blind_box_value=777_000,
            winner_spend=700_000,
            winner_profit=77_000,
            own_pnl=-100_000,
            rival_pnls=(),
            items=(z_tied,),
            total_cells=1,
            grade_counts=(('Z', 1),),
            ready=True,
        )
        rec_tied = reconcile_settlement(sum_tied, dup_catalog)
        self.assertTrue(rec_tied.reconciled)
        self.assertTrue(rec_tied.items[0].ambiguous)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            save_settlement_sample(data_dir, '20261206_180000', blank, rec_tied)
            # Ambiguous Z crop must NOT be written into crops/ or collected
            self.assertFalse((data_dir / 'crops').exists() and any((data_dir / 'crops').rglob('*.png')))
            self.assertEqual(collect_reconciled_crops(data_dir), ())
            save_settlement_sample(data_dir, '20261206_180001', blank, rec)
            self.assertFalse(any((data_dir / 'crops').rglob('*r6c7.png')))

            # Even if stale dirty Z crop existed before, reconcile_dataset_file removes it when ambiguous
            dirty = data_dir / 'crops' / 'Z_日用服饰_1x1_777000'
            dirty.mkdir(parents=True, exist_ok=True)
            dirty_png = dirty / '20261206_180000_r0c0.png'
            dirty_png.write_bytes(b'dirty')
            reconcile_dataset_file(data_dir, dup_catalog)
            self.assertFalse(dirty_png.exists())
            self.assertFalse(dirty.exists())

    def test_b3_embedder_high_margin_fallback_recovers_z_2x1(self) -> None:
        class MarginFallbackEmbedder:
            def match_crop(self, crop, grade, w, h, *, category=None, min_similarity=0.88, min_margin=0.08):
                if min_similarity <= 0.75 and min_margin >= 0.20:
                    return EmbeddingMatch(1_500_000, '音像文件', grade, 0.7954, 0.2868)
                return None

        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        x1, y1 = round(GRID_X0 + 7 * GRID_DX) + 2, round(GRID_Y0 + 6 * GRID_DY) + 2
        x2, y2 = round(GRID_X0 + 9 * GRID_DX) - 5, round(GRID_Y0 + 7 * GRID_DY) - 5
        blank[y1:y2, x1:x2] = (230, 40, 40)
        cells, items = segment_settlement_items(blank, match_items=True, embedder=MarginFallbackEmbedder())
        self.assertEqual(cells, 2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].category, '音像文件')
        self.assertEqual(items[0].price, 1_500_000)
        self.assertFalse(items[0].ambiguous)

    def test_b4_size_scope_item_and_cell_step_consistency(self) -> None:
        board = (
            _item(0, 0, 3, 2, 'A', '日用服饰'),
            _item(0, 3, 2, 3, 'B', '工业物资'),
            _item(3, 0, 3, 2, 'S', '收藏纪念'),
            _item(3, 3, 2, 2, 'A', '日用服饰'),
            _item(5, 0, 2, 2, 'B', '日用服饰'),
        )
        facts = (Fact('grade', 'S', 'cells', 20),)
        dist = simulate_board_scenarios(board, facts, self.catalog)
        ctx = build_voi_context(dist, self.catalog)

        ev_item = evaluate_clue_voi('所有占格恰好为6格的藏品,其平均单件价值为', 4_000, dist, board, facts, self.catalog, context=ctx, round_no=3)
        ev_cell = evaluate_clue_voi('所有占格恰好为6格的藏品,其平均每格价值为', 4_000, dist, board, facts, self.catalog, context=ctx, round_no=3)
        ev_audio = evaluate_clue_voi('音像文件类藏品的总价值为', 4_000, dist, board, facts, self.catalog, context=ctx, round_no=3)
        self.assertEqual(ev_item.voi, ev_cell.voi)
        self.assertGreater(ev_audio.voi, ev_item.voi)


if __name__ == '__main__':
    unittest.main()
