from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact, is_highest_value_reveal_clue
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.simulator import (
    SimulationParams, _parse_board, _parse_facts, compare_strategies, ev_optimal_bid_cap,
    load_backtest_cases, load_recorded_matches, simulate_case,
)
from auction_tycoon.strategy import BID_STEP, STARTING_BID
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios
from auction_tycoon.voi import evaluate_clue_voi
from tools.data_paths import configured_data_path


class Test128C1ToC4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_c1_high_coverage_deterministic_unlock_and_trap_guard(self) -> None:
        # 1) Deterministic high-coverage board (>=60 cells, zero premium spread) unlocks safe non-Z residual
        items_78 = tuple(
            BoardItem(
                r, c, 3, 2, 6, 'S', '收藏纪念',
                tuple((rr, cc) for rr in range(r, r + 2) for cc in range(c, c + 3)),
                True, True, 480_000,
            )
            for r in (0, 2, 4, 6) for c in (0, 3, 6)
        ) + (
            BoardItem(
                8, 0, 3, 2, 6, 'S', '收藏纪念',
                tuple((rr, cc) for rr in range(8, 10) for cc in range(3)),
                True, True, 480_000,
            ),
        )
        self.assertEqual(sum(i.cells or 0 for i in items_78), 78)
        dist = simulate_board_scenarios(items_78, (Fact('grade', 'Z', 'count', 0), Fact('category', '收藏纪念', 'complete', 1)), self.catalog)
        cap = ev_optimal_bid_cap(dist, 120_000, 20_000_000, rival_highest=None)
        self.assertIsNotNone(cap)
        self.assertGreater(cap, 5_600_000)

        # 2) Live & archived backtest verification when local matches exist
        arch_path = ROOT / 'tests' / 'fixtures' / 'backtest_cases.json'
        arch_cases = load_backtest_cases(arch_path)
        comp_arch = compare_strategies(arch_cases, self.catalog)
        self.assertEqual(comp_arch['ev_optimal'].unsafe_count, 0)
        self.assertEqual(comp_arch['baseline'].unsafe_count, 0)
        self.assertGreaterEqual(comp_arch['ev_optimal'].total_profit, 12_000_000)

        m_dir = configured_data_path('matches')
        if m_dir is not None and m_dir.is_dir():
            live_cases = load_recorded_matches(m_dir)
            comp_live = compare_strategies(live_cases, self.catalog)
            self.assertEqual(comp_live['ev_optimal'].unsafe_count, 0)
            self.assertGreaterEqual(comp_live['ev_optimal'].total_profit, 19_000_000)
            by_name = {c.name: c for c in live_cases}
            ev_params = SimulationParams(use_rival_signal=True, use_ev_cap=True)
            for name, floor_cap in (
                ('20261206_192056', 7_200_000),
                ('20261206_192620', 7_200_000),
                ('20261206_231430', 10_600_000),
                ('20261206_232404', 5_000_000),
            ):
                if name in by_name:
                    c = by_name[name]
                    d = simulate_board_scenarios(c.board, c.facts, self.catalog)
                    legal_floor = STARTING_BID + (floor_cap - STARTING_BID) // BID_STEP * BID_STEP
                    self.assertGreaterEqual(ev_optimal_bid_cap(d, 100_000 + c.spend, c.balance), legal_floor, name)
            if '20261206_231430' in by_name:
                r2314 = simulate_case(by_name['20261206_231430'], self.catalog, ev_params)
                self.assertTrue(r2314.won)
                self.assertFalse(r2314.unsafe_overbid)
            if '20261206_231820' in by_name:
                c_trap = by_name['20261206_231820']
                d_trap = simulate_board_scenarios(c_trap.board, c_trap.facts, self.catalog)
                self.assertLessEqual(ev_optimal_bid_cap(d_trap, 100_000 + c_trap.spend, c_trap.balance), 3_350_000)
                r_trap = simulate_case(c_trap, self.catalog, ev_params, d_trap)
                self.assertEqual(r_trap.grid_cap, 0)
                self.assertFalse(r_trap.unsafe_overbid)

    def test_c2_bare_open_average_outlier_suppressed_and_paired_preserved(self) -> None:
        low_board = (
            BoardItem(0, 0, 2, 2, 4, 'B', '日用服饰', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 2, 2, 4, 'C', None, ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
            BoardItem(4, 0, 3, 2, 6, 'S', '音像文件', tuple((r, c) for r in range(4, 6) for c in range(3)), True, False),
            BoardItem(6, 0, 2, 2, 4, 'A', None, ((6, 0), (6, 1), (7, 0), (7, 1)), True, False),
        )
        d18 = simulate_board_scenarios(low_board, (), self.catalog)
        ev_bare = evaluate_clue_voi('音像文件类藏品的平均单件价值为', 4_000, d18, low_board, (), self.catalog, round_no=1)
        ev_zc = evaluate_clue_voi('所有z级藏品的总数量为?件', 6_000, d18, low_board, (), self.catalog, round_no=1)
        self.assertTrue(ev_bare.supported)
        self.assertEqual(ev_bare.kind, 'category_音像文件_per_item')
        self.assertLess(ev_bare.voi, ev_zc.voi)

        # 没有剩余藏品候选时，品类均价仍可使用完整图鉴。
        ev_empty_remaining = evaluate_clue_voi(
            '音像文件类藏品的平均单件价值为', 4_000,
            replace(d18, non_z_catalog=()), low_board, (), self.catalog, round_no=1,
        )
        self.assertTrue(ev_empty_remaining.supported)
        self.assertEqual(ev_empty_remaining.kind, ev_bare.kind)

        # Paired/complete category averages keep full high VOI
        p2324 = configured_data_path('matches', '20261206_232404.json')
        if p2324 is not None and p2324.is_file():
            snap = json.loads(p2324.read_text(encoding='utf-8'))['final_snapshots'][-1]
            b2324 = _parse_board(snap['board'])
            f2324 = tuple(f for f in _parse_facts(snap['facts']) if not (f.group == '音像文件' and f.metric == 'per_item'))
            d2324 = simulate_board_scenarios(b2324, f2324, self.catalog)
            ev_comp = evaluate_clue_voi('音像文件类藏品的平均单件价值为', 6_000, d2324, b2324, f2324, self.catalog, round_no=4)
            self.assertTrue(ev_comp.supported)
            self.assertGreater(ev_comp.voi, 100_000)

    def test_c3_highest_value_variants_and_highest_grade_cells_voi(self) -> None:
        self.assertTrue(is_highest_value_reveal_clue('随机显示1件最高价值藏品的品质和品类'))
        self.assertTrue(is_highest_value_reveal_clue('随机显示1件最高价值藏品的品类'))

        open_board = (
            BoardItem(0, 0, 2, 2, 4, 'S', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 2, 2, 4, 'A', '工业物资', ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
        )
        d_open = simulate_board_scenarios(open_board, (), self.catalog)
        for text in ('随机显示1件最高价值藏品的品质和品类', '随机显示1件最高价值藏品的品类'):
            ev = evaluate_clue_voi(text, 6_000, d_open, open_board, (), self.catalog, round_no=3)
            self.assertTrue(ev.supported, text)
            self.assertEqual(ev.kind, 'highest_value', text)

        ev_hgc = evaluate_clue_voi('随机1件最高品质藏品的占格数为?格', 6_000, d_open, open_board, (), self.catalog, round_no=1)
        self.assertTrue(ev_hgc.supported)
        self.assertEqual(ev_hgc.kind, 'highest_grade_cells')
        self.assertGreater(ev_hgc.voi, 0)

        ev_hgc_val = evaluate_clue_voi('随机1件最高品质藏品的占格数为4格', 6_000, d_open, open_board, (), self.catalog, round_no=1)
        self.assertEqual((ev_hgc_val.kind, ev_hgc_val.voi), ('highest_grade_cells_known', 0))

        # Unique accounted top grade with all items outline_confirmed -> known VOI=0
        z_board = (
            BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
        )
        z_facts = (Fact('grade', 'Z', 'count', 1),)
        d_z_done = simulate_board_scenarios(z_board, z_facts, self.catalog)
        ev_z_known = evaluate_clue_voi('随机1件最高品质藏品的占格数为?格', 6_000, d_z_done, z_board, z_facts, self.catalog, round_no=2)
        self.assertEqual((ev_z_known.kind, ev_z_known.voi), ('highest_grade_cells_known', 0))

    def test_c4_51_reconciled_retrain_and_all_76_z_crops(self) -> None:
        bundled = LocalAiBundle.load(None)
        meta = bundled.meta or {}
        r1 = meta.get('r1_embedder') or {}
        self.assertGreaterEqual(int(meta.get('reconciled_live_count') or 0), 51)
        self.assertGreaterEqual(int(r1.get('fused_real_crops') or 0), 1730)
        self.assertEqual(float(r1.get('z_hard_top1_acc') or 0.0), 1.0)
        self.assertGreaterEqual(float(r1.get('holdout_real_crop_acc') or 0.0), 0.995)
        self.assertEqual(float(r1.get('z_holdout_real_crop_acc') or 0.0), 1.0)
        gate = meta.get('auto_gate') or {}
        self.assertTrue(gate.get('passed'))
        self.assertTrue(gate.get('deployed'))

        crops_dir = configured_data_path('crops')
        if crops_dir is not None and crops_dir.is_dir() and bundled.embedder is not None:
            tot = ok = 0
            for d in sorted(crops_dir.glob('Z_*')):
                parts = d.name.split('_')
                g, mc, wh, pr_s = parts[0], parts[1], parts[2], parts[3]
                w, h = map(int, wh.split('x'))
                for p in sorted(d.glob('*.png')):
                    tot += 1
                    rgb = cv2.cvtColor(
                        cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB,
                    )
                    m = bundled.embedder.match_crop(rgb, g, w, h, min_similarity=0.75, min_margin=0.05)
                    if m is not None and m.category == mc and m.price == int(pr_s):
                        ok += 1
            self.assertGreaterEqual(tot, 76)
            self.assertEqual(ok, tot)


if __name__ == '__main__':
    unittest.main()
