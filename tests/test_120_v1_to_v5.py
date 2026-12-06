import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.app import AuctionApp
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.screen import Text
from auction_tycoon.settlement import SettlementSummary
from auction_tycoon.simulator import (
    SimulationParams, compare_strategies, ev_optimal_bid_cap, load_recorded_matches,
)
from auction_tycoon.strategy import Clue, STARTING_BID
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import evaluate_clue_voi


def _load_train_module():
    spec = importlib.util.spec_from_file_location('train_local_ai', ROOT / 'tools' / 'train_local_ai.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class Test120V1ToV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_v1_smooth_decay_45_to_75_and_cold_table_snipe_floor(self) -> None:
        # 1) Smooth decay between 45 and 75 eliminates hard drop at exactly 60 cells
        items_60 = tuple(
            BoardItem(r, c, 3, 2, 6, 'S', '收藏纪念',
                      tuple((rr, cc) for rr in range(r, r + 2) for cc in range(c, c + 3)), True, False)
            for r in (0, 2, 4, 6, 8) for c in (0, 3)
        )
        self.assertEqual(sum(i.cells or 0 for i in items_60), 60)
        d60 = simulate_board_scenarios(items_60, (Fact('category', '收藏纪念', 'complete', 1),), self.catalog)
        bv_smooth = summarize_distribution(d60)
        bv_raw = summarize_distribution(d60, low_cov_p10_factor=0.0)
        self.assertGreaterEqual(bv_smooth.bid_value, bv_raw.bid_value)

        # Verify 13:31 live 60-cell board stays smooth (> raw_bid_value) if present
        m_dir = Path(r'../auto/plugin_data/auction_tycoon/matches')
        if (m_dir / '20261206_133147.json').is_file():
            cases = load_recorded_matches(m_dir)
            c1331 = next(c for c in cases if c.name == '20261206_133147')
            d1331 = simulate_board_scenarios(c1331.board, c1331.facts, self.catalog)
            self.assertGreater(summarize_distribution(d1331).bid_value,
                               summarize_distribution(d1331, low_cov_p10_factor=0.0).bid_value)
            # Cold table keeps >= STARTING_BID when p10_val - cost - profit_floor >= 600k
            self.assertGreaterEqual(ev_optimal_bid_cap(d1331, 100_000, 15_000_000, rival_highest=None), STARTING_BID)
            # Aggressive rival 4.6M still backs off cleanly
            self.assertEqual(ev_optimal_bid_cap(d1331, 100_000, 15_000_000, rival_highest=4_600_000), 0)

        # Synthetic cold table snipe check
        small_hi = (
            BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 3, 2, 6, 'S', '收藏纪念', tuple((r, c) for r in range(2, 4) for c in range(3)), True, False),
        )
        d_cold = simulate_board_scenarios(small_hi, (), self.catalog)
        self.assertGreaterEqual(ev_optimal_bid_cap(d_cold, 100_000, 10_000_000, rival_highest=None), STARTING_BID)

    def test_v4_90_degree_rotation_and_bundled_fallback(self) -> None:
        # Bundled weights load cleanly even when data_dir is None or empty
        bundled = LocalAiBundle.load(None)
        self.assertIsNotNone(bundled.embedder)
        local_data = Path(r'../auto/plugin_data/auction_tycoon')
        crop_a = local_data / 'crops' / 'board_A_工业物资_2x1_480000' / '20261206_081842_r9c1.png'
        if crop_a.is_file():
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(crop_a.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rot_cw = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
            m_rot = bundled.embedder.match_crop(rot_cw, 'A', 1, 2, min_similarity=0.84, min_margin=0.20)
            self.assertIsNotNone(m_rot)
            self.assertEqual(m_rot.category, '工业物资')
            self.assertEqual(m_rot.price, 480_000)

    def test_v2_rival_ratio_shift_api_and_v3_voi_pairing_and_late_stop(self) -> None:
        # 1) V2: rival_ratio_center bounded shift executes cleanly
        b_pair = (
            BoardItem(0, 0, 2, 2, 4, 'S', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 3, 2, 6, 'A', '工业物资', tuple((r, c) for r in range(2, 4) for c in range(3)), True, False),
        )
        d_pair = simulate_board_scenarios(b_pair, (), self.catalog)
        c_hi = ev_optimal_bid_cap(d_pair, 100_000, 15_000_000, rival_ratio_center=1.25, rival_ratio_shift=0.5)
        c_lo = ev_optimal_bid_cap(d_pair, 100_000, 15_000_000, rival_ratio_center=0.72, rival_ratio_shift=0.5)
        self.assertIsNotNone(c_hi)
        self.assertIsNotNone(c_lo)

        # 2) V3a: Round 1-2 pairing option VOI bonus lifts unpaired count/cells clues above Round 3
        ev_r1 = evaluate_clue_voi('所有s级藏品的总数量为?件', 6_000, d_pair, b_pair, (), self.catalog, round_no=1)
        ev_r3 = evaluate_clue_voi('所有s级藏品的总数量为?件', 6_000, d_pair, b_pair, (), self.catalog, round_no=3)
        self.assertGreater(ev_r1.voi, ev_r3.voi)
        self.assertIn('配对期权', ev_r1.reason)

        # 3) V3b: Confirmed no-Z low-value box (>=65 cells, highest=S, p80<5.5M) in R3-4 skips 6k clues
        b_low = tuple(
            BoardItem(r, c, 2, 1, 2, 'B', '工业物资', ((r, c), (r, c + 1)), True, True, 3_500)
            for r in range(7) for c in range(0, 10, 2)
        )
        facts_no_z = (Fact('grade', 'S', 'highest_grade', 1),)
        d_low = simulate_board_scenarios(b_low, facts_no_z, self.catalog)
        bv_low = summarize_distribution(d_low)
        clues_r3 = (Clue(0, '随机显示1件藏品的品类', 6_000, (100, 100)),)
        plan = select_clue_plan(
            clues_r3, clues_r3, bv_low.cells, b_low, facts_no_z, bv_low, d_low, self.catalog,
            80_000, 100_000, round_no=3,
        )
        self.assertIsNone(plan.chosen)
        self.assertLessEqual(plan.price_limits[clues_r3[0].text], 3_000)

    def test_v5_auto_gate_rejection_and_milestone_reminder(self) -> None:
        train_mod = _load_train_module()
        local_data = Path(r'../auto/plugin_data/auction_tycoon')
        bad_report = {
            'r1_embedder': {
                'z_hard_top1_acc': 0.92,
                'z_holdout_real_crops': 6,
                'z_holdout_real_crop_acc': 0.50,
                'holdout_real_crops': 10,
                'holdout_real_crop_acc': 0.80,
                'board_probes': {'M01': {'match': False}},
            }
        }
        passed, info = train_mod.evaluate_auto_gates(local_data, bad_report)
        self.assertFalse(passed)
        self.assertGreaterEqual(len(info['reasons']), 3)

        # Milestone reminder check in _finalize_settlement when +10 reconciled live matches reached
        class DummyCtrl:
            is_game_window_ready = True
            class _Win:
                is_win_active = True
            game_win = _Win()

        class DummyOcr:
            @staticmethod
            def run_ocr(*a, **kw):
                return {}

            @staticmethod
            def run_ocr_single_line(*a, **kw):
                return ''

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            class DummyCtx:
                controller = DummyCtrl()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str):
                    return tpath

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            app.local_ai = LocalAiBundle(None, None, None, {'reconciled_live_count': 20})
            app.reconciled_live_count = 29
            s_ok = SettlementSummary('won', 100_000, 600_000, 0, 0, (), (), 10, (), True, True, 0)
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            with patch('auction_tycoon.app.parse_settlement_summary', return_value=s_ok), \
                 patch('auction_tycoon.app.reconcile_settlement', return_value=s_ok), \
                 patch('auction_tycoon.app.save_settlement_sample'), \
                 patch('auction_tycoon.app.log.info') as mock_log:
                app._finalize_settlement([], blank, s_ok)
                self.assertEqual(app.reconciled_live_count, 30)
                self.assertTrue(any('--auto-gate' in str(c) for c in mock_log.call_args_list))


if __name__ == '__main__':
    unittest.main()
