import importlib.util
from pathlib import Path
import sys
import tempfile
from time import monotonic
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
from auction_tycoon.screen import Evidence, Text, View
from auction_tycoon.settlement import SettlementSummary
from auction_tycoon.simulator import (
    SimulationParams, compare_strategies, ev_optimal_bid_cap, fit_rival_distribution, load_recorded_matches,
)
from auction_tycoon.strategy import Clue, ENTRY_FEE, Limits, STARTING_BID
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

    def test_w1_handle_final_ev_cap_previous_frame_and_cold_table_click(self) -> None:
        class DummyCtx:
            @staticmethod
            def get_plugin_data_dir(app_id: str) -> Path:
                return tmp_dir

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            clicks: list[tuple[int, int]] = []
            app.click = lambda pt, ts: clicks.append(pt) or True
            app.reconciled_live_count = 22
            app.rival_model = fit_rival_distribution((), None)

            # 1) ev_cap > legacy_cap scenario: e.g. legacy_cap < 6.6M while ev_cap >= 6.6M
            items_hi = (
                BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, True, 2_800_000),
                BoardItem(0, 2, 2, 2, 4, 'Z', '音像文件', ((0, 2), (0, 3), (1, 2), (1, 3)), True, True, 2_700_000),
                BoardItem(2, 0, 4, 3, 12, 'S', '收藏纪念', tuple((r, c) for r in range(2, 5) for c in range(4)), True, True, 950_000),
                BoardItem(5, 0, 4, 3, 12, 'S', '工业物资', tuple((r, c) for r in range(5, 8) for c in range(4)), True, True, 900_000),
                BoardItem(8, 0, 3, 2, 6, 'S', '战术装备', tuple((r, c) for r in range(8, 10) for c in range(3)), True, True, 650_000),
            )
            dist_hi = simulate_board_scenarios(items_hi, (Fact('grade', 'Z', 'count', 2),), self.catalog)
            bv_hi = summarize_distribution(dist_hi)
            app.scenario_dist = dist_hi
            app.board_value = bv_hi

            spend_ui = 44_000
            ev_hi = Evidence(
                display_range=(4_800_000, 10_500_000),
                board_low=4_800_000,
                board_prediction=bv_hi.prediction,
                board_bid_value=5_200_000,
                board_cells=bv_hi.cells,
            )
            legacy_cap = app.limits.cap(ev_hi, ENTRY_FEE + spend_ui, 20_000_000)
            unified_cap = app._final_bid_cap(ev_hi, ENTRY_FEE + spend_ui, 20_000_000)
            self.assertLess(legacy_cap, 6_600_000)
            self.assertGreaterEqual(unified_cap, 6_600_000)

            prev_hi = View(
                'final', ev_hi, round_no=4, seconds=2, spend=spend_ui, balance=20_000_000,
                highest=6_100_000, starting=STARTING_BID, draft=6_600_000, remaining=4, leader_is_self=False,
                add=(100, 100), subtract=(101, 101), confirm=(300, 300),
            )
            cur_hi = View(
                'final', ev_hi, round_no=4, seconds=2, spend=spend_ui, balance=20_000_000,
                highest=6_100_000, starting=STARTING_BID, draft=6_600_000, remaining=4, leader_is_self=False,
                add=(100, 100), subtract=(101, 101), confirm=(300, 300),
            )
            # Also verify frame-1 rh update eliminates lag without prior step() call
            app.rival_highest = None
            app.handle_final(cur_hi, prev_hi, monotonic())
            self.assertEqual(app.rival_highest, 6_100_000)
            self.assertEqual(clicks, [(300, 300)])
            self.assertIsNotNone(app.pending_bid)
            self.assertEqual(app.pending_bid.amount, 6_600_000)

            # Manual bid_limit > 0 keeps priority over EV cap
            app.limits = Limits(bid_limit=3_000_000)
            self.assertEqual(app._final_bid_cap(ev_hi, ENTRY_FEE + spend_ui, 20_000_000), 3_000_000)
            app.limits = Limits()

            # 2) Cold-table 600k snipe check when highest=0, legacy_cap=0, ev_cap>=600k
            clicks.clear()
            app.pending_bid = None
            app.rival_highest = None
            app.recorder.rival_bids.clear()
            app.recorder._last_rival_highest = None
            small_hi = (
                BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
                BoardItem(2, 0, 3, 2, 6, 'S', '收藏纪念', tuple((r, c) for r in range(2, 4) for c in range(3)), True, False),
            )
            d_cold = simulate_board_scenarios(small_hi, (), self.catalog)
            app.scenario_dist = d_cold
            ev_cold = Evidence(board_low=0, board_prediction=5_000_000, board_bid_value=0, board_cells=10)
            self.assertEqual(app.limits.cap(ev_cold, ENTRY_FEE, 10_000_000), 0)
            self.assertGreaterEqual(app._final_bid_cap(ev_cold, ENTRY_FEE, 10_000_000), STARTING_BID)

            prev_cold = View(
                'final', ev_cold, round_no=4, seconds=3, spend=0, balance=10_000_000,
                highest=0, starting=STARTING_BID, draft=STARTING_BID, remaining=5, leader_is_self=None,
                add=(100, 100), subtract=(101, 101), confirm=(300, 300),
            )
            cur_cold = View(
                'final', ev_cold, round_no=4, seconds=3, spend=0, balance=10_000_000,
                highest=0, starting=STARTING_BID, draft=STARTING_BID, remaining=5, leader_is_self=None,
                add=(100, 100), subtract=(101, 101), confirm=(300, 300),
            )
            app.handle_final(cur_cold, prev_cold, monotonic())
            self.assertEqual(clicks, [(300, 300)])
            self.assertIsNotNone(app.pending_bid)
            self.assertEqual(app.pending_bid.amount, STARTING_BID)

            # 3) Live 20261206_124415 reproduction when local match fixture is present
            m_dir = Path(r'../auto/plugin_data/auction_tycoon/matches')
            if (m_dir / '20261206_124415.json').is_file():
                c1244 = next(c for c in load_recorded_matches(m_dir) if c.name == '20261206_124415')
                d1244 = simulate_board_scenarios(c1244.board, c1244.facts, self.catalog)
                bv1244 = summarize_distribution(d1244)
                app.scenario_dist = d1244
                app.board_value = bv1244
                app.rival_highest = None
                app.pending_bid = None
                app.final_remaining = 5
                clicks.clear()
                ev1244 = Evidence(
                    display_range=c1244.display_range,
                    board_low=bv1244.low,
                    board_prediction=bv1244.prediction,
                    whole_total=bv1244.whole_total,
                    board_bid_value=bv1244.bid_value,
                    board_supported_prediction=bv1244.supported_prediction,
                    board_cells=bv1244.cells,
                )
                lcap = app.limits.cap(ev1244, c1244.spend, c1244.balance)
                ucap = app._final_bid_cap(ev1244, c1244.spend, c1244.balance)
                self.assertLess(lcap, 6_600_000)
                self.assertGreaterEqual(ucap, 6_600_000)
                prev_live = View(
                    'final', ev1244, round_no=4, seconds=2, spend=c1244.spend - ENTRY_FEE, balance=c1244.balance,
                    highest=6_100_000, starting=STARTING_BID, draft=6_600_000, remaining=4, leader_is_self=False,
                    add=(100, 100), subtract=(101, 101), confirm=(300, 300),
                )
                cur_live = View(
                    'final', ev1244, round_no=4, seconds=2, spend=c1244.spend - ENTRY_FEE, balance=c1244.balance,
                    highest=6_100_000, starting=STARTING_BID, draft=6_600_000, remaining=4, leader_is_self=False,
                    add=(100, 100), subtract=(101, 101), confirm=(300, 300),
                )
                app.handle_final(cur_live, prev_live, monotonic())
                self.assertEqual(clicks, [(300, 300)])

    def test_w2_r3_clipping_range_and_bidtime_feature_alignment(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            ml_dir = Path(tmp) / 'ml'
            ml_dir.mkdir(parents=True, exist_ok=True)
            (ml_dir / 'rival_predictor_meta.json').write_text(json.dumps({
                'mean': [0.0] * 5,
                'std': [1.0] * 5,
                'output_clip': [0.65, 1.35],
            }), encoding='utf-8')
            if importlib.util.find_spec('torch') is not None:
                import torch
                import torch.nn as nn

                net = nn.Linear(5, 1)
                with torch.no_grad():
                    net.weight.copy_(torch.tensor([[0.4, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32))
                    net.bias.fill_(1.0)
                net.eval()
                torch.onnx.export(
                    net, torch.randn(1, 5, dtype=torch.float32), str(ml_dir / 'rival_predictor.onnx'),
                    input_names=['rival_features'], output_names=['ratio'],
                    dynamic_axes={'rival_features': {0: 'batch'}, 'ratio': {0: 'batch'}},
                    opset_version=14,
                )
                bundle = LocalAiBundle.load(Path(tmp), allow_bundled=False)
                self.assertIsNotNone(bundle.rival_predictor)
                # Raw 1.0 + 0.4 * 0.7 = 1.28 (> 1.05 old ceiling, within 1.35 W2 limit)
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([0.7, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    1.28, places=4,
                )
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([3.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    1.35, places=4,
                )
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([-2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    0.65, places=4,
                )
            else:
                (ml_dir / 'rival_predictor.onnx').write_bytes(b'stub')
                class _FakeInput:
                    name = 'rival_features'
                class _FakeSession:
                    @staticmethod
                    def get_inputs():
                        return [_FakeInput()]
                    @staticmethod
                    def run(_out, feed):
                        x0 = float(next(iter(feed.values()))[0, 0])
                        return [np.array([[1.0 + 0.4 * x0]], dtype=np.float32)]
                with patch('auction_tycoon.local_ai._ort.InferenceSession', return_value=_FakeSession()):
                    bundle = LocalAiBundle.load(Path(tmp), allow_bundled=False)
                self.assertIsNotNone(bundle.rival_predictor)
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([0.7, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    1.28, places=4,
                )
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([3.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    1.35, places=4,
                )
                self.assertAlmostEqual(
                    bundle.rival_predictor.predict(np.array([-2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
                    0.65, places=4,
                )

        bundled = LocalAiBundle.load(None)
        if bundled.rival_predictor is not None:
            self.assertEqual(bundled.rival_predictor._clip, (0.65, 1.35))
        r3_meta = (bundled.meta or {}).get('r3_rival') or {}
        self.assertEqual(r3_meta.get('feature_mode'), 'bid_time')
        self.assertEqual(r3_meta.get('output_clip'), [0.65, 1.35])
        self.assertTrue((r3_meta.get('sim_gate') or {}).get('evaluated'))


if __name__ == '__main__':
    unittest.main()
