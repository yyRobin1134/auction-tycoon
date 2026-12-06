import json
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

from auction_tycoon.app import AuctionApp, PendingBid
from auction_tycoon.board import BoardItem
from auction_tycoon.config import AuctionConfig
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.recorder import MatchRecorder, render_match_review
from auction_tycoon.revealed_matcher import has_z_artwork, recognize_revealed
from auction_tycoon.screen import Evidence, View
from auction_tycoon.simulator import ev_optimal_bid_cap
from auction_tycoon.strategy import BID_STEP, ENTRY_FEE, STARTING_BID
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios


def _make_app(data_dir: Path, clicks: list[tuple[int, int]]):
    class DummyWin:
        is_win_active = True

    class DummyCtrl:
        is_game_window_ready = True
        background_mode = False
        game_win = DummyWin()

    class DummyRunCtx:
        is_context_pause = False
        is_context_stop = False

    class DummyOcr:
        @staticmethod
        def run_ocr(*args, **kwargs):
            return {}

        @staticmethod
        def run_ocr_single_line(*args, **kwargs):
            return ''

    class DummyCtx:
        controller = DummyCtrl()
        run_context = DummyRunCtx()
        ocr = DummyOcr()

        @staticmethod
        def get_plugin_data_dir(app_id: str) -> Path:
            return data_dir

    app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
    app.handle_init()
    app.click = lambda pt, ts: clicks.append(pt) or True
    return app


def _embed_crop_in_board_frame(crop_rgb: np.ndarray, row: int, col: int, width: int, height: int) -> np.ndarray:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x = round(270 + col * 67.7)
    y = round(240 + row * 67.8)
    x2 = round(270 + (col + width) * 67.7) - 5
    y2 = round(240 + (row + height) * 67.8) - 5
    img[y:y2, x:x2] = cv2.resize(crop_rgb, (x2 - x, y2 - y), interpolation=cv2.INTER_AREA)
    return img


class Test124Y1ToY5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_y1_small_z_artwork_gate_relaxed_and_negative_z_clue_rejected(self) -> None:
        # 1) Small 1x2 live Z crop (153009 r5c8): must recognize cleanly including slightly softened frame
        crop_p = Path(
            r'../auto/plugin_data/auction_tycoon/crops'
            r'/board_Z_音像文件_1x2_1150000\20261206_153009_r5c8.png'
        )
        bundled = LocalAiBundle.load(None)
        if crop_p.is_file():
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(crop_p.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            self.assertTrue(has_z_artwork(rgb, 1, 2, embedder=bundled.embedder))
            # Mild sub-pixel jitter / smoothing drops SIFT below 20 -> Y1 12-inlier threshold still passes
            softened = cv2.GaussianBlur(rgb, (3, 3), 0.7)
            self.assertTrue(has_z_artwork(softened, 1, 2, embedder=bundled.embedder))
            frame = _embed_crop_in_board_frame(softened, 5, 8, 1, 2)
            item = BoardItem(5, 8, 1, 2, 2, 'Z', None, ((5, 8), (6, 8)), True, True)
            match = recognize_revealed(frame, item, embedder=bundled.embedder)
            self.assertIsNotNone(match)
            self.assertEqual((match.category, match.price), ('音像文件', 1_150_000))

        # 2) Negative sample: bright-edged red Z clue tile without artwork must stay rejected
        red_tile = np.full((131, 62, 3), (170, 40, 40), dtype=np.uint8)
        red_tile[:4, :] = (255, 70, 70)
        red_tile[-4:, :] = (255, 70, 70)
        red_tile[:, :4] = (255, 70, 70)
        red_tile[:, -4:] = (255, 70, 70)
        self.assertFalse(has_z_artwork(red_tile, 1, 2, embedder=bundled.embedder))
        frame_neg = _embed_crop_in_board_frame(red_tile, 5, 8, 1, 2)
        item_neg = BoardItem(5, 8, 1, 2, 2, 'Z', None, ((5, 8), (6, 8)), True, True)
        self.assertIsNone(recognize_revealed(frame_neg, item_neg, embedder=bundled.embedder))

    def test_y2_zero_cap_log_explanation_review_nonzero_cap_and_low_price_snipe(self) -> None:
        # 1) Zero-cap log clarity when ev_cap == 0 while ref_cap > 0
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            ev = Evidence(board_low=4_000_000, board_prediction=5_000_000, board_bid_value=4_500_000, board_cells=70)
            v = View('final', ev, round_no=4, seconds=6, spend=12_000, balance=20_000_000,
                     highest=4_600_000, starting=STARTING_BID, draft=STARTING_BID, remaining=5, leader_is_self=False)
            with patch.object(app, '_final_bid_cap', return_value=0), \
                 patch('auction_tycoon.app.log.info') as mock_log:
                app.handle_final(v, v, monotonic())
            self.assertTrue(any('EV 转观望吃补偿' in str(c) for c in mock_log.call_args_list))

        # 2) Recorder retains last nonzero cap in review markdown + computes deviation from nonzero cap
        rec = MatchRecorder(app.limits)
        for sec, hi, cap_v in ((25, 1_100_000, 6_100_000), (15, 6_600_000, 0)):
            vv = View('final', Evidence(), round_no=4, seconds=sec, spend=12_000, balance=20_000_000,
                      highest=hi, remaining=5, leader_is_self=False)
            rec.record_final_state(vv, cap_v, 6_700_000, 112_000, None, (), ())
        rec.settlement = {
            'outcome': 'lost', 'blind_box_value': 7_000_000, 'winner_spend': 7_200_000,
            'winner_profit': -200_000, 'own_pnl': -112_000, 'rival_pnls': [],
            'total_cells': 80, 'grade_counts': {'S': 3}, 'ready': True, 'reconciled': True, 'residual': 0,
        }
        md = render_match_review(rec._build_payload())
        self.assertIn('原封顶 6,100,000，对手超价后转观望', md)
        self.assertIn('限价偏差 -788,000', md)

        # 3) Low-price snipe guard: when rival_highest < hard_tail_limit and p10_val has strong cushion
        board_low = (
            BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, True, 2_400_000),
            BoardItem(2, 0, 4, 3, 12, 'S', '收藏纪念', tuple((r, c) for r in range(2, 5) for c in range(4)), True, True, 950_000),
        )
        board_fill = board_low + tuple(
            BoardItem(r, c, 3, 2, 6, 'B', '工业物资',
                      tuple((rr, cc) for rr in range(r, r + 2) for cc in range(c, c + 3)), True, True, 90_000)
            for r in (5, 7) for c in range(0, 12, 3)
        )
        dist = simulate_board_scenarios(board_fill, (), self.catalog)
        cap_snipe = ev_optimal_bid_cap(
            dist, 112_000, 20_000_000,
            rival_spends=(9_000_000,) * 7,
            rival_ratios=(0.95,) * 7,
            rival_highest=1_100_000,
            normal_ratio_quantiles=(0.95,) * 7,
        )
        self.assertGreaterEqual(cap_snipe, 1_600_000)
        cap_over = ev_optimal_bid_cap(
            dist, 112_000, 20_000_000,
            rival_spends=(9_000_000,) * 7,
            rival_ratios=(0.95,) * 7,
            rival_highest=5_600_000,
            normal_ratio_quantiles=(0.95,) * 7,
        )
        self.assertEqual(cap_over, 0)

    def test_y3_alternating_missing_fields_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            ev = Evidence(board_low=6_000_000, board_prediction=7_000_000, board_bid_value=6_500_000, board_cells=80)

            def _v(highest: int, remaining: int | None, own_offer: int | None) -> View:
                return View(
                    'final', ev, round_no=4, seconds=6, spend=34_000, balance=20_000_000,
                    highest=highest, starting=STARTING_BID, draft=4_600_000, remaining=remaining,
                    own_offer=own_offer, leader_is_self=False,
                    add=(100, 100), subtract=(101, 101), confirm=(300, 300),
                )

            t0 = 2000.0
            app.final_remaining = 3
            app.pending_bid = PendingBid(amount=4_100_000, remaining=4, sent_at=t0, own_before=3_100_000)
            prev_f = _v(4_600_000, 4, None)
            self.assertFalse(app.reconcile_final_bid(app.pending_bid, prev_f, prev_f, t0 + 0.45))
            v2 = _v(4_600_000, None, 3_100_000)
            self.assertFalse(app.reconcile_final_bid(app.pending_bid, v2, prev_f, t0 + 0.55))
            v3 = _v(4_600_000, 4, None)
            self.assertFalse(app.reconcile_final_bid(app.pending_bid, v3, v2, t0 + 0.68))
            v4 = _v(4_600_000, None, 3_100_000)
            # Frame 4 has rem_hits=2, own_hits=2 and elapsed=0.78 >= 0.65 -> immediate recovery
            self.assertTrue(app.reconcile_final_bid(app.pending_bid, v4, v3, t0 + 0.78))
            self.assertIsNone(app.pending_bid)
            self.assertEqual(app.final_remaining, 4)
            self.assertEqual(app.rejected_final_price, 4_100_000)

    def test_y5_triple_step_uses_three_click_burst(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            # Headroom allows +200w add_large, yet +150w (3 steps) must use X3 3-click burst cleanly
            ev = Evidence(board_low=9_800_000, board_prediction=10_500_000, board_bid_value=10_000_000, board_cells=90)
            v = View(
                'final', ev, round_no=4, seconds=6, spend=44_000, balance=20_000_000,
                highest=8_100_000, starting=STARTING_BID, draft=7_100_000, remaining=4,
                own_offer=6_600_000, leader_is_self=False,
                add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
            )
            with patch('auction_tycoon.app.sleep'):
                app.handle_final(v, v, monotonic())
            self.assertEqual(clicks, [(100, 100), (100, 100), (100, 100)])
            self.assertIsNotNone(app.pending_adjustment)
            self.assertEqual(app.pending_adjustment.expected, 7_100_000 + 3 * BID_STEP)

    def test_y4_bundled_model_reflects_33_live_retrain(self) -> None:
        bundled = LocalAiBundle.load(None)
        meta = bundled.meta or {}
        self.assertGreaterEqual(int(meta.get('reconciled_live_count') or 0), 33)
        gate = meta.get('auto_gate') or {}
        self.assertTrue(gate.get('passed'))
        self.assertTrue(gate.get('deployed'))
        crop_p = Path(
            r'../auto/plugin_data/auction_tycoon/crops'
            r'/board_Z_音像文件_1x2_1150000\20261206_153009_r5c8.png'
        )
        if crop_p.is_file() and bundled.embedder is not None:
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(crop_p.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            em = bundled.embedder.match_crop(rgb[6:-6, 6:-6], 'Z', 1, 2, min_similarity=0.84, min_margin=0.20)
            self.assertIsNotNone(em)
            self.assertEqual((em.category, em.price), ('音像文件', 1_150_000))
            self.assertGreaterEqual(em.similarity, 0.85)


if __name__ == '__main__':
    unittest.main()
