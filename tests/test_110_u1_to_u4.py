import json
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

from tools.data_paths import configured_data_path

from auction_tycoon.app import AuctionApp
from auction_tycoon.board import BoardItem
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact
from auction_tycoon.local_ai import EmbeddingMatch, LocalAiBundle
from auction_tycoon.recorder import MatchRecorder, render_match_review
from auction_tycoon.screen import Text, View
from auction_tycoon.settlement import (
    GRID_DX, GRID_DY, GRID_X0, GRID_Y0, parse_settlement_summary, segment_settlement_items,
)
from auction_tycoon.simulator import (
    SimulationParams, compare_strategies, ev_optimal_bid_cap, load_recorded_matches,
)
from auction_tycoon.strategy import BID_STEP, Evidence, Limits
from auction_tycoon.valuation import (
    ARCHIVED_GRADE_COUNTS, BOARD_CAPACITY, Z_COUNT_PRIOR, load_catalog, sample_unseen_z,
    simulate_board_scenarios,
)


class Test110U1ToU4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_u3_settlement_activity_renewal_cap_and_monotonic_rivals(self) -> None:
        # 1) Settlement waits past 18s up to 35s while blind_box_value/total_cells advance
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

        class DummyCtx:
            controller = DummyCtrl()
            ocr = DummyOcr()

            @staticmethod
            def get_plugin_data_dir(app_id: str):
                return None

        app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
        app.handle_init()
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        app.screenshot = lambda: blank
        sett_view = View('settlement', Evidence(), round_no=4)
        summaries = [
            parse_settlement_summary([], None, match_items=False),
        ]
        from auction_tycoon.settlement import SettlementSummary
        s_step1 = SettlementSummary('lost', 2_000_000, 5_000_000, -3_000_000, -110_000, (), (), 40, (), False)
        s_step2 = SettlementSummary('lost', 4_500_000, 5_000_000, -500_000, -110_000, (), (), 75, (), False)
        s_step3 = SettlementSummary('lost', 4_500_000, 5_000_000, -500_000, -110_000, (), (), 75, (), True)

        clock = [100.0]
        with patch('auction_tycoon.app.monotonic', side_effect=lambda: clock[0]), \
             patch('auction_tycoon.app.read_view', return_value=sett_view), \
             patch('auction_tycoon.app.read_board', return_value=()), \
             patch('auction_tycoon.app.parse_settlement_summary', side_effect=[s_step1, s_step2, s_step3, s_step3]):
            r1 = app.read_auction()
            self.assertEqual(r1[0], 'wait')
            clock[0] = 122.0
            r2 = app.read_auction()
            # At 22s (> 18s), activity renewed because value & total_cells increased!
            self.assertEqual(r2[0], 'wait')
            clock[0] = 136.5
            r3 = app.read_auction()
            # > 35s total cap -> finalizes!
            self.assertEqual(r3[0], 'success')

        # 2) Recorder ignores transient 100k fade-out drop and picks last non-None cap
        rec = MatchRecorder(Limits(auto_actions=True))
        for sec, hi, cap_v, basis_v in (
            (15, 4_600_000, 3_072_956, 3_672_956),
            (10, 100_000, None, None),
            (8, 4_600_000, None, None),
        ):
            v = View('final', Evidence(), round_no=2, seconds=sec, spend=6_000, balance=15_000_000,
                     highest=hi, remaining=4, leader_is_self=False)
            rec.record_final_state(v, cap_v, basis_v, 106_000, None, (), ())
        self.assertEqual([r['amount'] for r in rec.rival_bids], [4_600_000])
        with tempfile.TemporaryDirectory() as tmp:
            p = rec.flush(Path(tmp))
            md = render_match_review(json.loads(p.read_text('utf-8')))
            self.assertIn('3,072,956', md)

    def test_u1_low_coverage_unbind_cliff_resolution_and_21_live_backtest(self) -> None:
        # 1) Low coverage dark box (~47 cells, strong projected floor) must unbind p10_sup deadlock
        #    and avoid collapsing to 0 when rival_highest is above p10_sup but below p10_proj!
        items = (
            BoardItem(0, 0, 2, 2, 4, 'A', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(0, 2, 3, 2, 6, 'S', '收藏纪念', tuple((r, c) for r in range(2) for c in range(2, 5)), True, False),
            BoardItem(0, 11, 1, 1, 1, 'S', '收藏纪念', ((0, 11),), True, False),
            BoardItem(2, 0, 1, 2, 2, 'A', '战术装备', ((2, 0), (3, 0)), True, False),
            BoardItem(2, 8, 4, 3, 12, 'S', '收藏纪念', tuple((r, c) for r in range(2, 5) for c in range(8, 12)), True, False),
            BoardItem(3, 5, 3, 3, 9, 'S', '收藏纪念', tuple((r, c) for r in range(3, 6) for c in range(5, 8)), True, False),
            BoardItem(4, 0, 1, 1, 1, 'A', '工业物资', ((4, 0),), True, True, 320_000),
            BoardItem(5, 4, 1, 2, 2, 'A', '收藏纪念', ((5, 4), (6, 4)), True, False),
            BoardItem(5, 8, 1, 1, 1, 'S', '收藏纪念', ((5, 8),), True, False),
            BoardItem(6, 9, 2, 1, 2, 'S', '收藏纪念', ((6, 9), (6, 10)), True, False),
            BoardItem(6, 11, 1, 2, 2, None, None, ((6, 11), (7, 11)), True, False),
            BoardItem(7, 3, 1, 2, 2, 'A', '收藏纪念', ((7, 3), (8, 3)), True, False),
            BoardItem(7, 9, 1, 1, 1, 'S', '收藏纪念', ((7, 9),), True, False),
            BoardItem(8, 11, 1, 1, 1, 'A', '战术装备', ((8, 11),), True, False),
        )
        facts = (
            Fact('category', '战术装备', 'complete', 1),
            Fact('category', '收藏纪念', 'complete', 1),
        )
        dist = simulate_board_scenarios(items, facts, self.catalog)
        cap = ev_optimal_bid_cap(
            dist, 127_000, 17_000_000, rival_highest=6_100_000, early_final=True,
        )
        self.assertIsNotNone(cap)
        self.assertGreaterEqual(cap, 6_600_000)

        # 2) Finer cliff evaluation near hard_tail_limit + live 21-match corpus check
        live_matches = configured_data_path('matches')
        ds_path = configured_data_path('settlements', 'dataset.jsonl')
        if live_matches is not None and ds_path is not None and live_matches.is_dir() and ds_path.is_file():
            cases = load_recorded_matches(live_matches)
            c1231 = next((c for c in cases if c.name == '20261206_123158'), None)
            if c1231 is not None:
                d1231 = simulate_board_scenarios(c1231.board, c1231.facts, self.catalog)
                cap_1231 = ev_optimal_bid_cap(d1231, 112_000, 17_000_000)
                self.assertGreater(cap_1231, 3_600_000)
            comp = compare_strategies(cases, self.catalog, ds_path)
            self.assertEqual(comp['ev_optimal'].unsafe_count, 0)
            self.assertGreater(comp['ev_optimal'].total_profit, comp['baseline'].total_profit)

    def test_u2_settlement_embedder_fallback_and_z_real_crops(self) -> None:
        class FakeEmbedder:
            def match_crop(self, crop, grade, w, h, *, category=None, min_similarity=0.88, min_margin=0.08):
                return EmbeddingMatch(1_150_000, '日用服饰', grade, 0.91, 0.35)

        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Draw one clean red Z 1x1 cell at row 0, col 0
        x1, y1 = round(GRID_X0) + 2, round(GRID_Y0) + 2
        x2, y2 = round(GRID_X0 + GRID_DX) - 5, round(GRID_Y0 + GRID_DY) - 5
        blank[y1:y2, x1:x2] = (230, 40, 40)
        cells, items = segment_settlement_items(blank, match_items=True, embedder=FakeEmbedder())
        self.assertEqual(cells, 1)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].price, 1_150_000)
        self.assertFalse(items[0].ambiguous)

        local_data = configured_data_path()
        if local_data is None:
            return
        emb_path = local_data / 'ml' / 'item_embedder.onnx'
        if emb_path.is_file():
            bundle = LocalAiBundle.load(local_data)
            emb = bundle.embedder
            self.assertIsNotNone(emb)
            cutoff_mtime = emb_path.stat().st_mtime
            z_dirs = sorted((local_data / 'crops').glob('Z_*'))
            if z_dirs:
                trained_tot = trained_ok = new_tot = new_ok = 0
                for d in z_dirs:
                    parts = d.name.split('_')
                    g, mc, wh, pr_s = parts[0], parts[1], parts[2], parts[3]
                    w, h = map(int, wh.split('x'))
                    for p in d.glob('*.png'):
                        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        m = emb.match_crop(rgb, g, w, h, min_similarity=0.75, min_margin=0.05)
                        hit = m is not None and m.category == mc and m.price == int(pr_s)
                        if p.stat().st_mtime <= cutoff_mtime + 1.0:
                            trained_tot += 1
                            trained_ok += int(hit)
                        else:
                            new_tot += 1
                            new_ok += int(hit)
                if trained_tot:
                    self.assertEqual(trained_ok, trained_tot)
                if new_tot >= 5:
                    self.assertGreaterEqual(new_ok / new_tot, 0.90)

    def test_u4_extended_z_prior_0_to_4_and_grade_frequencies(self) -> None:
        self.assertGreaterEqual(len(Z_COUNT_PRIOR), 4)
        self.assertAlmostEqual(sum(Z_COUNT_PRIOR), 1.0, places=5)
        self.assertEqual(sum(ARCHIVED_GRADE_COUNTS.values()), 2290)

        z_cat = tuple(r for r in self.catalog if r.grade == 'Z')
        free = np.ones((10, 12), dtype=bool)
        qualities = np.full((384, 1), 'A', dtype=object)
        used = np.full(384, 10, dtype=int)
        acct = np.zeros(384, dtype=int)
        zp, zc, zn, zcats = sample_unseen_z(z_cat, free, qualities, used, acct, 10)
        self.assertGreaterEqual(zcats.shape[1], 3)
        self.assertTrue((zn >= 3).any())


if __name__ == '__main__':
    unittest.main()
