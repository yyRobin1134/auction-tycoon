import json
import logging
from pathlib import Path
import sys
import tempfile
from time import monotonic, time
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if 'one_dragon' not in sys.modules:
    od = types.ModuleType('one_dragon')
    od_base = types.ModuleType('one_dragon.base')
    od_geom = types.ModuleType('one_dragon.base.geometry')
    od_point = types.ModuleType('one_dragon.base.geometry.point')
    od_point.Point = type('Point', (), {'__init__': lambda self, x, y: setattr(self, 'x', x) or setattr(self, 'y', y)})
    od_op = types.ModuleType('one_dragon.base.operation')
    od_node = types.ModuleType('one_dragon.base.operation.operation_node')
    od_node.operation_node = lambda *a, **kw: (lambda fn: fn)
    od_res = types.ModuleType('one_dragon.base.operation.operation_round_result')
    od_res.OperationRoundResult = type('OperationRoundResult', (), {})
    od_app = types.ModuleType('one_dragon.base.operation.application')
    od_app_cfg = types.ModuleType('one_dragon.base.operation.application.application_config')
    od_app_cfg.ApplicationConfig = type('ApplicationConfig', (), {
        '__init__': lambda self, *a, **kw: None,
        'get': lambda self, name, default=None: default,
    })
    od_utils = types.ModuleType('one_dragon.utils')
    od_log = types.ModuleType('one_dragon.utils.log_utils')
    od_log.log = logging.getLogger('test_auction_tycoon_2309')
    zzz_od = types.ModuleType('zzz_od')
    zzz_app = types.ModuleType('zzz_od.application')
    zzz_zapp = types.ModuleType('zzz_od.application.zzz_application')
    zzz_zapp.ZApplication = type('ZApplication', (), {
        '__init__': lambda self, ctx=None, *a, **kw: setattr(self, 'ctx', ctx),
        'handle_init': lambda self: None,
        'round_wait': lambda self, msg='', wait=0.2, wait_round_time=None: ('wait', msg, wait_round_time or wait),
        'round_fail': lambda self, msg='': ('fail', msg),
        'round_success': lambda self, msg='': ('success', msg),
        'screenshot': lambda self: None,
    })
    for mod_name, mod in (
        ('one_dragon', od), ('one_dragon.base', od_base), ('one_dragon.base.geometry', od_geom),
        ('one_dragon.base.geometry.point', od_point), ('one_dragon.base.operation', od_op),
        ('one_dragon.base.operation.operation_node', od_node),
        ('one_dragon.base.operation.operation_round_result', od_res),
        ('one_dragon.base.operation.application', od_app),
        ('one_dragon.base.operation.application.application_config', od_app_cfg),
        ('one_dragon.utils', od_utils), ('one_dragon.utils.log_utils', od_log),
        ('zzz_od', zzz_od), ('zzz_od.application', zzz_app), ('zzz_od.application.zzz_application', zzz_zapp),
    ):
        sys.modules[mod_name] = mod

from auction_tycoon.app import AuctionApp
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact
from auction_tycoon.recorder import MatchRecorder, render_match_review
from auction_tycoon.screen import View
from auction_tycoon.settlement import SettlementItem, SettlementSummary, reconcile_settlement
from auction_tycoon.simulator import BacktestCase, SimulationParams, compare_strategies, load_backtest_cases, simulate_case
from auction_tycoon.strategy import Clue, Evidence, Limits
from auction_tycoon.valuation import (
    estimate_board, load_catalog, rival_bid_likelihood, simulate_board_scenarios, summarize_distribution,
)
from auction_tycoon.voi import rank_clues_by_voi


def _item(row: int, col: int, w: int, h: int, grade: str | None, category: str | None, price: int | None = None) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, price is not None, True, price)


def _2309_final_board() -> tuple[BoardItem, ...]:
    # 来自 23:09 提前终拍实盘 10 件 / 34 格盘面（display_range = [2,022,850, 3,758,350]）。
    raw = (
        (0, 3, 3, 2, 'B', '战术装备'),
        (0, 9, 1, 2, 'B', '音像文件'),
        (2, 3, 1, 1, 'A', '战术装备'),
        (2, 4, 3, 4, 'S', '收藏纪念'),
        (2, 7, 2, 1, 'S', '音像文件'),
        (3, 0, 1, 2, 'A', '战术装备'),
        (6, 5, 2, 2, 'A', '战术装备'),
        (7, 0, 1, 2, 'S', '战术装备'),
        (7, 8, 2, 1, 'A', '战术装备'),
        (8, 4, 1, 1, 'A', '战术装备'),
    )
    return tuple(_item(*row) for row in raw)


def _2309_settlement_items() -> tuple[SettlementItem, ...]:
    # 23:09 结算 32 件、103 格、Z 级 0 件、S 级 10 件（合计 5,590,000，盲盒实值 6,809,750）。
    rows = (
        (0, 0, 3, 3, 'C', '日用服饰', 300, 0.7857, False),
        (0, 3, 3, 2, 'B', '战术装备', 55000, 0.8333, False),
        (0, 6, 3, 2, 'A', '工业物资', 138000, 0.9821, False),
        (0, 9, 1, 2, 'B', '音像文件', 2050, 0.8333, False),
        (0, 10, 2, 3, 'S', '收藏纪念', 1400000, 0.6042, False),
        (2, 3, 1, 1, 'A', '战术装备', 32000, 1.0, False),
        (2, 4, 3, 4, 'S', '收藏纪念', 980000, 0.6111, False),
        (2, 7, 2, 1, 'S', '音像文件', 340000, 1.0, False),
        (2, 9, 1, 2, 'B', '珠宝饰品', 2650, 0.8947, False),
        (3, 0, 1, 2, 'A', '战术装备', 32000, 0.9583, False),
        (3, 1, 2, 2, 'S', '收藏纪念', 980000, 0.898, False),
        (3, 3, 1, 2, 'S', '珠宝饰品', 160000, 0.9231, False),
        (3, 7, 1, 1, 'A', '日用服饰', 25000, 0.9444, False),
        (3, 8, 1, 2, 'S', '珠宝饰品', 160000, 0.8571, False),
        (3, 10, 2, 1, 'C', '日用服饰', 400, 0.8571, True),
        (4, 7, 1, 2, 'A', '日用服饰', 25000, 0.9167, False),
        (4, 9, 3, 3, 'B', '日用服饰', 1350, 0.6491, False),
        (5, 0, 1, 2, 'A', '珠宝饰品', 39000, 0.8889, False),
        (5, 1, 3, 3, 'S', '日用服饰', 550000, 0.8955, False),
        (5, 8, 1, 2, 'B', '珠宝饰品', 2650, 1.0, False),
        (6, 4, 1, 1, 'A', '工业物资', 100000, 1.0, False),
        (6, 5, 2, 2, 'A', '战术装备', 300000, 0.9512, False),
        (6, 7, 1, 1, 'B', '日用服饰', 1350, 0.75, False),
        (7, 0, 1, 2, 'S', '战术装备', 190000, 0.9231, True),
        (7, 4, 1, 1, 'S', '收藏纪念', 720000, 1.0, False),
        (7, 7, 1, 1, 'C', '工业物资', 500, 0.9474, False),
        (7, 8, 2, 1, 'A', '战术装备', 230000, 1.0, False),
        (7, 10, 2, 1, 'A', '珠宝饰品', 33000, 0.9231, False),
        (8, 1, 2, 1, 'S', '日用服饰', 120000, 0.8, False),
        (8, 3, 1, 1, 'C', '日用服饰', 500, 0.7143, False),
        (8, 4, 1, 1, 'A', '战术装备', 156000, 0.95, False),
        (8, 5, 2, 1, 'A', '珠宝饰品', 33000, 0.8667, False),
    )
    return tuple(SettlementItem(*r) for r in rows)


class Test2309ReplayAndIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.board_34 = _2309_final_board()

    def test_j1_inactive_focus_tolerance_and_cold_start_clue_recovery(self) -> None:
        app = AuctionApp.__new__(AuctionApp)
        app.limits = Limits(auto_actions=True)
        app.previous = None
        app.last_seen = monotonic() - 30.0  # 失焦 30s，原先会在 15s 直接 round_fail
        app.inactive_reported = False
        app.known_facts = (Fact('grade', 'S', 'per_item', 557_500),)
        app.board = self.board_34
        app.visible_board = self.board_34
        app.stable_board = self.board_34
        app.revealed_observations = {}
        app.highest_outline_offer = None
        app.scanned_clues = set()
        app.pending_adjustment = None
        app.pending_bid = None
        app.clue_scan = None
        app.last_round_no = 2
        app.base_spend = 6_000
        app.fact_history = {}
        app.fact_grouped = {}
        app.runtime_restored = False
        app._last_runtime_sig = None

        class DummyWin:
            is_win_active = False

        class DummyCtrl:
            is_game_window_ready = True
            game_win = DummyWin()

        class DummyCtx:
            controller = DummyCtrl()

            @staticmethod
            def get_plugin_data_dir(app_id: str) -> Path:
                return app._tmp_dir

        with tempfile.TemporaryDirectory() as tmp:
            app._tmp_dir = Path(tmp)
            app.ctx = DummyCtx()
            app.round_wait = lambda msg='', wait=0.2: ('wait', msg, wait)
            app.round_fail = lambda msg='': ('fail', msg)
            res = app.read_auction()
            self.assertEqual(res[0], 'wait')
            self.assertEqual(len(app.known_facts), 1)
            self.assertEqual(len(app.board), 10)

            # 测试冷启动：spend=6000 但 known_facts=()，且 public 仅剩 6s (<8s)，应主动点击打开「已有线索」。
            app2 = AuctionApp.__new__(AuctionApp)
            app2.limits = Limits(auto_actions=True)
            app2.known_facts = ()
            app2.board = self.board_34
            app2.scanned_clues = set()
            app2.pending_adjustment = None
            app2.pending_bid = None
            app2.purchase_confirmed = False
            app2.clue_scan = None
            app2.last_round_no = 2
            app2.base_spend = None
            app2.fact_history = {}
            app2.runtime_restored = False
            app2._last_runtime_sig = None
            app2._tmp_dir = Path(tmp)
            app2.ctx = DummyCtx()
            clicks = []
            app2.click = lambda pt, ts: clicks.append(pt) or True
            view = View('public', Evidence(), round_no=2, seconds=6, spend=6_000, open_clues=(150, 200))
            self.assertTrue(app2.maybe_open_clues(view, None, monotonic()))
            self.assertEqual(clicks, [(150, 200)])

            # 测试轻量运行时快照 runtime_state.json 保存与 5 分钟内恢复。
            app.update_board = lambda cur: tuple(cur)
            app.revealed_hv_fields = frozenset({'outline', 'category'})
            app._save_runtime_state(6_000)
            app3 = AuctionApp.__new__(AuctionApp)
            app3.known_facts = ()
            app3.board = ()
            app3.fact_history = {}
            app3.runtime_restored = False
            app3._tmp_dir = Path(tmp)
            app3.ctx = DummyCtx()
            app3.update_board = lambda cur: tuple(cur)
            app3._try_restore_runtime_state(view, self.board_34)
            self.assertTrue(any(f[2] == 'per_item' and 557_500 in cnt for f, cnt in app3.fact_history.items()))
            self.assertEqual(len(app3.board), 10)
            self.assertEqual(app3.revealed_hv_fields, {'outline', 'category'})

    def test_j2_no_contradictory_voi_wording_and_exact_review_metrics(self) -> None:
        r1_board = (_item(0, 9, 1, 2, 'B', '音像文件'), _item(2, 7, 2, 1, 'S', '音像文件'))
        dist = simulate_board_scenarios(r1_board, (), self.catalog)
        bv = summarize_distribution(dist)
        clues = (
            Clue(0, '随机显示3件藏品的轮廓', 6_000, (100, 100)),
            Clue(1, '所有s级藏品的平均单件价值为', 6_000, (101, 100)),
            Clue(2, '所有c级藏品的总数量为?件', 6_000, (102, 100)),
        )
        plan = select_clue_plan(clues, clues, bv.cells, r1_board, (), bv, dist, self.catalog, 100_000, 100_000)
        self.assertEqual(plan.chosen, clues[1])
        self.assertNotIn('VOI 不可建模', plan.assessments[clues[1].text][1])

        unknown = Clue(0, '随机揭示2件同品类藏品的价值差', 6_000, (100, 100))
        plan_u = select_clue_plan((unknown,), (unknown,), bv.cells, r1_board, (), bv, dist, self.catalog, 100_000, 100_000)
        self.assertIn('VOI 不可建模', plan_u.assessments[unknown.text][1])

        rec = MatchRecorder(Limits(auto_actions=True))
        rec.record_valuation_snapshot('public', 2, bv, (), exact_priced=0, display_prediction=4_548_683)
        md = render_match_review(rec._build_payload())
        self.assertIn('图鉴匹配2件/图标定价0件', md)
        self.assertIn('屏显校正 4,548,683', md)

    def test_2309_settlement_reconciliation_and_baseline_regression(self) -> None:
        summary = SettlementSummary(
            outcome='lost', blind_box_value=6_809_750, winner_spend=5_015_000,
            winner_profit=1_794_750, own_pnl=-106_000, rival_pnls=(-112_000, -127_000),
            items=_2309_settlement_items(), total_cells=103, grade_counts=(), ready=True,
        )
        rec = reconcile_settlement(summary, self.catalog, (Fact('grade', 'S', 'per_item', 557_500),))
        self.assertTrue(rec.reconciled)
        self.assertEqual(rec.residual, 0)
        self.assertEqual(dict(rec.grade_counts).get('Z', 0), 0)
        self.assertEqual(dict(rec.grade_counts).get('S', 0), 10)

    def test_k_grade_mean_drives_unseen_without_low_s_overestimation(self) -> None:
        dist_none = simulate_board_scenarios(self.board_34, (), self.catalog)
        dist_high = simulate_board_scenarios(
            self.board_34,
            (Fact('grade', 'S', 'per_item', 557_500), Fact('category', '音像文件', 'complete', 1)),
            self.catalog,
        )
        bv_none = summarize_distribution(dist_none)
        bv_high = summarize_distribution(dist_high)
        bv_none_pure = summarize_distribution(dist_none, low_cov_p10_factor=0.0)
        bv_high_pure = summarize_distribution(dist_high, low_cov_p10_factor=0.0)
        bv_low = estimate_board(
            self.board_34,
            (Fact('grade', 'S', 'per_item', 140_000), Fact('category', '音像文件', 'complete', 1)),
            self.catalog,
        )
        self.assertGreater(bv_high.supported_prediction, bv_none.supported_prediction + 1_000_000)
        self.assertGreater(bv_high_pure.bid_value, bv_none_pure.bid_value + 1_000_000)
        self.assertGreater(bv_high.bid_value, bv_none.bid_value + 700_000)
        self.assertLessEqual(bv_low.supported_prediction, bv_none.supported_prediction)
        self.assertLessEqual(bv_low.bid_value, bv_none.bid_value)
        self.assertLess(bv_low.prediction, bv_none.prediction)

    def test_l_dynamic_display_compression_and_low_coverage_bid_floor(self) -> None:
        ev_low_cov = Evidence(
            display_range=(2_022_850, 3_758_350), board_low=2_051_550, board_prediction=6_919_681,
            board_bid_value=3_686_547, board_supported_prediction=3_827_297, board_cells=34,
        )
        ev_high_cov = Evidence(
            display_range=(2_022_850, 3_758_350), board_low=2_051_550, board_prediction=6_919_681,
            board_bid_value=3_686_547, board_supported_prediction=3_827_297, board_cells=80,
        )
        self.assertGreater(ev_low_cov.estimate()[1], ev_high_cov.estimate()[1] + 350_000)

        dist = simulate_board_scenarios(
            self.board_34,
            (Fact('grade', 'S', 'per_item', 557_500), Fact('category', '音像文件', 'complete', 1)),
            self.catalog,
        )
        bv_old = summarize_distribution(dist, low_cov_p10_factor=0.0)
        bv_new = summarize_distribution(dist, low_cov_p10_factor=0.65)
        self.assertGreater(bv_new.bid_value, bv_old.bid_value + 350_000)

        # 确认 K/L 叠加后，23:09 补回线索至少可把限价从 1,643,800 抬到 3,100,000+，且回测保持零过拍。
        c23 = BacktestCase(
            '23:09-with-S', self.board_34,
            (Fact('grade', 'S', 'per_item', 557_500), Fact('category', '音像文件', 'complete', 1)),
            (2_022_850, 3_758_350), 6_000, 20_000_000, 6_809_750, 'lost', 5_015_000, 4_600_000, -106_000,
        )
        sim_res = simulate_case(c23, self.catalog, SimulationParams())
        self.assertGreaterEqual(sim_res.grid_cap, 3_100_000)
        self.assertFalse(sim_res.unsafe_overbid)

    def test_m_n_early_final_rival_features_right_tail_voi_and_ev_cap(self) -> None:
        dist = simulate_board_scenarios(
            self.board_34,
            (Fact('grade', 'Z', 'count', 0), Fact('grade', 'S', 'per_item', 140_000), Fact('grade', 'A', 'per_item', 30_000)),
            self.catalog,
        )
        self.assertIsNone(rival_bid_likelihood(dist, 4_600_000, early_final=False, has_large_jump=False))
        w_early = rival_bid_likelihood(dist, 4_600_000, early_final=True, has_large_jump=True)
        self.assertIsNotNone(w_early)
        self.assertLess(float(w_early.min()), 0.9)

        rec = MatchRecorder(Limits(auto_actions=True))
        rec.record_final_state(
            View('final', Evidence(), round_no=2, seconds=22, spend=6_000, balance=20_000_000,
                 highest=600_000, remaining=5, leader_is_self=False),
            3_100_000, 3_700_000, 106_000, summarize_distribution(dist), self.board_34, (), dist,
        )
        rec.record_final_state(
            View('final', Evidence(), round_no=2, seconds=21, spend=6_000, balance=20_000_000,
                 highest=2_100_000, remaining=5, leader_is_self=False),
            3_100_000, 3_700_000, 106_000, summarize_distribution(dist), self.board_34, (), dist,
        )
        payload = rec._build_payload()
        self.assertTrue(payload['rival_summary']['early_final'])
        self.assertTrue(payload['rival_summary']['has_large_jump'])

        # N：即便已明确 Z=0，S 级均价 / S 级总价值仍具高 VOI（识别 6M+ 高 S 右尾），显著高于随机 3 件轮廓。
        d_noz = simulate_board_scenarios(self.board_34, (Fact('grade', 'Z', 'count', 0),), self.catalog)
        clues_n = (
            Clue(0, '所有s级藏品的平均单件价值为', 6_000, (100, 100)),
            Clue(1, '所有s级藏品的总价值为', 6_000, (101, 100)),
            Clue(2, '随机显示3件藏品的轮廓', 6_000, (102, 100)),
        )
        evals_n = rank_clues_by_voi(clues_n, d_noz, self.board_34, (Fact('grade', 'Z', 'count', 0),), self.catalog)
        self.assertGreater(evals_n[0].voi, 25_000)
        self.assertGreater(evals_n[1].voi, 25_000)
        self.assertGreater(evals_n[0].voi, evals_n[2].voi * 3)

        cases = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')
        comp = compare_strategies(cases, self.catalog)
        self.assertEqual(comp['ev_optimal'].unsafe_count, 0)

    def test_handle_init_real_startup_and_read_auction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            class DummyWin:
                is_win_active = False

            class DummyCtrl:
                is_game_window_ready = True
                game_win = DummyWin()

            class DummyOcr:
                @staticmethod
                def run_ocr(*args, **kwargs):
                    return {}

                @staticmethod
                def run_ocr_single_line(*args, **kwargs):
                    return ''

            class DummyCtx:
                controller = DummyCtrl()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            cfg = AuctionConfig(0, 'auction_tycoon')
            app = AuctionApp(DummyCtx(), cfg)
            app.handle_init()

            for attr in (
                'revealed_observations', 'board', 'visible_board', 'stable_board',
                'known_facts', 'catalog', 'recorder', 'scanned_clues',
                'continued_phases', 'settlement_stable_sig', 'reconciled_live_count',
            ):
                self.assertTrue(hasattr(app, attr), f'handle_init 遗漏初始化字段: {attr}')

            res_inactive = app.read_auction()
            self.assertEqual(res_inactive, ('wait', '等待游戏窗口置前', 0.5))

            DummyWin.is_win_active = True
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            app.screenshot = lambda: blank
            res_active = app.read_auction()
            self.assertEqual(res_active, ('wait', '等待可识别的拍卖画面', 0.15))


if __name__ == '__main__':
    unittest.main()
