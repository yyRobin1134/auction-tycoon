import json
import logging
from pathlib import Path
import sys
import tempfile
from time import monotonic
import types
import unittest

import cv2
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
    od_log.log = logging.getLogger('test_auction_tycoon_0818')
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

from auction_tycoon.app import AuctionApp, HighestOutlineOffer, final_prestep_target
from auction_tycoon.board import BoardItem
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.revealed_matcher import collect_reconciled_crops, load_incremental_atlas, recognize_revealed
from auction_tycoon.screen import ClueCard, View
from auction_tycoon.settlement import (
    GRID_DX, GRID_DY, GRID_X0, GRID_Y0, SettlementItem, SettlementSummary,
    reconcile_settlement, save_settlement_sample, segment_settlement_items,
)
from auction_tycoon.simulator import (
    BacktestCase, compare_strategies, fit_rival_distribution, load_backtest_cases,
)
from auction_tycoon.strategy import BID_STEP, Clue, Evidence, Limits
from auction_tycoon.valuation import (
    completed_category_means, load_catalog, simulate_board_scenarios, summarize_distribution,
)


def _cell_block(row: int, col: int, w: int, h: int, grade: str | None, category: str | None,
                *, confirmed: bool = True, exact_price: int | None = None, highest_value: bool = False) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, confirmed, exact_price is not None,
                     exact_price, highest_value=highest_value)


def _0818_final_board_and_facts() -> tuple[tuple[BoardItem, ...], tuple[Fact, ...]]:
    # 2026-12-06 08:18 实测局终拍盘面（32 完整 + 6 虚线，90 格，实值 11,047,250）
    items = (
        BoardItem(0, 0, None, None, None, 'S', '音像文件', ((0, 0),), False),
        _cell_block(0, 1, 2, 1, 'B', '珠宝饰品'),
        BoardItem(0, 3, None, None, None, 'A', '工业物资', ((0, 3),), False),
        _cell_block(0, 6, 1, 1, 'S', '战术装备'),
        _cell_block(0, 7, 3, 3, 'C', '日用服饰'),
        BoardItem(0, 10, None, None, None, 'A', '工业物资', ((0, 10),), False),
        _cell_block(1, 0, 1, 2, 'A', '日用服饰'),
        _cell_block(1, 1, 1, 2, 'A', '珠宝饰品'),
        _cell_block(1, 2, 1, 2, 'B', '战术装备'),
        _cell_block(1, 6, 1, 1, 'A', '音像文件'),
        _cell_block(2, 6, 1, 2, 'A', '日用服饰'),
        _cell_block(2, 10, 1, 1, 'S', '珠宝饰品'),
        _cell_block(2, 11, 1, 2, 'A', '战术装备'),
        _cell_block(3, 0, 2, 2, 'B', '珠宝饰品'),
        _cell_block(3, 2, 1, 2, 'A', None),
        _cell_block(3, 3, 2, 1, 'C', '珠宝饰品'),
        _cell_block(3, 5, 1, 1, 'S', '战术装备'),
        _cell_block(3, 7, 3, 2, 'S', None),
        _cell_block(3, 10, 1, 2, 'C', '日用服饰'),
        _cell_block(4, 3, 1, 2, 'A', '日用服饰'),
        BoardItem(4, 4, None, None, None, 'A', '工业物资', ((4, 4),), False),
        _cell_block(4, 5, 2, 2, 'S', None),
        _cell_block(4, 11, 1, 2, 'S', '日用服饰'),
        _cell_block(5, 2, 1, 1, 'A', '日用服饰'),
        _cell_block(5, 4, 1, 1, 'B', '日用服饰'),
        _cell_block(5, 7, 2, 2, 'S', '日用服饰'),
        _cell_block(5, 9, 2, 2, 'A', None),
        _cell_block(6, 2, 1, 1, None, None),
        _cell_block(6, 5, 1, 2, 'C', '珠宝饰品'),
        _cell_block(6, 6, 1, 2, 'S', '收藏纪念', exact_price=980_000),
        _cell_block(6, 11, 1, 1, 'S', '战术装备'),
        _cell_block(7, 0, 3, 2, 'A', '日用服饰'),
        _cell_block(7, 3, 2, 3, None, '收藏纪念'),
        _cell_block(7, 7, 2, 2, 'S', '音像文件'),
        BoardItem(7, 9, None, None, None, 'A', None, ((7, 9),), False),
        BoardItem(7, 11, None, None, None, 'A', None, ((7, 11),), False),
        _cell_block(9, 0, 1, 1, 'A', '日用服饰'),
        _cell_block(9, 1, 2, 1, 'A', '工业物资', exact_price=480_000),
    )
    facts = (
        Fact('category', '战术装备', 'complete', 1),
        Fact('category', '日用服饰', 'complete', 1),
        Fact('category', '珠宝饰品', 'complete', 1),
        Fact('grade', 'A', 'cells', 56),
        Fact('grade', 'A', 'per_item', 180_068),
        Fact('grade', 'S', 'highest_grade', 1),
    )
    return items, facts


class Test0818AndNextGen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.board_0818, cls.facts_0818 = _0818_final_board_and_facts()

    def test_o1_p1_complete_categories_and_geometric_occupancy_on_0818(self) -> None:
        dist = simulate_board_scenarios(self.board_0818, self.facts_0818, self.catalog)
        bv = summarize_distribution(dist, rival_highest=10_100_000)

        # O1：已知品质未标品类的确认轮廓 (3,7) S / (4,5) S 排除三类已完成低价品类后，单件均值明显抬升。
        idx_37 = next(idx for idx, it in enumerate(dist.sampled) if (it.row, it.col) == (3, 7))
        idx_45 = next(idx for idx, it in enumerate(dist.sampled) if (it.row, it.col) == (4, 5))
        self.assertGreater(float(dist.raw_prices[:, idx_37].mean()), 650_000)
        self.assertGreater(float(dist.raw_prices[:, idx_45].mean()), 750_000)

        # O1 与 P1 合力后，08:18 预测显著逼近 10M+ 且未见格补估不再被 A_cells=56 截零。
        self.assertGreaterEqual(bv.prediction, 9_900_000)
        self.assertGreater(float(np.median(dist.non_z_missing)), 0.5)
        self.assertGreater(bv.unseen_cell_value_median, 150_000)
        # 仍守住 10.24M 内卷安全线，避免 93% 溢价抢拍亏损。
        self.assertLess(bv.bid_value, 9_900_000)

        # completed_category_means 对确认无品类图标轮廓保持同口径排除。
        test_board = (
            _cell_block(0, 0, 2, 2, 'S', '收藏纪念'),
            _cell_block(2, 2, 2, 2, 'S', None),  # 确认无图标轮廓，不得阻断已完成品类均价小计闭合
        )
        facts = (
            Fact('category', '收藏纪念', 'complete', 1),
            Fact('category', '收藏纪念', 'per_item', 980_000),
        )
        means = completed_category_means(test_board, facts, self.catalog, frozenset({'收藏纪念'}))
        self.assertEqual(len(means), 1)
        self.assertTrue(means[0].subtotal_confirmed)

        # 全满 120 格盘面下，空闲格补估仍严格为 0。
        full_board = tuple(_cell_block(r, c, 1, 1, 'A', '日用服饰') for r in range(10) for c in range(12))
        full_dist = simulate_board_scenarios(full_board, (), self.catalog)
        self.assertEqual(float(full_dist.non_z_missing.max()), 0.0)

    def test_o2_cross_phase_buy_to_public_binding_and_defer_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            class DummyCtx:
                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            base_board = (_cell_block(6, 6, 1, 2, 'S', '收藏纪念', exact_price=980_000),)
            added_board = base_board + (_cell_block(7, 3, 2, 3, None, '收藏纪念'),)
            app.board = base_board
            app.stable_board = base_board
            app.last_round_no = 1
            app.known_facts = (Fact('grade', 'S', 'highest_grade', 1),)

            clicks: list[tuple[int, int]] = []
            app.click = lambda pt, ts: clicks.append(pt) or True

            t0 = monotonic()
            app.highest_outline_offer = HighestOutlineOffer(
                'buy', 1, 6_000, 0, base_board, t0, 2, kind='highest_value',
            )
            # 先把 clue_card 置成 purchased 态，模拟扣费后刚出现新轮廓的第 1 帧。
            buy_paid = View(
                'buy', Evidence(), round_no=1, seconds=18, spend=6_000,
                purchases=1, continue_button=(900, 900),
                clue_cards=(ClueCard(2, '随机显示1件最高价值藏品的轮廓和品类', 6_000, (500, 500), 'purchased'),),
            )
            first = app.bind_highest_outline(buy_paid, added_board, t0 + 0.2)
            self.assertEqual(len(first), 2)
            self.assertIsNotNone(app.highest_outline_offer)
            # 绑定尚未完成且距扣费 < 1.8 秒时，maybe_continue 应主动推迟点击继续。
            app.maybe_continue(buy_paid, buy_paid, t0 + 0.3)
            self.assertEqual(clicks, [])

            # 即使已进入同回合 public 阶段，第 2 稳定帧仍能继续完成 (7,3) highest_value 绑定与复盘记录。
            public_view = View('public', Evidence(), round_no=1, seconds=14, spend=6_000)
            second = app.bind_highest_outline(public_view, added_board, t0 + 0.5)
            self.assertIsNone(app.highest_outline_offer)
            hv_item = next(i for i in second if (i.row, i.col) == (7, 3))
            self.assertTrue(hv_item.highest_value)
            self.assertEqual(len(app.recorder.highest_bindings), 1)
            self.assertEqual(app.recorder.highest_bindings[0]['kind'], 'highest_value')
            self.assertGreaterEqual(app.recorder.highest_bindings[0]['ceiling'], 1_400_000)

    def test_o3_outer_rim_color_and_cross_grade_reconciliation(self) -> None:
        # 合成一张 1920x1080 结算图：(0,3) 3x3 紫底(A级)外框 + 内部大量绿色(C级干扰)图案，验证外圈极角采样不被内偏。
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        x1, y1 = round(GRID_X0 + 3 * GRID_DX), round(GRID_Y0 + 0 * GRID_DY)
        x2, y2 = round(GRID_X0 + 6 * GRID_DX) - 4, round(GRID_Y0 + 3 * GRID_DY) - 4
        # 先填 A 级紫色底（RGB 大约 (185, 115, 225) -> HSV H~139, S~125, V~225），再在内部填绿色物体（HSV H~65）。
        img[y1:y2, x1:x2] = (185, 115, 225)
        img[y1 + 14:y2 - 14, x1 + 14:x2 - 14] = (90, 190, 95)
        total_cells, items = segment_settlement_items(img, match_items=False)
        self.assertEqual(total_cells, 9)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].grade, 'A')

        # 测试跨品质线索辅助对账：(0,3) 3x3 若旧版误判为 C 300 造成 +23,700 残差与 A 格数短缺 9 格，应自动转正为 A 24,000。
        base_items = (
            SettlementItem(0, 3, 3, 3, 'C', '日用服饰', 300, 0.77, False),
            SettlementItem(3, 0, 2, 2, 'A', '收藏纪念', 450_000, 0.94, False),
            SettlementItem(5, 0, 1, 1, 'S', '音像文件', 280_000, 0.95, False),
        )
        summary = SettlementSummary(
            outcome='lost',
            blind_box_value=754_000,
            winner_spend=600_000,
            winner_profit=154_000,
            own_pnl=-100_000,
            rival_pnls=(),
            items=base_items,
            total_cells=14,
            grade_counts=(('A', 1), ('C', 1), ('S', 1)),
            ready=True,
        )
        rec = reconcile_settlement(summary, self.catalog, (Fact('grade', 'A', 'cells', 13),))
        self.assertTrue(rec.reconciled)
        self.assertEqual(rec.residual, 0)
        fixed = next(i for i in rec.items if (i.row, i.col) == (0, 3))
        self.assertEqual(fixed.grade, 'A')
        self.assertEqual(fixed.price, 24_000)

    def test_p2_final_prestep_and_large_step_acceleration(self) -> None:
        # 大步预调规则：正常步 +2*BID_STEP；余次<=2或对手大跳价且 headroom >= 4*BID_STEP 时直接预调 +4*BID_STEP。
        self.assertEqual(final_prestep_target(5_600_000, 8_100_000, 5_600_000, 3, 10, False, True), 6_600_000)
        self.assertEqual(final_prestep_target(5_600_000, 8_100_000, 5_600_000, 2, 10, True, True), 7_600_000)
        self.assertIsNone(final_prestep_target(5_600_000, 8_100_000, 5_600_000, 3, 2, False, True))

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            class DummyCtx:
                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            clicks: list[tuple[int, int]] = []
            app.click = lambda pt, ts: clicks.append(pt) or True

            # 若 headroom >= 4*BID_STEP (cap >= 9,600,000)，面对 4*BID_STEP 跳价应走 add_large (200, 200) 一步到位（3 档改走 Y5 X3 3 连击）！
            ev_high = Evidence(board_low=10_200_000, board_prediction=10_800_000, board_bid_value=10_500_000, board_cells=90)
            prev_h = View(
                'final', ev_high, round_no=4, seconds=4, spend=44_000, balance=20_000_000,
                highest=8_600_000, starting=600_000, draft=7_100_000, remaining=2, leader_is_self=False,
                add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
            )
            cur_h = View(
                'final', ev_high, round_no=4, seconds=4, spend=44_000, balance=20_000_000,
                highest=8_600_000, starting=600_000, draft=7_100_000, remaining=2, leader_is_self=False,
                add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
            )
            app.handle_final(cur_h, prev_h, monotonic())
            self.assertEqual(clicks, [(200, 200)])
            self.assertIsNotNone(app.pending_adjustment)
            self.assertEqual(app.pending_adjustment.expected, 7_100_000 + 4 * BID_STEP)

    def test_p3_p4_conditional_rival_gate_and_incremental_atlas_hygiene(self) -> None:
        bt = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')
        c0818 = BacktestCase(
            '08:18', self.board_0818, self.facts_0818, (6_797_350, 9_562_700), 44_000, 20_000_000,
            11_047_250, 'lost', 10_242_000, 10_100_000, -144_000,
        )
        comp = compare_strategies(bt + (c0818,), self.catalog)
        self.assertEqual(comp['ev_optimal'].unsafe_count, 0)
        res_0818 = next(r for r in comp['ev_optimal'].per_case if r.name == '08:18')
        self.assertFalse(res_0818.won)
        self.assertFalse(res_0818.unsafe_overbid)
        self.assertIn('normal_ratio_quantiles', comp['rival_fit'])
        self.assertIn('early_ratio_quantiles', comp['rival_fit'])

        # P4：验证仅零残差 (reconciled=true, residual=0) 结算裁图入库增量图谱，且未对账错误裁图被彻底隔离。
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # 构造一枚高纹理特征丰富的 2x1 A级图标，同时写入盘面区域与结算图并验证双轨匹配。
            rng = np.random.default_rng(2026)
            pattern = np.zeros((136, 136, 3), dtype=np.uint8)
            pattern[:, :] = (165, 95, 195)
            for _ in range(90):
                cx, cy = int(rng.integers(18, 118)), int(rng.integers(18, 118))
                col = tuple(int(v) for v in rng.integers(40, 250, size=3))
                cv2.circle(pattern, (cx, cy), int(rng.integers(3, 10)), col, -1)
            cv2.rectangle(pattern, (22, 22), (114, 114), (245, 240, 120), 2)

            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            # 在盘面 (row=0, col=0, 2x1) 放入 A 级 HSV 填充（H~130, S~135, V~150）+ 丰富图案。
            bx, by = round(270 + 0 * 67.7), round(240 + 0 * 67.8)
            bx2, by2 = round(270 + 2 * 67.7) - 5, round(240 + 1 * 67.8) - 5
            tile_h, tile_w = by2 - by, bx2 - bx
            board_patch = cv2.resize(pattern, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            hsv_patch = cv2.cvtColor(board_patch, cv2.COLOR_RGB2HSV)
            hsv_patch[:6, :, :] = (128, 135, 145)
            hsv_patch[:, :6, :] = (128, 135, 145)
            hsv_patch[:20, :20, :] = (128, 135, 145)
            board_rgb = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2RGB)
            frame[by:by2, bx:bx2] = board_rgb

            # 将同图案缩放到结算面板 (0, 0) 2x1，分别保存一条 reconciled=true 与一条 reconciled=false 的错误价格样本。
            settle_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            sx1, sy1 = round(GRID_X0), round(GRID_Y0)
            sx2, sy2 = round(GRID_X0 + 2 * GRID_DX) - 4, round(GRID_Y0 + 1 * GRID_DY) - 4
            settle_img[sy1:sy2, sx1:sx2] = cv2.resize(board_rgb, (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_AREA)

            good_summary = SettlementSummary(
                'lost', 912_345, 700_000, 212_345, -100_000, (),
                (SettlementItem(0, 0, 2, 1, 'A', '工业物资', 912_345, 0.99, False),),
                2, (('A', 1),), True, reconciled=True, residual=0,
            )
            bad_summary = SettlementSummary(
                'lost', 9_999_999, 700_000, 0, -100_000, (),
                (SettlementItem(0, 0, 2, 1, 'A', '工业物资', 9_888_888, 0.40, True),),
                2, (('A', 1),), True, reconciled=False, residual=111_111,
            )
            save_settlement_sample(data_dir, '20261206_100000', settle_img, good_summary)
            save_settlement_sample(data_dir, '20261206_100001', settle_img, bad_summary)
            # 额外写入一张假未对账裁图到 crops/，验证 collect_reconciled_crops 会跳过未对账条目。
            poisoned_dir = data_dir / 'crops' / 'A_工业物资_2x1_9888888'
            poisoned_dir.mkdir(parents=True, exist_ok=True)
            _, enc_bad = cv2.imencode('.png', cv2.cvtColor(board_rgb, cv2.COLOR_RGB2BGR))
            (poisoned_dir / '20261206_100001_r0c0.png').write_bytes(enc_bad.tobytes())

            verified = collect_reconciled_crops(data_dir)
            self.assertEqual(len(verified), 1)
            self.assertEqual(verified[0][5], 912_345)

            atlas = load_incremental_atlas(data_dir)
            self.assertIsNotNone(atlas)
            b_item = _cell_block(0, 0, 2, 1, 'A', '工业物资')
            b_item = BoardItem(b_item.row, b_item.col, b_item.width, b_item.height, b_item.cells,
                               'A', '工业物资', b_item.visible_cells, True, True)
            matched = recognize_revealed(frame, b_item, extra_atlas=atlas)
            self.assertIsNotNone(matched)
            self.assertEqual(matched.price, 912_345)
            self.assertEqual(matched.category, '工业物资')


if __name__ == '__main__':
    unittest.main()
