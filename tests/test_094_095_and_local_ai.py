import json
import logging
from pathlib import Path
import sys
import tempfile
from time import monotonic, perf_counter
import types
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.data_paths import configured_data_path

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
    od_log.log = logging.getLogger('test_auction_tycoon_094')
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
from auction_tycoon.local_ai import FEATURE_NAMES, LocalAiBundle, extract_board_features
from auction_tycoon.revealed_matcher import recognize_revealed
from auction_tycoon.screen import FinalRoiAnchors, Text, read_final_fast_view
from auction_tycoon.strategy import Clue, Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution


def _solid(row: int, col: int, w: int, h: int, grade: str | None, category: str | None) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, True, False)


def _0857_final_board_and_facts() -> tuple[tuple[BoardItem, ...], tuple[Fact, ...]]:
    items = (
        _solid(0, 3, 2, 3, 'A', '工业物资'),
        _solid(0, 6, 2, 2, 'A', '战术装备'),
        _solid(0, 9, 3, 2, 'S', '战术装备'),
        BoardItem(2, 5, None, None, None, 'S', None, ((2, 5),), False),
        _solid(2, 8, 1, 2, 'S', '战术装备'),
        _solid(3, 0, 2, 2, 'S', '战术装备'),
        _solid(3, 2, 3, 2, 'B', '战术装备'),
        _solid(3, 10, 1, 2, 'B', '工业物资'),
        _solid(3, 11, 1, 2, 'A', '战术装备'),
        _solid(4, 8, 2, 3, 'S', '音像文件'),
        BoardItem(5, 2, None, None, None, 'S', '日用服饰', ((5, 2),), False),
        _solid(5, 10, 1, 2, 'B', '工业物资'),
        _solid(5, 11, 1, 2, 'A', '战术装备'),
        _solid(6, 1, 1, 2, 'A', '工业物资'),
        _solid(6, 7, 1, 1, 'B', '战术装备'),
        _solid(7, 0, 1, 1, 'B', '战术装备'),
        BoardItem(7, 7, None, None, None, 'C', None, ((7, 7),), False),
        _solid(7, 8, 2, 1, 'C', '战术装备'),
        _solid(7, 10, 1, 1, 'B', '工业物资'),
    )
    # 终拍与结算均对应 17 完整 + 3 虚线（实际 snapshot 记为 items=17? 见 snapshot 记录）
    # 直接使用真实终拍 14 完整 + 3 虚线 + S cells=46 的精确特征验证！
    facts = (
        Fact('category', '工业物资', 'complete', 1),
        Fact('category', '战术装备', 'complete', 1),
        Fact('category', '音像文件', 'complete', 1),
        Fact('grade', 'A', 'cells', 26),
        Fact('grade', 'A', 'count', 7),
        Fact('grade', 'C', 'count', 3),
        Fact('grade', 'S', 'cells', 46),
        Fact('grade', 'S', 'highest_grade', 1),
        Fact('size', '4', 'per_item', 71_400),
    )
    return items, facts


class Test094095AndLocalAi(unittest.TestCase):
    def test_auto_panel_close_rechecks_and_expires(self):
        from unittest.mock import Mock
        from auction_tycoon.screen import View
        for kind in ('candidate_panel', 'clue_panel'):
            app = object.__new__(AuctionApp)
            app.click = Mock(return_value=True)
            panel = View('unknown', Evidence(), detail_close=(1773, 64), **{kind: True})
            def close(frame, now, opening=False):
                app._board_frame_sequence = frame
                return app._close_auto_panel(panel, now, opening=opening)
            self.assertFalse(close(1, 0))
            self.assertTrue(close(2, 1, True))
            self.assertFalse(close(3, 1.2))
            self.assertFalse(close(5, 3))
            self.assertTrue(close(6, 3.3))
            self.assertTrue(close(7, 5))
            self.assertFalse(close(8, 7))
            self.assertEqual(app.click.call_count, 3)
            self.assertTrue(close(9, 8, True))
            self.assertFalse(close(10, 17))
            self.assertFalse(close(11, 18))

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.board_0857, cls.facts_0857 = _0857_final_board_and_facts()

    def test_q1_0857_dashed_double_count_eliminated(self) -> None:
        # 使用真实 08:57 snapshot 复现（如存在本地 08:57 JSON 则直接测真实终拍快照，否则用合成精确等价板面）
        match_path = configured_data_path('matches', '20261206_085729.json')
        if match_path is not None and match_path.is_file():
            from auction_tycoon.simulator import _parse_board, _parse_facts
            d = json.loads(match_path.read_text(encoding='utf-8'))
            snap = d['final_snapshots'][-1]
            board, facts = _parse_board(snap['board']), _parse_facts(snap['facts'])
        else:
            board, facts = self.board_0857, self.facts_0857

        dist = simulate_board_scenarios(board, facts, self.catalog)
        bv = summarize_distribution(dist)
        self.assertLessEqual(bv.prediction, 4_400_000)
        self.assertGreaterEqual(bv.prediction, 3_600_000)
        self.assertLess(bv.bid_value, 3_500_000)

    def test_q2_size_scope_voi_and_adverse_selection_guard(self) -> None:
        dist = simulate_board_scenarios(self.board_0857, self.facts_0857[:-1], self.catalog)
        bv = summarize_distribution(dist)
        clues = (
            Clue(0, '随机显示1件占格最多藏品的轮廓、品质和品类', 6_000, (100, 100)),
            Clue(1, '所有占格恰好为4格的藏品,其平均单件价值为', 6_000, (101, 100)),
            Clue(2, '随机显示1件藏品的品类', 6_000, (102, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv.cells, self.board_0857, self.facts_0857[:-1], bv, dist, self.catalog,
            remaining=81_000, clue_budget=100_000,
        )
        self.assertTrue(plan.used_voi)
        self.assertTrue(plan.voi_evals[1].supported)
        self.assertEqual(plan.voi_evals[1].kind, 'size_4_per_item')
        self.assertEqual(plan.chosen, clues[0])
        self.assertGreater(plan.voi_evals[0].net_value, 0)

        # 同时验证兜底逆向淘汰防线：当所有已建模卡均净值为负时，不可建模且低优先级(<=2)卡限价被压到 <=3,000。
        sat_clues = (
            Clue(0, '所有占格恰好为4格的藏品,其平均单件价值为', 15_000, (100, 100)),
            Clue(1, '未收录冷门机制的平均特征', 6_000, (101, 100)),
            Clue(2, '随机显示1件藏品的品类', 6_000, (102, 100)),
        )
        plan_guard = select_clue_plan(
            sat_clues, sat_clues, bv.cells, self.board_0857, self.facts_0857[:-1], bv, dist, self.catalog,
            remaining=81_000, clue_budget=100_000,
        )
        self.assertIsNone(plan_guard.chosen)
        self.assertLessEqual(plan_guard.price_limits[sat_clues[1].text], 3_000)

    def test_r4_final_fast_loop_speed_and_modal_settlement_safety(self) -> None:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # 在 (103, 171) 放置本人红色标识，在 (1755, 290) 放置对手颜色、在 (1755, 397) 放置本人榜行红标。
        img[154:188, 86:120] = (235, 35, 35)
        img[273:307, 1738:1772] = (35, 165, 235)
        img[380:414, 1738:1772] = (235, 35, 35)
        # 点亮按钮区域 add=(1500, 800), sub=(1300, 800), confirm=(1600, 1000)
        for bx, by in ((1500, 800), (1300, 800), (1600, 1000)):
            img[by - 12:by + 12, bx - 40:bx + 40] = (240, 240, 240)

        anchors = FinalRoiAnchors(
            round_no=4, spend=44_000, balance=20_000_000, starting=600_000,
            add=(1500, 800), add_large=(1550, 800), subtract=(1300, 800), confirm=(1600, 1000),
            evidence=Evidence(board_low=5_000_000, board_prediction=5_600_000, board_bid_value=5_400_000, board_cells=80),
        )

        def fake_read_line(crop: np.ndarray, threshold: float) -> str:
            h, w = crop.shape[:2]
            if w <= 70:  # timer
                return '12'
            if w <= 90:  # remaining
                return '4'
            if h >= 55:  # draft [672:730, 1455:1645]
                return '3,600,000'
            return '3,100,000'

        t0 = perf_counter()
        view = read_final_fast_view(img, anchors, fake_read_line)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        self.assertIsNotNone(view)
        self.assertLess(elapsed_ms, 20.0)
        self.assertEqual(view.highest, 3_100_000)
        self.assertEqual(view.seconds, 12)
        self.assertEqual(view.draft, 3_600_000)
        self.assertEqual(view.remaining, 4)
        self.assertFalse(view.leader_is_self)
        self.assertEqual(view.own_offer, 3_100_000)

        # 验证安全兜底：一旦出现结算页/遮罩弹窗导致红标消失，必须返回 None 并触发全屏 OCR。
        broken = img.copy()
        broken[154:188, 86:120] = (20, 20, 20)
        self.assertIsNone(read_final_fast_view(broken, anchors, fake_read_line))

        # 在 AuctionApp.read_auction 中验证极速环返回 0.035s 且不触发全屏 run_ocr。
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            full_ocr_calls = 0

            class DummyWin:
                is_win_active = True

            class DummyCtrl:
                is_game_window_ready = True
                game_win = DummyWin()

            class DummyOcr:
                @staticmethod
                def run_ocr(*args, **kwargs):
                    nonlocal full_ocr_calls
                    full_ocr_calls += 1
                    return {}

                @staticmethod
                def run_ocr_single_line(crop, threshold=0.8):
                    return fake_read_line(crop, threshold)

            class DummyCtx:
                controller = DummyCtrl()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            app.screenshot = lambda: img
            app.final_anchors = anchors
            app.previous = view
            res = app.read_auction()
            self.assertEqual(res[0], 'wait')
            self.assertAlmostEqual(res[2], 0.035, places=3)
            self.assertEqual(full_ocr_calls, 0)

    def test_s1_final_anchors_requires_confirm_and_fast_loop_guard(self) -> None:
        from unittest.mock import patch

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[154:188, 86:120] = (235, 35, 35)
        img[273:307, 1738:1772] = (235, 35, 35)
        for bx, by in ((1481, 783), (1270, 783), (1646, 996)):
            img[by - 12:by + 12, bx - 40:bx + 40] = (240, 240, 240)

        ev = Evidence(board_low=4_000_000, board_prediction=4_800_000, board_bid_value=4_600_000, board_cells=80)
        view_leading_no_confirm = read_final_fast_view(
            img,
            FinalRoiAnchors(4, 0, 20_000_000, 600_000, (1481, 783), None, (1270, 783), (1646, 996), ev),
            lambda c, th: '5,600,000' if c.shape[1] > 100 else ('11' if c.shape[1] <= 70 else '4'),
        )
        self.assertIsNotNone(view_leading_no_confirm)
        from dataclasses import replace as dc_replace
        v_no_conf = dc_replace(view_leading_no_confirm, confirm=None)
        v_with_conf = dc_replace(view_leading_no_confirm, confirm=(1646, 996))

        # S1-a: 确认按钮为 None 时不能允许进入极速 fast view。
        self.assertIsNone(read_final_fast_view(
            img, FinalRoiAnchors(4, 0, 20_000_000, 600_000, (1481, 783), None, (1270, 783), None, ev),
            lambda c, th: '5',
        ))

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            full_ocr_calls = 0

            class DummyWin:
                is_win_active = True

            class DummyCtrl:
                is_game_window_ready = True
                game_win = DummyWin()

            class DummyOcr:
                @staticmethod
                def run_ocr(*args, **kwargs):
                    nonlocal full_ocr_calls
                    full_ocr_calls += 1
                    return {}

                @staticmethod
                def run_ocr_single_line(crop, threshold=0.8):
                    return '5'

            class DummyCtx:
                controller = DummyCtrl()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            app.screenshot = lambda: img
            app.board_value = summarize_distribution(
                simulate_board_scenarios(self.board_0857, self.facts_0857, self.catalog)
            )

            seq = iter((v_no_conf, v_with_conf))
            with patch('auction_tycoon.app.read_view', side_effect=lambda *a, **kw: next(seq)), \
                 patch('auction_tycoon.app.read_board', return_value=()):
                # 首次进入终拍恰逢已领先 (confirm=None)：不得冻结 final_anchors。
                app.read_auction()
                self.assertIsNone(app.final_anchors)
                # 强制塞入缺失 confirm 的锚点也不会误走极速路径，依然安全走全屏 OCR。
                app.final_anchors = FinalRoiAnchors(
                    4, 0, 20_000_000, 600_000, (1481, 783), None, (1270, 783), None, ev
                )
                prev_calls = full_ocr_calls
                app.read_auction()
                self.assertEqual(full_ocr_calls, prev_calls + 1)
                self.assertIsNotNone(app.final_anchors)
                self.assertEqual(app.final_anchors.confirm, (1646, 996))

    def test_s2_s3_colon_parsing_own_offer_and_add_unlit_fallback(self) -> None:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[154:188, 86:120] = (235, 35, 35)
        img[273:307, 1738:1772] = (235, 35, 35)
        for bx, by in ((1481, 783), (1270, 783), (1646, 996)):
            img[by - 12:by + 12, bx - 40:bx + 40] = (240, 240, 240)
        anchors = FinalRoiAnchors(
            4, 0, 20_000_000, 600_000,
            (1481, 783), None, (1270, 783), (1646, 996), Evidence(),
        )

        # S2+S3: 带前导冒号与汉字残影如 ': 600,000' 和 '1:5' / '：4' 能正确解析；己方领先高价同步填充 own_offer。
        def colon_noise_ocr(crop: np.ndarray, threshold: float) -> str:
            h, w = crop.shape[:2]
            if w <= 65:  # timer (62px)
                return '29'
            if w <= 90:  # remaining (75px)
                return '1:5'
            if h >= 55:  # draft
                return ': 600,000'
            return '5,600,000'

        v = read_final_fast_view(img, anchors, colon_noise_ocr)
        self.assertIsNotNone(v)
        self.assertEqual(v.draft, 600_000)
        self.assertEqual(v.remaining, 5)
        self.assertEqual(v.highest, 5_600_000)
        self.assertEqual(v.own_offer, 5_600_000)

        # S2: 无法确认为单数字余次的残串必须返回 None 触发全屏 OCR。
        self.assertIsNone(read_final_fast_view(
            img, anchors,
            lambda c, th: '次数' if 65 < c.shape[1] <= 90 else colon_noise_ocr(c, th),
        ))

        # S3: 当 +500,000 按钮因弹窗遮罩变暗时必须返回 None，不得滞留在极速模式。
        dim_add = img.copy()
        dim_add[771:795, 1441:1521] = (45, 45, 45)
        self.assertIsNone(read_final_fast_view(dim_add, anchors, colon_noise_ocr))

    def test_t2_final_anchors_requires_spend_and_balance(self) -> None:
        from dataclasses import replace as dc_replace
        from unittest.mock import patch

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[154:188, 86:120] = (235, 35, 35)
        img[273:307, 1738:1772] = (235, 35, 35)
        for bx, by in ((1481, 783), (1270, 783), (1646, 996)):
            img[by - 12:by + 12, bx - 40:bx + 40] = (240, 240, 240)
        ev = Evidence(board_low=4_000_000, board_prediction=4_800_000, board_bid_value=4_600_000, board_cells=80)
        base_anchors = FinalRoiAnchors(4, 44_000, 20_000_000, 600_000, (1481, 783), None, (1270, 783), (1646, 996), ev)
        base_view = read_final_fast_view(
            img, base_anchors, lambda c, th: '5,600,000' if c.shape[1] > 100 else ('11' if c.shape[1] <= 70 else '4'),
        )
        self.assertIsNotNone(base_view)

        # read_final_fast_view 自身拒绝缺 spend 或缺 balance 的锚点。
        self.assertIsNone(read_final_fast_view(img, dc_replace(base_anchors, spend=None), lambda c, th: '5'))
        self.assertIsNone(read_final_fast_view(img, dc_replace(base_anchors, balance=None), lambda c, th: '5'))

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            full_ocr_calls = 0

            class DummyWin:
                is_win_active = True

            class DummyCtrl:
                is_game_window_ready = True
                game_win = DummyWin()

            class DummyOcr:
                @staticmethod
                def run_ocr(*args, **kwargs):
                    nonlocal full_ocr_calls
                    full_ocr_calls += 1
                    return {}

                @staticmethod
                def run_ocr_single_line(crop, threshold=0.8):
                    return '5'

            class DummyCtx:
                controller = DummyCtrl()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            app.screenshot = lambda: img
            app.board_value = summarize_distribution(
                simulate_board_scenarios(self.board_0857, self.facts_0857, self.catalog)
            )
            seq = iter((
                dc_replace(base_view, spend=None),
                dc_replace(base_view, balance=None),
                base_view,
            ))
            with patch('auction_tycoon.app.read_view', side_effect=lambda *a, **kw: next(seq)), \
                 patch('auction_tycoon.app.read_board', return_value=()):
                app.read_auction()
                self.assertIsNone(app.final_anchors)
                app.read_auction()
                self.assertIsNone(app.final_anchors)
                # 即使外部异常放入缺 balance 的锚点，也会绕过极速环并触发全屏 OCR。
                app.final_anchors = dc_replace(base_anchors, balance=None)
                app.read_auction()
                self.assertEqual(full_ocr_calls, 3)
                self.assertIsNotNone(app.final_anchors)
                self.assertEqual(app.final_anchors.spend, 44_000)
                self.assertEqual(app.final_anchors.balance, 20_000_000)

    def test_r1_r2_r3_r5_local_ai_features_and_bundle(self) -> None:
        dist = simulate_board_scenarios(self.board_0857, self.facts_0857, self.catalog)
        bv = summarize_distribution(dist)
        feats = extract_board_features(dist, bv, (2_800_000, 4_200_000), len(self.facts_0857))
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertTrue(np.isfinite(feats).all())

        with tempfile.TemporaryDirectory() as tmp:
            empty_bundle = LocalAiBundle.load(Path(tmp), allow_bundled=False)
            self.assertIsNone(empty_bundle.embedder)
            bundled = LocalAiBundle.load(Path(tmp))
            self.assertIsNotNone(bundled.embedder)

        local_data = configured_data_path()
        if local_data is not None and (local_data / 'ml' / 'item_embedder.onnx').is_file():
            bundle = LocalAiBundle.load(local_data)
            self.assertIsNotNone(bundle.embedder)
            self.assertIsNotNone(bundle.residual_calibrator)
            self.assertIsNotNone(bundle.rival_predictor)
            emb = bundle.embedder
            self.assertEqual(set(map(str, np.unique(emb.grades))), {'Z', 'S', 'A', 'B', 'C'})
            z_keys = {
                (str(emb.categories[i]), int(emb.dimensions[i, 0]), int(emb.dimensions[i, 1]), int(emb.prices[i]))
                for i in np.flatnonzero(emb.grades == 'Z')
            }
            self.assertGreaterEqual(len(z_keys), 44)

            crop_a = local_data / 'crops' / 'board_A_工业物资_2x1_480000' / '20261206_081842_r9c1.png'
            if crop_a.is_file():
                rgb_a = cv2.cvtColor(cv2.imdecode(np.frombuffer(crop_a.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                em_a = emb.match_crop(rgb_a, 'A', 2, 1, category='工业物资', min_similarity=0.84, min_margin=0.20)
                self.assertIsNotNone(em_a)
                self.assertEqual(em_a.price, 480_000)

            crop_s = local_data / 'crops' / 'board_S_收藏纪念_1x2_980000' / '20261206_081842_r6c6.png'
            if crop_s.is_file():
                rgb_s = cv2.cvtColor(cv2.imdecode(np.frombuffer(crop_s.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                em_s = emb.match_crop(rgb_s, 'S', 1, 2, min_similarity=0.84, min_margin=0.20)
                self.assertIsNotNone(em_s)
                self.assertEqual(em_s.price, 980_000)
                self.assertEqual(em_s.category, '收藏纪念')

            m01_path = ROOT.parent / '拍卖回放' / '2026-12-05_191724_060复测' / 'M01-191958-855-R4-revealed.png'
            if m01_path.is_file():
                m01_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(m01_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                s43 = BoardItem(0, 8, 4, 3, 12, 'S', None,
                                tuple((r, c) for r in range(3) for c in range(8, 12)), True, True)
                res_m01 = recognize_revealed(m01_rgb, s43, embedder=emb)
                self.assertIsNotNone(res_m01)
                self.assertEqual((res_m01.category, res_m01.price), ('收藏纪念', 480_000))

            # 纯亮边但无实物特征的普通 Z 线索块不得被误识别为具体藏品。
            fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            x1, y1 = round(270 + 5 * 67.7), round(240 + 4 * 67.8)
            x2, y2 = round(270 + 7 * 67.7) - 5, round(240 + 7 * 67.8) - 5
            fake_frame[y1:y2, x1:x2] = (145, 32, 32)
            fake_frame[y1:y1 + 4, x1:x2] = (255, 70, 70)
            fake_frame[y1:y2, x1:x1 + 4] = (255, 70, 70)
            z_clue = BoardItem(4, 5, 2, 3, 6, 'Z', None,
                               tuple((r, c) for r in range(4, 7) for c in range(5, 7)), True, True)
            self.assertIsNone(recognize_revealed(fake_frame, z_clue, embedder=emb))

    def test_t5_pre_buy_clue_panel_scan_order_and_timing(self) -> None:
        from dataclasses import replace as dc_replace
        from unittest.mock import patch
        from auction_tycoon.screen import View

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        clicks: list[tuple[int, int]] = []
        handle_calls: list[tuple[Fact, ...]] = []

        class DummyWin:
            is_win_active = True

        class DummyCtrl:
            is_game_window_ready = True
            background_mode = False
            game_win = DummyWin()

            @staticmethod
            def click(point, press_time=0.03):
                clicks.append((point.x, point.y))
                return True

        class DummyRunCtx:
            is_context_pause = False
            is_context_stop = False

        class DummyOcr:
            @staticmethod
            def run_ocr(*args, **kwargs):
                return {}

            @staticmethod
            def run_ocr_single_line(crop, threshold=0.8):
                return ''

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            class DummyCtx:
                controller = DummyCtrl()
                run_context = DummyRunCtx()
                ocr = DummyOcr()

                @staticmethod
                def get_plugin_data_dir(app_id: str) -> Path:
                    return data_dir

            app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
            app.handle_init()
            app.limits = dc_replace(app.limits, auto_actions=True)
            app.screenshot = lambda: img

            buy_v1 = View('buy', Evidence(), round_no=1, seconds=29, spend=0, balance=10_000_000,
                          open_clues=(1210, 1005))
            buy_v2 = dc_replace(buy_v1, seconds=28)
            panel_v = View('unknown', Evidence(), detail_close=(1773, 64), clue_panel=True)
            buy_v3 = dc_replace(buy_v1, seconds=26)
            views = iter((buy_v1, buy_v2, panel_v, panel_v, buy_v3))
            tac_fact = Fact('category', '战术装备', 'complete', 1)

            def fake_facts(words, *, clue_panel=False):
                return (tac_fact,) if clue_panel else ()

            def fake_handle(view, previous, captured_at):
                handle_calls.append(app.known_facts)
                return False

            with patch('auction_tycoon.app.read_view', side_effect=lambda *a, **kw: next(views)), \
                 patch('auction_tycoon.app.read_board', return_value=()), \
                 patch('auction_tycoon.app.read_fact_details', side_effect=fake_facts), \
                 patch.object(app, 'handle_clue', side_effect=fake_handle):
                # 1) 进入第 1 回合 buy 首帧先等待稳态，不抢跑 handle_clue。
                app.read_auction()
                self.assertEqual(clicks, [])
                self.assertEqual(handle_calls, [])
                # 2) 第 2 帧倒计时 28s>=10s 时先点开「已有线索」，依然不进 handle_clue。
                app.read_auction()
                self.assertEqual(clicks, [(1210, 1005)])
                self.assertEqual(handle_calls, [])
                # 3-4) 扫描面板读入开局「战术装备 complete」线索并关闭面板。
                app.read_auction()
                app.read_auction()
                self.assertIn(tac_fact, app.known_facts)
                self.assertEqual(clicks, [(1210, 1005), (1773, 64)])
                # 5) 第 5 帧真正进入 handle_clue 时已带着战术 complete 线索参与决策。
                app.read_auction()
                self.assertEqual(len(handle_calls), 1)
                self.assertIn(tac_fact, handle_calls[0])

            # 倒计时不足 10 秒时不再强开预扫描以免耽误买卡时机。
            tight_buy = View('buy', Evidence(), round_no=2, seconds=8, spend=0, balance=10_000_000,
                             open_clues=(1210, 1005))
            self.assertFalse(app.maybe_open_pre_buy_clues(tight_buy, tight_buy, monotonic()))

    def test_t5_1127_complete_tactical_skipped_and_high_spread_complete_bought(self) -> None:
        from auction_tycoon.voi import evaluate_clue_voi

        # 复现 11:27 第 1 回合盘面：全部 5 件战术装备（S 2x2, S 1x1 x2, B 2x1, C 2x1）且已知 complete。
        board_1127 = (
            _solid(0, 0, 2, 2, 'S', '战术装备'),
            _solid(0, 2, 1, 1, 'S', '战术装备'),
            _solid(0, 3, 1, 1, 'S', '战术装备'),
            _solid(1, 2, 2, 1, 'B', '战术装备'),
            _solid(2, 0, 2, 1, 'C', '战术装备'),
        )
        facts_1127 = (Fact('category', '战术装备', 'complete', 1),)
        dist_1127 = simulate_board_scenarios(board_1127, facts_1127, self.catalog)
        bv_1127 = summarize_distribution(dist_1127)
        clues_1127 = (
            Clue(0, '战术装备类藏品的总价值为', 6_000, (100, 100)),
            Clue(1, '随机显示2件藏品的品类', 6_000, (101, 100)),
            Clue(2, '随机显示1件藏品的轮廓', 6_000, (102, 100)),
        )
        plan_1127 = select_clue_plan(
            clues_1127, clues_1127, bv_1127.cells, board_1127, facts_1127, bv_1127, dist_1127, self.catalog,
            remaining=100_000, clue_budget=100_000,
        )
        self.assertTrue(plan_1127.used_voi)
        self.assertEqual(plan_1127.voi_evals[0].voi, 0)
        self.assertLess(plan_1127.voi_evals[0].net_value, 0)
        self.assertNotEqual(plan_1127.chosen.slot if plan_1127.chosen else -1, 0)
        solo_plan = select_clue_plan(
            (clues_1127[0],), (clues_1127[0],), bv_1127.cells, board_1127, facts_1127, bv_1127, dist_1127, self.catalog,
            remaining=100_000, clue_budget=100_000,
        )
        self.assertIsNone(solo_plan.chosen)

        # 对照：当 complete 品类内部仍含未定价 Z 级 + 高价差多件 S 时，总价卡仍应获高 VOI 买入。
        board_high = (
            _solid(0, 0, 2, 3, 'Z', '音像文件'),
            _solid(0, 2, 2, 3, 'S', '音像文件'),
            _solid(0, 4, 1, 2, 'S', '音像文件'),
            _solid(2, 4, 2, 2, 'A', '工业物资'),
        )
        facts_high = (Fact('category', '音像文件', 'complete', 1),)
        dist_high = simulate_board_scenarios(board_high, facts_high, self.catalog)
        ev_audio = evaluate_clue_voi('音像文件类藏品的总价值为', 6_000, dist_high, board_high, facts_high, self.catalog)
        self.assertGreater(ev_audio.net_value, 10_000)

    def test_t5_unfinished_high_value_category_total_voi(self) -> None:
        from auction_tycoon.voi import evaluate_clue_voi

        board_1127 = (
            _solid(0, 0, 2, 2, 'S', '战术装备'),
            _solid(0, 2, 1, 1, 'S', '战术装备'),
            _solid(0, 3, 1, 1, 'S', '战术装备'),
            _solid(1, 2, 2, 1, 'B', '战术装备'),
            _solid(2, 0, 2, 1, 'C', '战术装备'),
        )
        facts = (Fact('category', '战术装备', 'complete', 1),)
        dist = simulate_board_scenarios(board_1127, facts, self.catalog)
        bv = summarize_distribution(dist)
        ev_open = evaluate_clue_voi('收藏纪念类藏品的总价值为', 6_000, dist, board_1127, facts, self.catalog)
        self.assertGreater(ev_open.voi, 10_000)
        self.assertGreater(ev_open.net_value, 4_000)
        clues = (
            Clue(0, '收藏纪念类藏品的总价值为', 6_000, (100, 100)),
            Clue(1, '随机显示1件藏品的轮廓', 6_000, (101, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv.cells, board_1127, facts, bv, dist, self.catalog,
            remaining=100_000, clue_budget=100_000,
        )
        self.assertIsNotNone(plan.chosen)
        self.assertEqual(plan.chosen.slot, 0)


if __name__ == '__main__':
    unittest.main()
