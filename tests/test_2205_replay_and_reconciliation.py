import json
from pathlib import Path
import logging
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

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
    od_log.log = logging.getLogger('test_auction_tycoon')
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
from auction_tycoon.clue_policy import SINGLE_ATTRIBUTE_LIMIT, assess_clue, select_clue_plan
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact, ParsedFact, read_fact_details, validate_fact
from auction_tycoon.recorder import MatchRecorder, render_match_review
from auction_tycoon.screen import ClueCard, Text, View
from auction_tycoon.settlement import (
    SettlementItem, SettlementSummary, reconcile_dataset_file, reconcile_settlement, save_settlement_sample,
)
from auction_tycoon.simulator import compare_strategies, fit_rival_distribution, load_backtest_cases
from auction_tycoon.strategy import Clue, Evidence, Limits
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import rank_clues_by_voi


def _item(row: int, col: int, w: int, h: int, grade: str | None, category: str | None, price: int | None = None) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, price is not None, True, price)


def _2205_settlement_items() -> list[dict]:
    # 来自实盘 2026-12-05 22:05 对局的 28 件结算明细（blind_box_value = 4,849,350，原始识别总额 4,018,350）。
    return [
        {'row': 0, 'col': 0, 'width': 1, 'height': 1, 'grade': 'A', 'category': '音像文件', 'price': 28000, 'confidence': 0.78, 'ambiguous': False},
        {'row': 0, 'col': 1, 'width': 3, 'height': 3, 'grade': 'C', 'category': '日用服饰', 'price': 400, 'confidence': 0.83, 'ambiguous': False},
        {'row': 0, 'col': 4, 'width': 2, 'height': 3, 'grade': 'B', 'category': '工业物资', 'price': 3000, 'confidence': 0.78, 'ambiguous': False},
        {'row': 0, 'col': 6, 'width': 3, 'height': 3, 'grade': 'S', 'category': '日用服饰', 'price': 120000, 'confidence': 0.75, 'ambiguous': False},
        {'row': 0, 'col': 9, 'width': 3, 'height': 3, 'grade': 'B', 'category': '日用服饰', 'price': 2250, 'confidence': 0.64, 'ambiguous': False},
        {'row': 1, 'col': 0, 'width': 1, 'height': 2, 'grade': 'S', 'category': '日用服饰', 'price': 105000, 'confidence': 0.71, 'ambiguous': False},
        {'row': 3, 'col': 0, 'width': 2, 'height': 2, 'grade': 'S', 'category': '珠宝饰品', 'price': 135000, 'confidence': 0.93, 'ambiguous': False},
        {'row': 3, 'col': 2, 'width': 2, 'height': 2, 'grade': 'A', 'category': '日用服饰', 'price': 25000, 'confidence': 0.65, 'ambiguous': False},
        {'row': 3, 'col': 4, 'width': 3, 'height': 2, 'grade': 'A', 'category': '工业物资', 'price': 85000, 'confidence': 0.63, 'ambiguous': True},
        {'row': 3, 'col': 7, 'width': 2, 'height': 2, 'grade': 'B', 'category': '战术装备', 'price': 17750, 'confidence': 0.90, 'ambiguous': False},
        {'row': 3, 'col': 9, 'width': 1, 'height': 1, 'grade': 'S', 'category': '珠宝饰品', 'price': 160000, 'confidence': 0.91, 'ambiguous': False},
        {'row': 3, 'col': 10, 'width': 2, 'height': 1, 'grade': 'S', 'category': '工业物资', 'price': 182000, 'confidence': 0.88, 'ambiguous': False},
        {'row': 4, 'col': 9, 'width': 3, 'height': 2, 'grade': 'A', 'category': '日用服饰', 'price': 20500, 'confidence': 0.88, 'ambiguous': False},
        {'row': 5, 'col': 0, 'width': 2, 'height': 2, 'grade': 'A', 'category': '战术装备', 'price': 156000, 'confidence': 0.88, 'ambiguous': False},
        {'row': 5, 'col': 2, 'width': 3, 'height': 2, 'grade': 'A', 'category': '日用服饰', 'price': 33500, 'confidence': 0.65, 'ambiguous': False},
        {'row': 5, 'col': 5, 'width': 2, 'height': 1, 'grade': 'B', 'category': '珠宝饰品', 'price': 2200, 'confidence': 1.00, 'ambiguous': False},
        {'row': 5, 'col': 7, 'width': 2, 'height': 2, 'grade': 'S', 'category': '战术装备', 'price': 155000, 'confidence': 0.93, 'ambiguous': True},
        {'row': 6, 'col': 5, 'width': 2, 'height': 3, 'grade': 'A', 'category': '战术装备', 'price': 156000, 'confidence': 0.88, 'ambiguous': False},
        {'row': 6, 'col': 9, 'width': 3, 'height': 2, 'grade': 'A', 'category': '日用服饰', 'price': 20500, 'confidence': 0.89, 'ambiguous': False},
        {'row': 7, 'col': 0, 'width': 2, 'height': 2, 'grade': 'S', 'category': '日用服饰', 'price': 70000, 'confidence': 0.35, 'ambiguous': True},
        {'row': 7, 'col': 2, 'width': 2, 'height': 1, 'grade': 'A', 'category': '工业物资', 'price': 480000, 'confidence': 0.96, 'ambiguous': False},
        {'row': 7, 'col': 4, 'width': 1, 'height': 2, 'grade': 'A', 'category': '珠宝饰品', 'price': 39000, 'confidence': 1.00, 'ambiguous': True},
        {'row': 7, 'col': 7, 'width': 2, 'height': 2, 'grade': 'S', 'category': '音像文件', 'price': 1300000, 'confidence': 0.68, 'ambiguous': True},
        {'row': 8, 'col': 2, 'width': 2, 'height': 1, 'grade': 'B', 'category': '珠宝饰品', 'price': 1750, 'confidence': 0.80, 'ambiguous': False},
        {'row': 8, 'col': 9, 'width': 2, 'height': 1, 'grade': 'A', 'category': '日用服饰', 'price': 20500, 'confidence': 0.62, 'ambiguous': True},
        {'row': 8, 'col': 11, 'width': 1, 'height': 1, 'grade': 'S', 'category': '收藏纪念', 'price': 60000, 'confidence': 0.93, 'ambiguous': False},
        {'row': 9, 'col': 0, 'width': 1, 'height': 1, 'grade': 'A', 'category': '工业物资', 'price': 320000, 'confidence': 0.81, 'ambiguous': False},
        {'row': 9, 'col': 1, 'width': 1, 'height': 1, 'grade': 'A', 'category': '工业物资', 'price': 320000, 'confidence': 0.95, 'ambiguous': False},
    ]


class Test2205ReplayAndReconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.raw_items = _2205_settlement_items()

    def test_r2_whole_count_28_estimates_unseen_without_crash(self) -> None:
        r2_board = tuple(
            _item(r['row'], r['col'], r['width'], r['height'], r['grade'], r['category'])
            for r in self.raw_items[:10]
        )
        bv_no_count = estimate_board(r2_board, (), self.catalog)
        bv_count28 = estimate_board(r2_board, (Fact('all', '', 'count', 28),), self.catalog)
        bv_both = estimate_board(
            r2_board, (Fact('all', '', 'count', 28), Fact('all', '', 'cells', 110)), self.catalog,
        )
        # 22:05 复盘核心修复：得知总件数 28 后，未见格补估不得骤降为 0，整盒预测不得暴跌。
        self.assertGreater(bv_count28.unseen_cell_value_median, 1_500_000)
        self.assertGreater(bv_count28.prediction, 3_500_000)
        self.assertLess(abs(bv_count28.prediction - bv_no_count.prediction), 1_200_000)
        self.assertGreater(bv_both.unseen_cell_value_median, 1_500_000)

        # 终盘 27/28 件 + 音像均价 889,000，整盒预测贴近真实值 4,849,350（历史崩塌仅 2,934,450）。
        final_board = tuple(
            _item(r['row'], r['col'], r['width'], r['height'], r['grade'], r['category'])
            for r in self.raw_items[:27]
        )
        final_facts = (
            Fact('all', '', 'count', 28),
            Fact('category', '音像文件', 'per_item', 889_000),
            Fact('category', '音像文件', 'complete', 1),
        )
        bv_final = estimate_board(final_board, final_facts, self.catalog)
        self.assertGreaterEqual(bv_final.prediction, 4_400_000)
        self.assertLessEqual(bv_final.prediction, 5_300_000)

    def test_board_conditioned_fact_validation_and_x1000_arbitration(self) -> None:
        audio_board = (
            _item(0, 0, 1, 1, 'A', '音像文件'),
            _item(7, 7, 2, 2, 'S', '音像文件'),
        )
        bad = Fact('category', '音像文件', 'per_item', 889)
        good = Fact('category', '音像文件', 'per_item', 889_000)
        self.assertIsNotNone(validate_fact(bad, self.catalog, audio_board))
        self.assertIsNone(validate_fact(good, self.catalog, audio_board))

        # 同帧同时出现 889 与 889.000 时，read_fact_details 优先千位分组读数。
        words = [
            Text('音像文件类藏品的平均单件价值为889', 1500, 320),
            Text('音像文件类藏品的平均单件价值为889.000', 1500, 390),
        ]
        details = read_fact_details(words)
        self.assertEqual([d.fact for d in details], [good])

        # 即便 889 曾在 S 级尚未确认时领先投票，一旦出现 889.000 或 S 级上盘，应立即完成千位仲裁与淘汰。
        app = AuctionApp.__new__(AuctionApp)
        app.limits = Limits()
        app.fact_history = {}
        app.fact_grouped = {}
        app.fact_raw_texts = {}
        app.board = ()
        app.known_facts = ()
        app.board_value = None
        app.scenario_dist = None
        app.candidate_average = None
        app.last_report = None
        app.catalog = self.catalog
        app.recorder = MatchRecorder(Limits())
        app.report = lambda *a, **kw: None

        # 1) S 级未上盘时的历史 889 投票，遇到 889.000 自动千位合并；2) 直接在有音像盘面下拦截 889。
        app.collect_evidence(Evidence(), {ParsedFact(bad, False, '889')}, ())
        app.collect_evidence(Evidence(), {ParsedFact(bad, False, '889')}, ())
        app.collect_evidence(Evidence(), {ParsedFact(good, True, '889.000')}, audio_board)
        self.assertIn(good, app.known_facts)
        self.assertNotIn(bad, app.known_facts)
        self.assertTrue(any(a['kind'] == 'x1000_conflict' for a in app.recorder.fact_anomalies))

        app.collect_evidence(Evidence(), {ParsedFact(bad, False, '889')}, audio_board)
        self.assertTrue(any(a['kind'] == 'rejected' for a in app.recorder.fact_anomalies))

    def test_clue_fallback_cap_new_voi_models_and_three_card_wait(self) -> None:
        r4_board = tuple(
            _item(r['row'], r['col'], r['width'], r['height'], r['grade'] if r['row'] < 7 else None, r['category'])
            for r in self.raw_items[:18]
        )
        r4_facts = (
            Fact('all', '', 'count', 28),
            Fact('category', '音像文件', 'per_item', 889_000),
            Fact('category', '日用服饰', 'complete', 1),
            Fact('category', '战术装备', 'complete', 1),
        )
        dist = simulate_board_scenarios(r4_board, r4_facts, self.catalog)
        bv = summarize_distribution(dist)

        # 随机1件最高品质藏品的价值为 不得误走 highest_grade；占格最多价值、随机选2品类均已建模。
        clues = (
            Clue(0, '随机1件最高品质藏品的价值为', 5_000, (100, 100)),
            Clue(1, '随机1件占格最多藏品的价值为', 3_000, (101, 100)),
            Clue(2, '随机选择2种品类，显示所选品类全部藏品的品质', 4_000, (102, 100)),
        )
        evals = rank_clues_by_voi(clues, dist, r4_board, r4_facts, self.catalog)
        self.assertEqual(evals[0].kind, 'highest_grade_value')
        self.assertEqual(evals[1].kind, 'max_cells_value')
        self.assertEqual(evals[2].kind, 'select_2_cat_grades')
        self.assertGreater(evals[2].voi, 0)

        # 低覆盖尚未定型时，随机选2品类品质仍具较高信息价值（VOI > 4,000）。
        early_board = r4_board[:4]
        early_dist = simulate_board_scenarios(early_board, (), self.catalog)
        early_eval = rank_clues_by_voi((clues[2],), early_dist, early_board, (), self.catalog)
        self.assertGreater(early_eval[2].voi, 4_000)

        # VOI 不可建模的线索受保守兜底限价保护：min(10,000, budget // 10)。
        unknown_clue = Clue(0, '随机揭示2件同品类藏品的价值差', 15_000, (100, 100))
        plan = select_clue_plan((unknown_clue,), (unknown_clue,), bv.cells, r4_board, r4_facts, bv, dist, self.catalog, 90_000, 100_000)
        expected_cap = min(SINGLE_ATTRIBUTE_LIMIT, 100_000 // 10)
        self.assertEqual(plan.price_limits[unknown_clue.text], expected_cap)
        self.assertIn('VOI 不可建模，按兜底限价', plan.assessments[unknown_clue.text][1])
        self.assertIsNone(plan.chosen)

        # 竞拍阶段刚进场若只有第 1 张可点、第 2/3 张仍 disabled/unreadable，应短暂等待三张卡就绪。
        app = AuctionApp.__new__(AuctionApp)
        app.limits = Limits(auto_actions=True, clue_budget=100_000)
        app.previous = None
        app.last_phase = 'clue'
        app.last_round_no = 1
        app.clue_slot = None
        app.clue_title = None
        app.clue_offer = 0
        app.clue_reserved = 0
        app.base_spend = 0
        app.bought = False
        app.purchase_confirmed = False
        app.pending_purchase = None
        app.unconfirmed_clue_offer = None
        app.rejected_clue_price = 0
        app.clue_wait_started = None
        app.board = ()
        app.known_facts = ()
        app.board_value = bv
        app.scenario_dist = dist
        app.catalog = self.catalog
        app.last_clue_options = None
        app.pending_clue_options = None
        app.recorder = MatchRecorder(app.limits)
        clicks = []
        app.click = lambda pt, ts: clicks.append(pt) or True
        app.report = lambda *a, **kw: None

        cards = (
            ClueCard(0, '随机1件占格最多藏品的价值为', 3_000, None, 'available'),
            ClueCard(1, '随机显示1件藏品的轮廓', 1_000, None, 'disabled'),
            ClueCard(2, '随机显示6件藏品的品质', 6_000, None, 'disabled'),
        )
        only_one = Clue(0, '随机1件占格最多藏品的价值为', 3_000, (100, 100))
        v1 = View('clue', Evidence(), round_no=1, seconds=20, spend=0, balance=10_000_000,
                  clues=(only_one,), clue_cards=cards)
        res = app.handle_clue(v1, v1, 1.0)
        self.assertFalse(res)
        self.assertEqual(clicks, [])
        self.assertIsNotNone(app.clue_wait_started)

    def test_settlement_reconciliation_and_dirty_crop_guard(self) -> None:
        items = tuple(
            SettlementItem(
                r['row'], r['col'], r['width'], r['height'], r['grade'],
                r['category'], r['price'], r['confidence'], r['ambiguous'],
            )
            for r in self.raw_items
        )
        raw_summary = SettlementSummary(
            outcome='lost',
            blind_box_value=4_849_350,
            winner_spend=4_748_000,
            winner_profit=101_350,
            own_pnl=-131_000,
            rival_pnls=(101_350, -106_000),
            items=items,
            total_cells=110,
            grade_counts=(),
            ready=True,
        )
        rec = reconcile_settlement(raw_summary, self.catalog, (Fact('category', '音像文件', 'per_item', 889_000),))
        self.assertTrue(rec.reconciled)
        self.assertEqual(rec.residual, 0)
        self.assertEqual(sum(i.price or 0 for i in rec.items), 4_849_350)
        fixed_map = {(i.row, i.col): (i.category, i.price) for i in rec.items}
        self.assertEqual(fixed_map[(7, 4)], ('工业物资', 420_000))
        self.assertEqual(fixed_map[(7, 7)], ('音像文件', 1_750_000))

        # 无法对账一致时标记 unreconciled，且不向 crops/ 写入任何裁图。
        broken = SettlementSummary(
            outcome='lost', blind_box_value=9_999_999, winner_spend=4_748_000, winner_profit=101_350,
            own_pnl=-131_000, rival_pnls=(), items=items, total_cells=110, grade_counts=(), ready=True,
        )
        unrec = reconcile_settlement(broken, self.catalog)
        self.assertFalse(unrec.reconciled)
        self.assertNotEqual(unrec.residual, 0)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            fake_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ds_path = save_settlement_sample(data_dir, '20261205_999999', fake_img, unrec)
            self.assertFalse((data_dir / 'crops').exists())
            row = json.loads(ds_path.read_text(encoding='utf-8').splitlines()[0])
            self.assertFalse(row['reconciled'])
            self.assertEqual(row['residual'], unrec.residual)

            # 对已有 dataset.jsonl 与误标记 crops 进行离线重对账和清洗。
            stale_dir = data_dir / 'crops' / 'S_音像文件_2x2_1300000'
            stale_dir.mkdir(parents=True)
            stale_file = stale_dir / '20261205_220508_r7c7.png'
            stale_file.write_bytes(b'stale')
            save_settlement_sample(data_dir, '20261205_220508', fake_img, rec)
            stats = reconcile_dataset_file(data_dir, self.catalog)
            self.assertEqual(stats, {'total': 2, 'reconciled': 1, 'unreconciled': 1})
            self.assertFalse(stale_file.exists())

    def test_compare_strategies_sample_gate_and_match_review_report(self) -> None:
        cases = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')
        comp = compare_strategies(cases, self.catalog)
        self.assertEqual(comp['baseline'].unsafe_count, 0)
        self.assertFalse(comp['ev_live_ready'])
        self.assertEqual(comp['rival_fit']['reconciled_live_count'], 0)

        # 验证复盘摘要覆盖估值跃迁、VOI vs 实付、OCR 异常和终拍对比五个模块。
        rec = MatchRecorder(Limits(auto_actions=True))
        rec.record_fact_anomaly('rejected', Fact('category', '音像文件', 'per_item', 889), '889', '低于盘面下界')
        rec.rival_bids.extend([
            {'at': '22:09:31.087', 'seconds': 27, 'amount': 3_100_000},
            {'at': '22:09:41.352', 'seconds': 17, 'amount': 4_600_000},
        ])
        md = render_match_review(rec._build_payload())
        for heading in ('结算总览', '盘面估值跃迁', '线索购买与竞拍回报', 'OCR 线索异常与冲突仲裁', '终拍轨迹与事后最优对照'):
            self.assertIn(heading, md)
        self.assertIn('音像文件', md)


if __name__ == '__main__':
    unittest.main()
