import json
import logging
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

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
    od_log.log = logging.getLogger('test_auction_tycoon_126')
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

from auction_tycoon.app import AuctionApp, PendingBid
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.config import AuctionConfig
from auction_tycoon.facts import Fact, clue_scope, parse_fact_detail
from auction_tycoon.screen import ClueCard, Evidence, View
from auction_tycoon.strategy import Clue, STARTING_BID
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios
from auction_tycoon.voi import VoiEvaluation, build_voi_context, evaluate_clue_voi


def _item(row: int, col: int, w: int, h: int, grade: str | None, category: str | None,
          *, confirmed: bool = True, price: int | None = None) -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, len(cells), grade, category, cells, confirmed, price is not None, price)


def _make_app(data_dir: Path):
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
    return app


class Test126A1ToA6(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_a1_grade_z_and_s_outline_guard_with_unseen_items(self) -> None:
        # 17:16:07 R2 clue style: Z count=2, only 1 Z (1x2) confirmed on board, second Z still unseen
        board = (
            _item(0, 0, 1, 1, 'A', '日用服饰'),
            _item(0, 1, 1, 1, 'A', '战术装备'),
            _item(0, 2, 3, 3, None, None),
            _item(0, 5, 1, 2, 'S', '日用服饰'),
            _item(2, 9, 3, 3, 'B', '日用服饰'),
            _item(3, 1, 3, 2, 'C', '音像文件'),
            _item(5, 8, 3, 2, 'A', '日用服饰'),
            _item(3, 8, 1, 2, 'Z', '音像文件'),
        )
        facts = (Fact('grade', 'Z', 'count', 2), Fact('size', '4', 'per_item', 23_750))
        dist = simulate_board_scenarios(board, facts, self.catalog)
        bv = estimate_board(board, facts, self.catalog)

        ev_z = evaluate_clue_voi('显示所有z级藏品的轮廓', 4_000, dist, board, facts, self.catalog, round_no=2)
        self.assertEqual(ev_z.kind, 'grade_Z_outline')
        self.assertGreater(ev_z.voi, 15_000)

        clues = (
            Clue(0, '随机显示2件藏品的轮廓、品质和品类', 4_000, (100, 100)),
            Clue(1, '显示所有z级藏品的轮廓', 4_000, (101, 100)),
            Clue(2, '随机显示1件藏品的完整信息', 3_000, (102, 100)),
        )
        plan = select_clue_plan(
            clues, clues, bv.cells, board, facts, bv, dist, self.catalog,
            remaining=94_000, clue_budget=100_000, round_no=2, phase='clue',
        )
        self.assertEqual(plan.chosen, clues[1])

        # Similarly S count=3 with only 2 confirmed on board must NOT mark S outline as known
        s_board = (
            _item(0, 0, 2, 2, 'S', '收藏纪念'),
            _item(2, 0, 2, 2, 'S', '日用服饰'),
            _item(4, 0, 2, 2, 'A', '工业物资'),
        )
        s_facts = (Fact('grade', 'S', 'count', 3),)
        s_dist = simulate_board_scenarios(s_board, s_facts, self.catalog)
        ev_s = evaluate_clue_voi('显示所有s级藏品的轮廓', 4_000, s_dist, s_board, s_facts, self.catalog, round_no=2)
        self.assertNotEqual(ev_s.kind, 'grade_S_outline_known')

        # Negative guard: when all Z items matching Z count=2 are on board and outline_confirmed, VOI == 0
        done_z_board = board + (_item(4, 5, 1, 1, 'Z', None),)
        done_dist = simulate_board_scenarios(done_z_board, facts, self.catalog)
        ev_z_done = evaluate_clue_voi('显示所有z级藏品的轮廓', 4_000, done_dist, done_z_board, facts, self.catalog, round_no=2)
        self.assertEqual(ev_z_done.kind, 'grade_Z_outline_known')
        self.assertEqual(ev_z_done.voi, 0)

    def test_a2_bare_per_item_separated_from_paired_across_scopes(self) -> None:
        # 1) Category scope (17:08:44 R2 / 17:16:07 R3): bare per_item must not outrank highest_shape or 5GC
        board_0z = (
            _item(0, 0, 3, 2, 'A', '日用服饰'),
            _item(0, 3, 2, 2, 'B', '日用服饰'),
            _item(2, 0, 2, 3, 'A', None),
            _item(2, 3, 3, 2, 'S', '日用服饰'),
            _item(5, 0, 3, 3, 'A', None),
            _item(5, 4, 2, 2, 'B', '战术装备'),
        )
        facts_r2 = (
            Fact('category', '珠宝饰品', 'complete', 1),
            Fact('category', '战术装备', 'complete', 1),
            Fact('grade', 'S', 'count', 10),
        )
        dist = simulate_board_scenarios(board_0z, facts_r2, self.catalog)
        ctx = build_voi_context(dist, self.catalog)
        ev_cat_bare = evaluate_clue_voi('收藏纪念类藏品的平均单件价值为', 6_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=2)
        ev_hi_shape = evaluate_clue_voi('随机显示1件最高品质藏品的轮廓', 6_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=2)
        self.assertGreater(ev_hi_shape.voi, ev_cat_bare.voi)

        ev_ind_bare = evaluate_clue_voi('工业物资藏品的平均单件价值为', 4_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=3)
        ev_5gc = evaluate_clue_voi('随机显示5件藏品的品质和品类', 5_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=3)
        self.assertGreater(ev_5gc.voi, ev_ind_bare.voi)

        # Paired category per_item (with count) preserves higher equivalent-total signal
        paired_cat_facts = facts_r2 + (Fact('category', '工业物资', 'count', 6),)
        dist_cp = simulate_board_scenarios(board_0z, paired_cat_facts, self.catalog)
        ev_ind_paired = evaluate_clue_voi('工业物资藏品的平均单件价值为', 4_000, dist_cp, board_0z, paired_cat_facts, self.catalog, round_no=3)
        self.assertGreaterEqual(ev_ind_paired.voi, ev_ind_bare.voi)

        # 2) Size scope on high-coverage board (170046 R4 style): bare size_1_per_item < paired size_1_per_item
        board_sz = (
            _item(0, 0, 3, 2, 'S', '收藏纪念'),
            _item(0, 3, 2, 2, 'S', '日用服饰'),
            _item(2, 0, 2, 3, 'S', None),
            _item(2, 3, 3, 2, 'S', '音像文件'),
            _item(0, 6, 3, 3, 'A', '日用服饰'),
            _item(3, 6, 3, 3, 'B', '日用服饰'),
            _item(6, 6, 3, 2, 'A', '工业物资'),
            _item(5, 0, 3, 2, 'A', '工业物资'),
            _item(5, 3, 2, 2, 'A', '日用服饰'),
            _item(7, 0, 1, 1, None, None),
            _item(7, 1, 1, 1, None, None),
            _item(7, 2, 1, 1, 'C', '日用服饰'),
            _item(8, 0, 3, 2, 'C', '工业物资'),
        )
        facts_sz = (Fact('grade', 'S', 'cells', 36), Fact('category', '珠宝饰品', 'complete', 1))
        dist_sz = simulate_board_scenarios(board_sz, facts_sz, self.catalog)
        ev_s1_bare = evaluate_clue_voi('所有占格恰好为1格的藏品,其平均单件价值为', 6_000, dist_sz, board_sz, facts_sz, self.catalog, round_no=4)
        ev_s1_total = evaluate_clue_voi('所有占格恰好为1格的藏品的总价值为', 6_000, dist_sz, board_sz, facts_sz, self.catalog, round_no=4)
        self.assertGreaterEqual(ev_s1_total.voi, ev_s1_bare.voi)
        paired_s1_facts = facts_sz + (Fact('size', '1', 'count', 6),)
        dist_s1p = simulate_board_scenarios(board_sz, paired_s1_facts, self.catalog)
        ev_s1_paired = evaluate_clue_voi('所有占格恰好为1格的藏品,其平均单件价值为', 6_000, dist_s1p, board_sz, paired_s1_facts, self.catalog, round_no=4)
        self.assertGreater(ev_s1_paired.voi, ev_s1_bare.voi)

        # 3) Grade scope (16:56:12 R4): bare grade A average is small and beaten by 5-item OGC
        ev_a_bare = evaluate_clue_voi('所有a级藏品的平均单件价值为', 4_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=4)
        ev_5ogc = evaluate_clue_voi('随机显示5件藏品的轮廓、品质和品类', 6_000, dist, board_0z, facts_r2, self.catalog, context=ctx, round_no=4)
        self.assertGreater(ev_5ogc.voi, ev_a_bare.voi)

    def test_a3_max_cells_reveal_select_k_cat_complete_and_ocr_tolerance(self) -> None:
        # 1) Max-cells item reveal (17:16 R4 style with unknown 3x3 max item)
        board = (
            _item(0, 2, 3, 3, None, None),
            _item(0, 5, 1, 2, 'S', '日用服饰'),
            _item(3, 1, 3, 2, 'C', '音像文件'),
            _item(5, 8, 3, 2, 'A', '日用服饰'),
        )
        facts = (Fact('grade', 'Z', 'count', 1),)
        dist = simulate_board_scenarios(board, facts, self.catalog)
        ev_max = evaluate_clue_voi('随机显示1件占格最多的藏品的完整信息', 4_000, dist, board, facts, self.catalog, round_no=4)
        self.assertEqual(ev_max.kind, 'max_cells_reveal_POGC')
        self.assertGreater(ev_max.voi, 10_000)

        # When largest collectible (12 cells or no unseen Z) has exact_price, returns VOI=0
        settled_board = (
            _item(0, 0, 3, 4, 'S', '收藏纪念', price=1_200_000),
            _item(3, 1, 3, 2, 'C', '音像文件', price=30_000),
        )
        settled_facts = (Fact('grade', 'Z', 'count', 0), Fact('all', '', 'max_cells', 12))
        settled_dist = simulate_board_scenarios(settled_board, settled_facts, self.catalog)
        ev_max_known = evaluate_clue_voi('随机显示1件占格最多的藏品的完整信息', 4_000, settled_dist, settled_board, settled_facts, self.catalog, round_no=4)
        self.assertEqual(ev_max_known.kind, 'max_cells_reveal_known')
        self.assertEqual(ev_max_known.voi, 0)

        # 2) select_k_cat complete & outline support
        ev_sel_complete = evaluate_clue_voi('随机选择1种品类,显示所选品类全部藏品的完整信息', 6_000, dist, board, facts, self.catalog, round_no=2)
        self.assertTrue(ev_sel_complete.supported)
        self.assertEqual(ev_sel_complete.kind, 'select_1_cat_complete')
        self.assertGreater(ev_sel_complete.voi, 6_000)

        ev_sel_outline = evaluate_clue_voi('随机选择2种品类,显示所选品类全部藏品的轮廓', 6_000, dist, board, facts, self.catalog, round_no=1)
        self.assertTrue(ev_sel_outline.supported)
        self.assertEqual(ev_sel_outline.kind, 'select_2_cat_outlines')

        # 3) OCR tolerance for missing '格' after '占'
        self.assertEqual(clue_scope('所有占恰好为1格的藏品的平均单件价值为?'), ('size', '1'))
        parsed = parse_fact_detail('所有占恰好为1格的藏品的平均单件价值为451,150')
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.fact, Fact('size', '1', 'per_item', 451_150))

    def test_a4_multi_attr_reveal_and_narrowed_pairing_bonus(self) -> None:
        # 1) 8 fixed reveal noises in context
        board_11 = (
            _item(0, 0, 2, 2, 'S', '收藏纪念'),
            _item(0, 2, 2, 2, 'A', '日用服饰'),
            _item(2, 0, 1, 2, 'B', '音像文件'),
            _item(2, 1, 1, 1, 'C', '工业物资'),
        )
        facts = (Fact('grade', 'A', 'count', 6),)
        dist = simulate_board_scenarios(board_11, facts, self.catalog)
        ctx = build_voi_context(dist, self.catalog)
        self.assertEqual(len(ctx.reveal_noises), 8)

        # Narrowed pairing option bonus on base_voi=0 S_cells (<=8,000) cannot crowd out 4OGC
        clues_1700 = (
            Clue(0, '所有s级藏品的总占格数为?格', 6_000, (100, 100)),
            Clue(1, '随机显示1件藏品的完整信息', 6_000, (101, 100)),
            Clue(2, '随机显示4件藏品的轮廓、品质和品类', 6_000, (102, 100)),
        )
        bv = estimate_board(board_11, facts, self.catalog)
        plan = select_clue_plan(
            clues_1700, clues_1700, bv.cells, board_11, facts, bv, dist, self.catalog,
            remaining=100_000, clue_budget=100_000, round_no=1, phase='buy',
        )
        self.assertLessEqual(plan.voi_evals[0].voi, 10_000)
        self.assertIn('配对期权 +8,000', plan.voi_evals[0].reason)
        self.assertEqual(plan.chosen, clues_1700[2])

        # 17:11:43 R1 buy: many outlines are useful, and the smaller two-item reveal remains informative.
        early_board = (
            _item(0, 0, 2, 2, 'A', '日用服饰', confirmed=True),
            _item(0, 2, 3, 2, 'B', None, confirmed=True),
            _item(2, 0, 2, 2, None, None, confirmed=True),
            _item(2, 2, 3, 2, None, None, confirmed=False),
            _item(4, 0, 2, 1, None, None, confirmed=False),
            _item(4, 2, 3, 1, None, None, confirmed=False),
            _item(5, 0, 2, 2, None, None, confirmed=False),
            _item(5, 2, 2, 1, None, None, confirmed=False),
        )
        dist_e = simulate_board_scenarios(early_board, (), self.catalog)
        ev_6oc = evaluate_clue_voi('随机显示6件藏品的轮廓和品类', 6_000, dist_e, early_board, (), self.catalog, round_no=1)
        ev_2og = evaluate_clue_voi('随机显示2件藏品的品质和轮廓', 6_000, dist_e, early_board, (), self.catalog, round_no=1)
        self.assertGreater(ev_6oc.voi, 6_000)
        self.assertGreater(ev_2og.voi, 0)
        self.assertGreater(ev_6oc.voi, ev_2og.voi)

    def test_a5_clue_phase_defensive_margin_and_r4_rational_cap(self) -> None:
        board = (
            _item(0, 0, 2, 2, 'S', '收藏纪念'),
            _item(0, 2, 2, 2, 'A', '日用服饰'),
            _item(2, 0, 3, 2, 'B', '工业物资'),
            _item(2, 3, 3, 2, 'C', '战术装备'),
        )
        facts = ()
        dist = simulate_board_scenarios(board, facts, self.catalog)
        bv = estimate_board(board, facts, self.catalog)
        clues = (Clue(0, '随机显示1件最高价值藏品的轮廓、品质和品类', 22_000, (100, 100)),)
        mocked = {0: VoiEvaluation(clues[0].text, 'highest_value', 20_000, -2_000, 'VOI 20,000，净值 -2,000', True)}

        with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=mocked):
            # R1 clue phase with visible=22 < 45 adds +min(6000, 20000//4) = +5000 defensive margin (limit 25,000)
            plan_clue = select_clue_plan(
                clues, clues, 22, board, facts, bv, dist, self.catalog,
                remaining=100_000, clue_budget=100_000, round_no=1, phase='clue',
            )
            self.assertEqual(plan_clue.price_limits[clues[0].text], 25_000)
            self.assertEqual(plan_clue.chosen, clues[0])

            # Same state in buy phase stays strictly at VOI (20,000)
            plan_buy = select_clue_plan(
                clues, clues, 22, board, facts, bv, dist, self.catalog,
                remaining=100_000, clue_budget=100_000, round_no=1, phase='buy',
            )
            self.assertEqual(plan_buy.price_limits[clues[0].text], 20_000)
            self.assertIsNone(plan_buy.chosen)

        # R4 clue phase modest box (p80 < 6M or visible>=65 and no unseen Z) caps limit at min(voi, 12_000)
        z_done_facts = (Fact('grade', 'Z', 'count', 0),)
        dist_noz = simulate_board_scenarios(board, z_done_facts, self.catalog)
        bv_modest = estimate_board(board, z_done_facts, self.catalog)
        mock_r4 = {0: VoiEvaluation(clues[0].text, 'highest_value', 20_976, 8_976, 'VOI 20,976，净值 +8,976', True)}
        clues_r4 = (Clue(0, '随机显示1件最高价值藏品的轮廓、品质和品类', 12_000, (100, 100)),)
        with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=mock_r4):
            plan_r4 = select_clue_plan(
                clues_r4, clues_r4, 68, board, z_done_facts, bv_modest, dist_noz, self.catalog,
                remaining=80_000, clue_budget=100_000, round_no=4, phase='clue',
            )
            self.assertEqual(plan_r4.price_limits[clues_r4[0].text], 12_000)

    def test_a6_eight_tuple_reasons_and_reconcile_records_deduction_bid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = _make_app(Path(tmp))
            app.board = (
                _item(0, 0, 2, 2, 'S', '收藏纪念'),
                _item(0, 2, 2, 2, 'A', '日用服饰'),
            )
            app.known_facts = (Fact('grade', 'Z', 'count', 1),)
            app.board_value = estimate_board(app.board, app.known_facts, app.catalog)
            app.scenario_dist = simulate_board_scenarios(app.board, app.known_facts, app.catalog)
            app.clue_cards_map = {}

            clues = (
                Clue(0, '所有s级藏品的总数量为?件', 6_000, (100, 100)),
                Clue(1, '随机显示2件藏品的轮廓、品质和品类', 6_000, (101, 100)),
                Clue(2, '随机显示1件藏品的品类', 6_000, (102, 100)),
            )
            cards = tuple(ClueCard(c.slot, c.text, c.price, None, 'available') for c in clues)
            view = View('clue', Evidence(), round_no=1, seconds=10, spend=0, balance=10_000_000, clues=clues, clue_cards=cards)

            tied_evals = {
                0: VoiEvaluation(clues[0].text, 'grade_S_count', 30_000, 24_000, 'VOI 30,000，净值 +24,000', True),
                1: VoiEvaluation(clues[1].text, 'reveal_2_OGC', 30_000, 24_000, 'VOI 30,000，净值 +24,000', True),
                2: VoiEvaluation(clues[2].text, 'reveal_1_C', 10_000, 4_000, 'VOI 10,000，净值 +4,000', True),
            }
            captured_reasons: dict[int, str] = {}
            orig_report = app.report_clue_options
            app.report_clue_options = lambda v, r: captured_reasons.update(r) or orig_report(v, r)
            with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=tied_evals), \
                 patch('auction_tycoon.app.click_card', return_value=False, create=True), \
                 patch.object(app, 'click', return_value=False):
                app.handle_clue(view, None, 1000.0)

            self.assertIn('确定性口径优先于随机揭示', captured_reasons[1])
            self.assertNotIn('报价较高', captured_reasons[1])

            # Deduction confirmed branch records accepted bid even when leaderboard hasn't refreshed yet
            ev = Evidence(board_low=5_000_000, board_prediction=7_000_000, board_bid_value=6_000_000, board_cells=80)
            prev_view = View('final', ev, round_no=4, seconds=6, spend=30_000, balance=20_000_000,
                             highest=4_600_000, starting=STARTING_BID, draft=5_100_000,
                             remaining=3, own_offer=3_600_000, leader_is_self=False)
            cur_view = View('final', ev, round_no=4, seconds=6, spend=30_000, balance=20_000_000,
                            highest=4_600_000, starting=STARTING_BID, draft=5_100_000,
                            remaining=3, own_offer=3_600_000, leader_is_self=False)
            app.final_remaining = 4
            app.pending_bid = PendingBid(amount=5_100_000, remaining=4, sent_at=999.5, own_before=3_600_000)
            ok = app.reconcile_final_bid(app.pending_bid, cur_view, prev_view, 1000.0)
            self.assertTrue(ok)
            self.assertEqual(app.final_remaining, 3)
            self.assertEqual([b['amount'] for b in app.recorder.our_bids if b['accepted']], [5_100_000])


if __name__ == '__main__':
    unittest.main()
