import json
import logging
from pathlib import Path
import sys
import tempfile
from time import monotonic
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
    od_log.log = logging.getLogger('test_auction_tycoon_1210')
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

from auction_tycoon.app import AuctionApp, HighestOutlineOffer, PendingPurchase
from auction_tycoon.board import BoardItem
from auction_tycoon.config import AuctionConfig, Limits
from auction_tycoon.facts import Fact
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import Clue, ClueCard, View
from auction_tycoon.simulator import _parse_board, compare_strategies, load_backtest_cases, load_recorded_matches
from auction_tycoon.strategy import Evidence
from auction_tycoon.valuation import load_catalog, possible_highest_grades, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import evaluate_clue_voi
from tools.data_paths import configured_data_path


def _make_app(catalog, tmpdir: Path, *, budget: int = 100_000) -> tuple[AuctionApp, list[tuple[int, int]]]:
    class DummyCtx:
        @staticmethod
        def get_plugin_data_dir(app_id: str) -> Path:
            return tmpdir

    app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
    app.handle_init()
    app.catalog = catalog
    app.limits = Limits(auto_actions=True, clue_budget=budget)
    app.recorder = MatchRecorder(app.limits)
    app.base_spend = 0
    clicks: list[tuple[int, int]] = []
    app.click = lambda pt, ts: clicks.append(pt) or True
    return app, clicks


class Test1210E1ToE5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_e1_bind_highest_outline_lagged_spend_refinement_and_fee_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, clicks = _make_app(self.catalog, Path(tmp))
            app.last_round_no = 2
            base_board = (
                BoardItem(3, 3, 1, 1, 1, 'Z', '日用服饰', ((3, 3),), True, False),
                BoardItem(9, 7, 2, 1, 2, 'Z', '日用服饰', ((9, 7), (9, 8)), True, False),
            )
            outline_item_raw = BoardItem(
                4, 6, 3, 4, 12, None, None,
                tuple((r, c) for r in range(4, 8) for c in range(6, 9)), True, False,
            )
            outline_item_refined = BoardItem(
                4, 6, 3, 4, 12, 'Z', '音像文件',
                tuple((r, c) for r in range(4, 8) for c in range(6, 9)), True, True,
            )
            board_frame1 = base_board + (outline_item_raw,)
            board_frame2 = base_board + (outline_item_refined,)

            t0 = monotonic()
            app.highest_outline_offer = HighestOutlineOffer(
                'buy', 2, 6_000, 24_000, base_board, t0, 2, kind='highest_quality',
            )
            app.bought = True
            app.purchase_confirmed = True
            app.pending_purchase = PendingPurchase('随机显示1件最高品质藏品的轮廓', 6_000, 24_000, t0, round_no=2)

            # Frame 1 (+0.85s): view.spend still lags at 24,000 while card receipt + new 3x4 contour appeared
            buy_lagged = View(
                'buy', Evidence(), round_no=2, seconds=18, spend=24_000, purchases=1,
                continue_button=(900, 900),
                clue_cards=(ClueCard(2, '随机显示1件最高品质藏品的轮廓', None, None, 'purchased'),),
            )
            first = app.bind_highest_outline(buy_lagged, board_frame1, t0 + 0.85)
            self.assertEqual(len(first), 3)
            self.assertIsNotNone(app.highest_outline_offer)
            self.assertIsNotNone(app.highest_outline_offer.paid_at)
            # 2-frame debounce hold protects Continue even > 1.8s after click while new_item is awaiting 2nd frame
            app.maybe_continue(buy_lagged, buy_lagged, t0 + 2.0)
            self.assertEqual(clicks, [])

            # Frame 2: spend still lagged at 24,000 AND item gained grade/category/revealed -> binds on visible_cells match!
            second = app.bind_highest_outline(buy_lagged, board_frame2, t0 + 1.15)
            self.assertIsNone(app.highest_outline_offer)
            hq_item = next(i for i in second if (i.row, i.col) == (4, 6))
            self.assertTrue(hq_item.highest_quality)
            self.assertEqual(len(app.recorder.highest_bindings), 1)
            self.assertEqual(app.recorder.highest_bindings[0]['kind'], 'highest_quality')

            # Once bound & offer cleared, maybe_continue proceeds immediately
            app.maybe_continue(buy_lagged, buy_lagged, t0 + 1.2)
            self.assertEqual(clicks, [(900, 900)])

            # Purchase fee fallback records buy settlement when spend lags past 2.5s / into final
            final_lagged = View('final', Evidence(), round_no=2, seconds=28, spend=24_000)
            app.report_purchase_fee(final_lagged, buy_lagged, t0 + 2.7)
            self.assertIsNone(app.pending_purchase)
            self.assertEqual(len(app.recorder.clue_settlements), 1)
            cs = app.recorder.clue_settlements[0]
            self.assertEqual((cs['kind'], cs['round_no'], cs['offer'], cs['charged']), ('buy', 2, 6_000, None))
            self.assertEqual(cs['outcome'], 'won')

            # Clue-phase transient spend count-up (27,539) must not abort offer before following_buy settles
            app.highest_outline_offer = HighestOutlineOffer(
                'clue', 2, 42_000, 12_000, base_board, t0, 2, kind='highest_value',
            )
            clue_countup = View('clue', Evidence(), round_no=2, seconds=1, spend=27_539)
            app.bind_highest_outline(clue_countup, base_board, t0 + 20.0)
            self.assertIsNotNone(app.highest_outline_offer)
            next_buy_1 = View('buy', Evidence(), round_no=3, seconds=25, spend=54_000)
            app.bind_highest_outline(next_buy_1, board_frame1, t0 + 25.0)
            self.assertIsNotNone(app.highest_outline_offer)
            bound_clue = app.bind_highest_outline(next_buy_1, board_frame1, t0 + 25.3)
            self.assertIsNone(app.highest_outline_offer)
            self.assertTrue(any(i.highest_value for i in bound_clue))

    def test_e2_top_grade_3z_closure_and_nonlinear_z_cells_sampling(self) -> None:
        p0738 = configured_data_path('matches', '20261207_073810.json')
        if p0738 is not None and p0738.is_file():
            snap = json.loads(p0738.read_text(encoding='utf-8'))['final_snapshots'][0]
            board_raw = _parse_board(snap['board'])
            facts = tuple(Fact(**f) for f in snap['facts'])
        else:
            board_raw = (
                BoardItem(3, 3, 1, 1, 1, 'Z', '日用服饰', ((3, 3),), True, False),
                BoardItem(9, 7, 2, 1, 2, 'Z', '日用服饰', ((9, 7), (9, 8)), True, False),
                BoardItem(4, 6, 3, 4, 12, None, None, tuple((r, c) for r in range(4, 8) for c in range(6, 9)), True, False),
            )
            facts = (
                Fact('category', '工业物资', 'complete', 1),
                Fact('category', '日用服饰', 'complete', 1),
                Fact('grade', 'Z', 'cells', 15),
            )

        # R1 before (4,6) appeared: Z=15 cells with 3 cells visible -> 12 unseen cells non-linearly sampled
        board_r1 = tuple(it for it in board_raw if not (it.row == 4 and it.col == 6))
        dist_r1 = simulate_board_scenarios(board_r1, facts, self.catalog)
        self.assertGreater(float(np.std(dist_r1.accounted_value)), 400_000.0)
        self.assertLess(float(np.mean(dist_r1.accounted_value)), 3_200_000.0)
        self.assertLessEqual(float(np.quantile(dist_r1.accounted_value, 0.25)), 1_800_000.0)

        # R2 with (4,6) bound as highest_quality=True: closes 1 + 2 + 12 = 15 cells, 3 Zs, hidden Z = 0
        board_hq = tuple(
            BoardItem(**{**vars(it), 'highest_quality': (it.row == 4 and it.col == 6)})
            for it in board_raw
        )
        self.assertEqual(possible_highest_grades(board_hq, facts), ('Z',))
        dist_hq = simulate_board_scenarios(board_hq, facts, self.catalog)
        bv_hq = summarize_distribution(dist_hq)
        self.assertIn(('Z', 15), bv_hq.grade_cells)
        self.assertAlmostEqual(float(dist_hq.accounted_cells.mean()), 0.0, places=3)
        self.assertEqual(float(dist_hq.accounted_value.max()), 0.0)
        self.assertEqual(bv_hq.premium_joint_range, (3_100_000, 4_100_000))
        self.assertEqual(evaluate_clue_voi('所有z级藏品的总数量为?件', 6_000, dist_hq, board_hq, facts, self.catalog, round_no=2).voi, 0)

    def test_e3_immediate_reserve_release_and_switch_on_overbid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, clicks = _make_app(self.catalog, Path(tmp), budget=100_000)
            app.last_phase = 'clue'
            app.last_round_no = 1
            app.board = (
                BoardItem(0, 0, 2, 2, 4, 'A', '日用服饰', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
                BoardItem(2, 0, 2, 2, 4, 'A', '工业物资', ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
                BoardItem(4, 0, 1, 2, 2, 'S', '收藏纪念', ((4, 0), (5, 0)), True, False),
                BoardItem(6, 0, 1, 1, 1, 'Z', '日用服饰', ((6, 0),), True, False),
            )
            app.scenario_dist = simulate_board_scenarios(app.board, (), self.catalog)
            app.board_value = summarize_distribution(app.scenario_dist)
            # Active offer 60,000 on slot 1 (+6,000 spent in buy 1 -> clue_reserved = 66,000, remaining = 34,000)
            app.clue_slot = 1
            app.clue_title = '随机显示5件藏品的品质和轮廓'
            app.clue_offer = 60_000
            app.clue_reserved = 66_000
            app.clue_bid_spend = 6_000
            app.unconfirmed_clue_offer = None

            c0 = Clue(0, '随机显示1件藏品的品类', 1_000, (100, 100))
            c1_over = Clue(1, '随机显示5件藏品的品质和轮廓', 120_000, (200, 100), highest=114_000)
            c2 = Clue(2, '随机选择2种品类，显示所选品类全部藏品的品质', 16_000, (300, 100), highest=12_000)
            cards = (
                ClueCard(0, c0.text, c0.price, c0.highest, 'available'),
                ClueCard(1, c1_over.text, c1_over.price, c1_over.highest, 'available'),
                ClueCard(2, c2.text, c2.price, c2.highest, 'available'),
            )
            v1 = View('clue', Evidence(), round_no=1, seconds=12, spend=6_000, balance=12_600_000,
                      clues=(c0, c1_over, c2), clue_cards=cards)
            v2 = View('clue', Evidence(), round_no=1, seconds=11, spend=6_000, balance=12_600_000,
                      clues=(c0, c1_over, c2), clue_cards=cards)

            app.handle_clue(v2, v1, monotonic())
            # Old 60,000 offer immediately released, abandoned record logged, and switched to slot 2 (16,000) in same frame
            self.assertEqual(clicks, [(300, 100)])
            self.assertEqual(app.clue_slot, 2)
            self.assertEqual(app.clue_offer, 16_000)
            self.assertEqual(app.clue_reserved, 22_000)
            self.assertEqual(app.clue_bid_spend, 6_000)
            self.assertEqual(len(app.recorder.clue_settlements), 1)
            self.assertEqual((app.recorder.clue_settlements[0]['offer'], app.recorder.clue_settlements[0]['released']),
                             (60_000, 60_000))

    def test_disabled_clue_releases_reserve_after_confirmed_overbid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, clicks = _make_app(self.catalog, Path(tmp))
            title = '随机显示5件藏品的品质和轮廓'
            app.clue_slot = 1
            app.clue_title = title
            app.clue_offer = 60_000
            app.clue_reserved = 66_000
            app.clue_bid_spend = 6_000

            # 两帧都确认对手已超价，旧卡变灰，因此它只出现在 clue_cards 中。
            cards = (ClueCard(1, title, 120_000, 114_000, 'disabled'),)
            previous = View('clue', Evidence(), round_no=2, seconds=12, spend=6_000,
                            balance=200_000, clue_cards=cards)
            current = View('clue', Evidence(), round_no=2, seconds=11, spend=6_000,
                           balance=200_000, clue_cards=cards)

            self.assertFalse(app.handle_clue(current, previous, monotonic()))
            self.assertIsNone(app.clue_slot)
            self.assertEqual(app.clue_offer, 0)
            self.assertEqual(app.clue_reserved, 6_000)
            self.assertEqual(clicks, [])
            self.assertEqual(len(app.recorder.clue_settlements), 1)
            self.assertEqual(app.recorder.clue_settlements[0]['released'], 60_000)

    def test_e4_highest_grade_value_guard_when_top_grade_exact_priced(self) -> None:
        # Case 1: Bound highest_quality + icon exact price -> VOI = 0
        board_hq = (
            BoardItem(2, 10, 1, 1, 1, 'Z', '日用服饰', ((2, 10),), True, True, 1_150_000, highest_quality=True),
        )
        dist_hq = simulate_board_scenarios(board_hq, (), self.catalog)
        ev_hq = evaluate_clue_voi('随机1件最高品质藏品的价值为', 6_000, dist_hq, board_hq, (), self.catalog, round_no=4)
        self.assertEqual((ev_hq.kind, ev_hq.voi), ('highest_grade_value_known', 0))

        # Case 2: Unbound Z exact-priced + board physically packed (no unseen Z room, no ungraded Z candidate) -> VOI = 0
        packed_board = (
            BoardItem(0, 0, 1, 1, 1, 'Z', '日用服饰', ((0, 0),), True, True, 1_150_000, highest_quality=False),
            BoardItem(0, 1, 1, 11, 11, 'A', '日用服饰', tuple((0, c) for c in range(1, 12)), True, False),
            *(
                BoardItem(r, 0, 12, 1, 12, 'A', '工业物资', tuple((r, c) for c in range(12)), True, False)
                for r in range(1, 10)
            ),
        )
        dist_packed = simulate_board_scenarios(packed_board, (), self.catalog)
        self.assertEqual(float(dist_packed.unseen_z_count.sum()), 0.0)
        ev_packed = evaluate_clue_voi('随机1件最高品质藏品的价值为', 6_000, dist_packed, packed_board, (), self.catalog, round_no=4)
        self.assertEqual((ev_packed.kind, ev_packed.voi), ('highest_grade_value_known', 0))

        # Negative control: Z count=2 while only 1 exact-priced unbound Z is seen -> still positive VOI
        board_one_z = (
            BoardItem(0, 0, 1, 1, 1, 'Z', '日用服饰', ((0, 0),), True, True, 1_150_000, highest_quality=False),
            BoardItem(2, 0, 2, 2, 4, 'A', '日用服饰', ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
        )
        facts_z2 = (Fact('grade', 'Z', 'count', 2),)
        dist_z2 = simulate_board_scenarios(board_one_z, facts_z2, self.catalog)
        ev_z2 = evaluate_clue_voi('随机1件最高品质藏品的价值为', 6_000, dist_z2, board_one_z, facts_z2, self.catalog, round_no=2)
        self.assertGreater(ev_z2.voi, 0)

    def test_e5_backtest_parity(self) -> None:
        arch_cases = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')
        comp_arch = compare_strategies(arch_cases, self.catalog)
        self.assertEqual(comp_arch['ev_optimal'].unsafe_count, 0)

        m_dir = configured_data_path('matches')
        if m_dir is not None and m_dir.is_dir():
            live_cases = load_recorded_matches(m_dir)
            comp_live = compare_strategies(live_cases, self.catalog)
            self.assertEqual(comp_live['ev_optimal'].unsafe_count, 0)


if __name__ == '__main__':
    unittest.main()
