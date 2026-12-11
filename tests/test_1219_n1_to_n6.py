from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_1210_e1_to_e5 import _make_app
from test_129_d1_to_d5 import INDUSTRIAL_BOARD_070430

from auction_tycoon import app as app_module
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.hud import HudSnapshot
from auction_tycoon.item_priors import load_item_priors
from auction_tycoon.local_ai import LocalAiBundle, calibrated_display_prediction
from auction_tycoon.screen import FinalRoiAnchors, View
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Clue, Evidence
from auction_tycoon.valuation import load_catalog, remaining_density, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import VoiEvaluation, evaluate_clue_voi
from tools.train_local_ai import FORECAST_90_MATCH_TARGET


ROOT = Path(__file__).resolve().parents[1]
SELECTION = '随机选择1种品类显示该品类所有藏品的完整信息'
ALL_OUTLINES = '显示所有藏品的轮廓'


class Test1219N1ToN6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.fixtures = json.loads((ROOT / 'tests/fixtures/valuation_1219_replays.json').read_text(encoding='utf8'))

    def replay(self, case):
        fixture = self.fixtures[case]
        board, facts = _parse_board(fixture['board']), _parse_facts(fixture['facts'])
        return board, facts, simulate_board_scenarios(board, facts, self.catalog)

    def test_n1_081256_complete_reveals_no_longer_discard_most_states(self):
        board, facts, dist = self.replay('081256')
        self.assertEqual(dist.cells, 90)
        category = evaluate_clue_voi(SELECTION, 6_000, dist, board, facts, self.catalog, round_no=3)
        outline = evaluate_clue_voi('显示收藏纪念类藏品的轮廓', 6_000, dist, board, facts, self.catalog, round_no=3)
        four = evaluate_clue_voi('随机显示4件藏品的完整信息', 6_000, dist, board, facts, self.catalog, round_no=4)
        self.assertGreater(category.voi, max(2_465, outline.voi))
        self.assertGreater(four.voi, 1_393)
        whole = evaluate_clue_voi(ALL_OUTLINES, 6_000, dist, board, facts, self.catalog, round_no=4)
        self.assertGreater(whole.voi, max(6_000, outline.voi))

    def test_n1_category_outline_keeps_its_own_uncertainty(self):
        # The 083732 R2 board was not saved. Exercise its low-coverage failure mode with a saved fixture.
        board = tuple(BoardItem(r, c, w, h, w * h, grade, '工业物资',
                                tuple((y, x) for y in range(r, r + h) for x in range(c, c + w)), True, False)
                      for r, c, w, h, grade in INDUSTRIAL_BOARD_070430)
        dist = simulate_board_scenarios(board, (), self.catalog)
        single = evaluate_clue_voi('显示音像文件类藏品的轮廓', 6_000, dist, board, (), self.catalog, round_no=1)
        whole = evaluate_clue_voi(ALL_OUTLINES, 6_000, dist, board, (), self.catalog, round_no=1)
        self.assertLess(single.voi, 28_000)
        self.assertGreater(whole.voi, max(6_000, single.voi))
        board, facts, dist = self.replay('083732')
        result = evaluate_clue_voi('显示收藏纪念类藏品的轮廓', 6_000, dist, board, facts, self.catalog, round_no=4)
        self.assertLess(result.voi, 28_000)

    def test_n2_late_decisive_count_card_and_budget_guards(self):
        board, facts, dist = self.replay('081256')
        value = replace(summarize_distribution(dist), upper=7_093_320)
        card = Clue(0, '所有z级藏品的总数量为?件', 24_000, (100, 100), 18_000)

        def plan(*, round_no=4, remaining=79_000, board_value=value, distribution=dist,
                 kind='grade_Z_count', voi=23_114):
            with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value={
                0: VoiEvaluation(card.text, kind, voi, voi - card.price, '实盘记录 VOI'),
            }):
                return select_clue_plan((card,), (card,), 90, board, facts, board_value, distribution, self.catalog,
                                        remaining, 100_000, tracked_slot=0, reserved=12_000,
                                        phase='clue', round_no=round_no)

        for round_no in (3, 4):
            result = plan(round_no=round_no)
            self.assertEqual(result.chosen, card)
            self.assertEqual(result.price_limits[card.text], 28_892)
        no_z = replace(dist, absent_grades=dist.absent_grades | {'Z'}, unseen_z_count=np.zeros_like(dist.unseen_z_count))
        for overrides in ({'remaining': 38_999}, {'board_value': replace(value, upper=5_400_000)},
                          {'distribution': no_z}, {'voi': 14_999}, {'kind': 'reveal_4_POGC'}):
            with self.subTest(overrides=tuple(overrides)):
                result = plan(**overrides)
                self.assertNotEqual(result.chosen, card)
                self.assertLess(result.price_limits[card.text], card.price)

    def test_n3_residual_softens_low_coverage_and_multiple_z(self):
        board, facts, dist = self.replay('034652')
        self.assertEqual(sum(item.grade == 'Z' for item in board), 2)
        value = replace(summarize_distribution(dist), low=1_000_000, bid_value=1_100_000,
                        prediction=2_000_000, upper=3_000_000)
        evidence = Evidence(board_low=1_000_000, board_prediction=2_000_000, board_bid_value=1_100_000)
        stub = SimpleNamespace(residual_calibrator=SimpleNamespace(predict=lambda _: -.2),
                               r2_meta={'live_switch_ready': True})
        low = replace(dist, cells=30)
        ordinary = replace(low, sampled=tuple(replace(item, grade='A') for item in low.sampled))
        self.assertEqual(calibrated_display_prediction(evidence, value, ordinary, facts, stub), (1_860_000, True))
        self.assertEqual(calibrated_display_prediction(evidence, value, low, facts, stub), (1_909_000, True))
        self.assertEqual(evidence.bid_value(), 1_100_000)

    def test_n3_fast_final_republishes_rival_posterior_to_hud_and_log(self):
        board, facts, dist = self.replay('034652')
        snapshot = self.fixtures['034652']
        with TemporaryDirectory() as tmp, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, _ = _make_app(self.catalog, Path(tmp))
            app.board, app.known_facts, app.scenario_dist = board, facts, dist
            app.fact_history = {(fact.scope, str(fact.value) if fact.metric == 'known_item' else fact.group, fact.metric):
                                Counter({fact.value: 2}) for fact in facts}
            app.board_value = summarize_distribution(dist)
            app.hud_valuation = HudSnapshot(prediction=6_957_000, r2_used=True, cells=58, z_count=2)
            app.ctx.controller = SimpleNamespace(is_game_window_ready=True,
                                                 game_win=SimpleNamespace(is_win_active=True, get_hwnd=lambda: 1))
            app.ctx.ocr = SimpleNamespace(run_ocr_single_line=lambda *_a, **_kw: '')
            app.screenshot = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)
            app.hud = Mock()
            evidence = Evidence(display_range=tuple(snapshot['display_range']), board_prediction=9_125_400)
            app.final_anchors = FinalRoiAnchors(4, 0, 20_000_000, 600_000, (100, 100), None, (90, 90), (300, 300), evidence)
            view = View('final', evidence, round_no=4, highest=snapshot['rival_highest_seen'], leader_is_self=False,
                        seconds=8, remaining=5, spend=0, balance=20_000_000)
            initial = replace(view, highest=1_100_000, seconds=10)
            app.observe_final_rival(initial, 0.0)
            app.report_valuation(initial)
            app._record_round_observation(initial, frozen_board=True)
            with patch.object(app_module, 'read_final_fast_view', side_effect=[replace(initial, seconds=9), view]), \
                    patch.object(app, 'handle_final', side_effect=lambda current, *_: app._publish_hud(current)):
                app.read_auction()
                app.read_auction()
            first, reused, renewed = app.recorder.round_snapshots
            self.assertFalse(first['hud_reused'])
            self.assertTrue(reused['hud_reused'])
            self.assertFalse(renewed['hud_reused'])
            self.assertEqual(first['hud_origin_sequence'], reused['hud_origin_sequence'])
            self.assertNotEqual(reused['hud_origin_sequence'], renewed['hud_origin_sequence'])
            self.assertEqual([origin['highest'] for origin in app.recorder.hud_origins], [1_100_000, view.highest])
            published = app.hud.update.call_args.args[0]
            _, _, display_evidence = app._display_forecast(app.previous)
            self.assertGreaterEqual(published.prediction, display_evidence.estimate()[1])
            self.assertLessEqual(published.prediction, published.upper)
            self.assertEqual(app.recorder.valuation_history[-1]['display_prediction'], published.prediction)
            self.assertIn('含对手信号', published.status_hint)
            self.assertIn('含对手信号', app._final_quote_tag(app.previous))
            self.assertEqual(app.previous.evidence.board_prediction, summarize_distribution(dist, rival_highest=8_600_000).prediction)

    def test_n3_density_soft_cap_only_applies_to_reporting_path(self):
        catalog = tuple(c for c in self.catalog if c.grade == 'S')
        occupied = frozenset((r, c) for r in range(6) for c in range(11))
        means = (('grade', 'S', 'per_cell', 240_000),)
        plain = remaining_density(catalog, occupied, (('S', 8),), means, .85, limit_density=True)
        reporting = remaining_density(catalog, occupied, (('S', 8),), means, .85,
                                      limit_density=True, item_priors=load_item_priors())
        self.assertGreater(plain, 75_000)
        self.assertLess(reporting, 75_000)
        self.assertGreater(reporting, 68_000)

    def test_n4_trained_models_and_n6_release_manifest(self):
        package = ROOT / 'auction_tycoon'
        manifest = json.loads((package / 'plugin.json').read_text(encoding='utf8'))
        self.assertGreaterEqual(manifest['versionCode'], 29)
        priors = json.loads((package / 'item_priors.json').read_text(encoding='utf8'))
        report = json.loads((package / 'ml/train_report.json').read_text(encoding='utf8'))
        self.assertGreaterEqual(priors['reconciled_live'], 90)
        self.assertGreaterEqual(report['reconciled_live_count'], 90)
        self.assertTrue(report['auto_gate']['passed'] and report['auto_gate']['deployed'])
        oof = report['forecast_oof']['calibrated_display']
        self.assertGreaterEqual(oof['cases'], 89)
        self.assertLess(oof['mape'], FORECAST_90_MATCH_TARGET)
        self.assertLessEqual(abs(oof['bias']), .03)
        for name in ('board_Z_1x2_1150000', 'settlement_Z_2x1_1250000'):
            self.assertTrue(report['r1_embedder']['deployment_probes'][name]['match'])
        oof_r3 = report['r3_rival']
        if oof_r3['live_switch_ready']:
            gate = oof_r3['sim_gate']
            self.assertEqual(gate['oof_unsafe'], 0)
            self.assertGreater(gate['oof_profit'], gate['base_profit'])


if __name__ == '__main__':
    unittest.main()
