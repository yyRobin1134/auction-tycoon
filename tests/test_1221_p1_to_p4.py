from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_1210_e1_to_e5 import _make_app

from auction_tycoon.item_priors import load_item_priors
from auction_tycoon.local_ai import LocalAiBundle, calibrated_display_prediction, residual_trust
from auction_tycoon.screen import View
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.data_paths import is_rich_tier_settlement, match_value_exclusions, reconciled_settlements
from tools.evaluate_item_priors import load_settlements


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures'


class Test1221P1ToP4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.fixtures = json.loads((FIXTURES / 'valuation_rich_display_1221.json').read_text(encoding='utf-8'))

    def test_p1_display_uses_full_unseen_value_without_changing_risk(self):
        for name in ('182032', '160726'):
            with self.subTest(name=name):
                sample = self.fixtures[name]
                board, facts = _parse_board(sample['board']), _parse_facts(sample['facts'])
                risk = simulate_board_scenarios(board, facts, self.catalog)
                forecast = simulate_board_scenarios(board, facts, self.catalog, item_priors=load_item_priors())
                risk_value = summarize_distribution(risk)
                self.assertLess(forecast.cells, 40)
                self.assertEqual(forecast.coverage_weight, risk.coverage_weight)
                baseline = sample['v1220_risk']
                for key in ('prediction', 'bid_value', 'low'):
                    self.assertEqual(getattr(risk_value, key), baseline[key])
                projected = np.rint(risk.projected).astype('<i8').tobytes()
                self.assertEqual(hashlib.sha256(projected).hexdigest(), baseline['projected_sha256'])
                old_forecast = replace(forecast, projected=forecast.modeled +
                                       (forecast.projected - forecast.modeled) * forecast.coverage_weight)
                old, current = summarize_distribution(old_forecast), summarize_distribution(forecast)
                self.assertGreater(current.prediction - old.prediction, 500_000)
                self.assertLess(abs(current.prediction - sample['actual']), abs(old.prediction - sample['actual']))

    def test_p2_rival_094830_raises_display_and_leaves_the_final_cap_unchanged(self):
        sample = json.loads((FIXTURES / 'valuation_094830.json').read_text(encoding='utf-8'))
        board, facts = _parse_board(sample['board']), _parse_facts(sample['facts'])
        stub = SimpleNamespace(residual_calibrator=SimpleNamespace(predict=lambda _: .22),
                               r2_meta={'live_switch_ready': True}, meta={})
        with TemporaryDirectory() as tmp, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, _ = _make_app(self.catalog, Path(tmp))
            app.local_ai = stub
            app.board, app.known_facts = board, facts
            app.scenario_dist = simulate_board_scenarios(board, facts, self.catalog)
            app.reconciled_live_count = 92
            app.recorder.rival_bids = [{'amount': bid} for bid in (4_600_000, 5_100_000, 7_100_000)]

            def view_for(bid):
                app.reweighted_rival_highest = bid
                value = app.board_value = summarize_distribution(app.scenario_dist, rival_highest=bid)
                evidence = Evidence(display_range=tuple(sample['display_range']), board_low=value.low,
                                    board_prediction=value.prediction, board_bid_value=value.bid_value,
                                    board_supported_prediction=value.supported_prediction, board_cells=value.cells)
                return View('final', evidence, round_no=4, highest=bid, leader_is_self=False,
                            spend=127_000, balance=10_123_800, seconds=4)

            weak = view_for(5_600_000)
            self.assertIsNone(app._rival_display_prediction(weak))
            app.report_valuation(weak)
            base = app.hud_valuation.prediction
            self.assertGreater(base, 8_000_000)
            strong = view_for(sample['rival_highest_seen'])
            risk_before = app.board_value
            cap_before = app._final_bid_cap(strong.evidence, strong.spend, strong.balance)
            raised = app._rival_display_prediction(strong)
            self.assertGreaterEqual(raised, base)
            self.assertGreaterEqual(raised, 8_400_000)
            self.assertLessEqual(raised, 8_700_000)
            app.report_valuation(strong)
            self.assertEqual(app.hud_valuation.prediction, raised)
            self.assertLessEqual(raised, app.hud_valuation.upper)
            self.assertIs(app.board_value, risk_before)
            self.assertEqual(risk_before.prediction, 7_755_735)
            self.assertEqual(app._final_bid_cap(strong.evidence, strong.spend, strong.balance), cap_before)

    def test_p3_rich_tier_threshold_filters_training_and_stats_inputs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            matches = path / 'matches'
            dataset = path / 'settlements' / 'dataset.jsonl'
            matches.mkdir()
            dataset.parent.mkdir()
            rows = [
                {'stamp': stamp, 'blind_box_value': value, 'reconciled': True, 'residual': 0,
                 'items': [{'price': value}]}
                for stamp, value in (('lower', 225_300), ('edge', 1_000_000), ('higher', 8_692_700))
            ]
            dataset.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
            (matches / 'lower.json').write_text(json.dumps({'settlement': rows[0]}), encoding='utf-8')
            records, counts = reconciled_settlements(path)
            self.assertEqual(set(records), {'edge', 'higher'})
            self.assertEqual(set(load_settlements(path)), {'edge', 'higher'})
            self.assertEqual(counts['excluded_low_value'], 1)
            self.assertEqual(match_value_exclusions(path)['match_files_low_value'], 1)
            self.assertEqual(len(dataset.read_text(encoding='utf-8').splitlines()), 3)
        self.assertFalse(is_rich_tier_settlement({'blind_box_value': float('nan')}))
        self.assertFalse(is_rich_tier_settlement({'blind_box_value': '1000000'}))

    def test_p3_closed_080925_caps_a_full_negative_residual(self):
        sample = self.fixtures['080925']
        facts = _parse_facts(sample['facts'])
        dist = simulate_board_scenarios(_parse_board(sample['board']), facts, self.catalog, item_priors=load_item_priors())
        self.assertEqual((dist.cells, len(dist.complete_categories)), (91, 4))
        self.assertEqual(residual_trust(dist), (.45, .45))
        value = summarize_distribution(dist)
        evidence = Evidence(board_low=value.low, board_prediction=value.prediction, board_bid_value=value.bid_value)
        stub = SimpleNamespace(residual_calibrator=SimpleNamespace(predict=lambda _: -.22),
                               r2_meta={'live_switch_ready': True})
        prediction, used = calibrated_display_prediction(evidence, value, dist, facts, stub)
        self.assertTrue(used)
        self.assertGreaterEqual(prediction, round(value.prediction * (1 - .22 * .45)))
        self.assertLess(prediction, value.prediction)

    def test_p4_bundle_has_passed_five_fold_and_backtest_gates(self):
        package = ROOT / 'auction_tycoon'
        manifest = json.loads((package / 'plugin.json').read_text(encoding='utf-8'))
        report = json.loads((package / 'ml' / 'train_report.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(manifest['versionCode'], 31)
        self.assertGreaterEqual(report['reconciled_live_count'], 91)
        gate = report['auto_gate']
        self.assertTrue(gate['passed'] and gate['deployed'])
        self.assertEqual(gate['live_backtest']['ev_unsafe'], 0)
        self.assertEqual(gate['arch_backtest']['ev_unsafe'], 0)
        oof = report['forecast_oof']
        self.assertEqual(len(oof['fold_outcomes']), 5)
        self.assertEqual(oof['calibrated_cases'], oof['calibrated_display']['cases'])
        self.assertLessEqual(oof['calibrated_display']['mape'], .185)
        self.assertLessEqual(abs(oof['calibrated_display']['bias']), .025)
        self.assertLessEqual(abs(oof['calibrated_display']['cohorts']['under_40']['bias']), .08)
        self.assertLessEqual(oof['final_display']['mape'], .185)
        self.assertLessEqual(abs(oof['final_display']['bias']), .025)
        replay = oof['replay_094830']
        self.assertTrue(replay['r2_used'] and replay['rival_used'])
        self.assertGreaterEqual(replay['final_display'], max(8_400_000, replay['calibrated_display']))
        self.assertLessEqual(replay['final_display'], 8_700_000)


if __name__ == '__main__':
    unittest.main()
