from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from test_1210_e1_to_e5 import _make_app
from auction_tycoon.facts import Fact
from auction_tycoon.item_priors import count_items, load_item_priors
from auction_tycoon.local_ai import (FEATURE_NAMES, R2_FEATURE_NAMES, calibrated_display_prediction,
                                    extract_board_features, extract_r2_features)
import auction_tycoon.local_ai as local_ai
from auction_tycoon.screen import FinalRoiAnchors, View
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution, weighted_rows
from tools.evaluate_item_priors import estimate
from tools.train_local_ai import forecast_gate_reasons


class TestForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.priors = load_item_priors()
        cls.fixtures = json.loads((ROOT / 'tests/fixtures/forecast_precision_cases.json').read_text(encoding='utf-8'))

    def cohort(self, grade, category, width, height):
        return tuple(row for row in self.catalog if (row.grade, row.category, row.width, row.height)
                     == (grade, category, width, height))

    def test_i1_exact_orientation_and_smoothed_tails(self):
        for w, h in ((1, 2), (2, 1)):
            rows = self.cohort('Z', '战术装备', w, h)
            probs = {row.price: weight for row, weight in weighted_rows(rows, item_priors=self.priors)}
            self.assertGreater(probs[200_000], .55)
        for w, h in ((1, 1), (1, 2), (2, 1)):
            rows = self.cohort('A', '工业物资', w, h)
            self.assertGreater(sum(row.price * weight for row, weight in weighted_rows(rows, item_priors=self.priors)),
                               sum(row.price for row in rows) / len(rows) + 35_000)
        rows = self.cohort('S', '收藏纪念', 1, 1)
        probs = {row.price: weight for row, weight in weighted_rows(rows, item_priors=self.priors)}
        self.assertGreater(probs[1_500_000], 0)
        self.assertLess(probs[1_500_000], 1 / len(rows))
        self.assertGreater(self.priors.weight('Z', '战术装备', 2, 1, 4_000_000), 0)
        first = {'items': [{'grade': 'Z', 'category': '战术装备', 'width': 2, 'height': 1, 'price': 200_000}]}
        second = {'items': [dict(first['items'][0], width=1, height=2)]}
        fold_priors = count_items([first])
        self.assertGreater(fold_priors.weight('Z', '战术装备', 2, 1, 200_000),
                           fold_priors.weight('Z', '战术装备', 1, 2, 200_000))
        self.assertEqual(count_items([first, second]).weight('Z', '战术装备', 1, 2, 200_000),
                         fold_priors.weight('Z', '战术装备', 2, 1, 200_000))

    def case(self, name):
        row = self.fixtures[name]
        return SimpleNamespace(name=name, board=_parse_board(row['board']), facts=_parse_facts(row['facts']),
                               actual=row['actual']), {'total_cells': row['actual_cells']}

    def test_i2_closed_attributes_and_fragmented_placement(self):
        case, settlement = self.case('111925')
        self.assertIn('日用服饰', {row.category for row in simulate_board_scenarios(
            case.board, case.facts, self.catalog).non_z_catalog})
        forecast = simulate_board_scenarios(case.board, case.facts, self.catalog, item_priors=self.priors)
        self.assertNotIn('日用服饰', {row.category for row in forecast.non_z_catalog})
        baseline = estimate(case, self.catalog, None, settlement)
        updated = estimate(case, self.catalog, self.priors, settlement)
        self.assertEqual(baseline['non_z_density'], 128_936)
        self.assertLess(updated['non_z_density'], 85_000)
        self.assertLess(abs(updated['prediction'] - case.actual), .28 * case.actual)

    def test_i4_high_coverage_thin_boxes(self):
        for name in ('164152', '064013'):
            with self.subTest(name=name):
                case, settlement = self.case(name)
                baseline = estimate(case, self.catalog, None, settlement)
                updated = estimate(case, self.catalog, self.priors, settlement)
                self.assertGreaterEqual(updated['visible_cells'], 65)
                self.assertLess(updated['predicted_cells'], updated['actual_cells'] + 10)
                self.assertLess(updated['predicted_cells'], baseline['predicted_cells'])
                self.assertLess(updated['unseen_z_mean'], baseline['unseen_z_mean'])

    def test_i5_release_manifest_and_fold_gates(self):
        package = ROOT / 'auction_tycoon'
        manifest = json.loads((package / 'plugin.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(manifest['versionCode'], 24)
        report = json.loads((package / 'ml/train_report.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(report['reconciled_live_count'], 69)
        self.assertTrue(report['r2_calibrator']['live_switch_ready'])
        self.assertTrue(report['r1_embedder']['deployment_probes']['board_Z_1x2_1150000']['match'])
        self.assertTrue(report['auto_gate']['passed'] and report['auto_gate']['deployed'])
        self.assertGreaterEqual(report['auto_gate']['live_backtest']['cases'], 68)
        self.assertEqual(report['auto_gate']['live_backtest']['ev_unsafe'], 0)
        self.assertEqual((report['auto_gate']['arch_backtest']['cases'], report['auto_gate']['arch_backtest']['ev_unsafe']), (15, 0))
        oof = report['forecast_oof']
        self.assertEqual(forecast_gate_reasons(oof), [])
        self.assertTrue(forecast_gate_reasons({**oof, 'calibrated_display': {**oof['calibrated_display'], 'bias': .04}}))


class StubR2:
    def __init__(self, delta):
        self.delta = delta
        self.calls = []

    def predict(self, features):
        self.calls.append(features.copy())
        return self.delta


class TestI3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snap = json.loads((ROOT / 'tests/fixtures/final_085906.json').read_text(encoding='utf-8'))
        cls.board = _parse_board(snap['board'])
        cls.facts = _parse_facts(snap['facts'])
        cls.catalog = load_catalog()
        cls.dist = simulate_board_scenarios(cls.board, cls.facts, cls.catalog)
        cls.value = replace(summarize_distribution(cls.dist), low=1_000_000, prediction=2_000_000,
                            bid_value=1_100_000, upper=3_000_000, whole_total=None)
        cls.ev = Evidence(board_low=1_000_000, board_prediction=2_000_000,
                          board_bid_value=1_100_000, board_supported_prediction=1_100_000, board_cells=60)

    @staticmethod
    def bundle(delta, ready=True):
        return SimpleNamespace(residual_calibrator=StubR2(delta),
                               meta={'r2_calibrator': {'live_switch_ready': ready}}, rival_predictor=None)

    def test_shared_features_delta_clips_bounds_and_gating(self):
        for delta, expected in ((0.99, 2_600_000), (-0.99, 1_500_000), (0.0, 2_000_000)):
            model = self.bundle(delta)
            prediction, used = calibrated_display_prediction(self.ev, self.value, self.dist, self.facts, model)
            self.assertTrue(used)
            self.assertEqual(prediction, expected)
            self.assertEqual(len(FEATURE_NAMES), 23)
            np.testing.assert_allclose(model.residual_calibrator.calls[0],
                                       extract_r2_features(self.dist, self.value, None, len(self.facts), None))
            np.testing.assert_allclose(model.residual_calibrator.calls[0][:len(FEATURE_NAMES)],
                                       extract_board_features(self.dist, self.value, None, len(self.facts)))
        upper = replace(self.value, upper=2_100_000)
        self.assertEqual(calibrated_display_prediction(self.ev, upper, self.dist, self.facts, self.bundle(.5))[0], 2_100_000)
        lower = replace(self.value, bid_value=1_800_000)
        self.assertEqual(calibrated_display_prediction(self.ev, lower, self.dist, self.facts, self.bundle(-.5))[0], 1_800_000)
        for d, v, e, ai in ((self.dist, self.value, self.ev, self.bundle(.5, False)),
                            (replace(self.dist, whole_value=5_000_000), self.value, self.ev, self.bundle(.5)),
                            (self.dist, replace(self.value, whole_total=5_000_000), self.ev, self.bundle(.5)),
                            (self.dist, self.value, replace(self.ev, whole_total=5_000_000), self.bundle(.5)),
                            (self.dist, replace(self.value, upper=900_000), self.ev, self.bundle(.5))):
            self.assertEqual(calibrated_display_prediction(e, v, d, self.facts, ai), (e.estimate()[1], False))
            self.assertEqual(ai.residual_calibrator.calls, [])
        model = self.bundle(.5)
        self.assertEqual(calibrated_display_prediction(self.ev, self.value, self.dist,
                                                       self.facts + (Fact('all', '', 'total', 5_000_000),), model),
                         (self.ev.estimate()[1], False))
        self.assertEqual(model.residual_calibrator.calls, [])

    def test_gate_follows_the_loaded_model_not_an_unrelated_report(self):
        class FakeSession:
            def __init__(self, *_args, **_kwargs):
                pass

            def get_inputs(self):
                return [SimpleNamespace(name='features')]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            ml = root / 'ml'
            ml.mkdir()
            (ml / 'train_report.json').write_text(json.dumps({'r2_calibrator': {'live_switch_ready': True}}))
            (ml / 'residual_calibrator.onnx').write_bytes(b'fake')
            model_meta = {'mean': [0] * len(R2_FEATURE_NAMES), 'std': [1] * len(R2_FEATURE_NAMES),
                          'live_switch_ready': False, 'features': list(R2_FEATURE_NAMES),
                          'feature_revision': local_ai.R2_FEATURE_REVISION}
            (ml / 'residual_calibrator_meta.json').write_text(json.dumps(model_meta))
            with patch.object(local_ai._ort, 'InferenceSession', FakeSession), patch.object(local_ai, '_create_session', return_value=(None, None)):
                bundle = local_ai.LocalAiBundle.load(root)
            self.assertTrue(bundle.meta['r2_calibrator']['live_switch_ready'])
            self.assertFalse(bundle.r2_meta['live_switch_ready'])
            self.assertEqual(calibrated_display_prediction(self.ev, self.value, self.dist, self.facts, bundle),
                             (self.ev.estimate()[1], False))
            # No local R2: model falls back to the bundled model and its own metadata,
            # even though the local aggregate report says otherwise.
            (ml / 'residual_calibrator.onnx').unlink()
            (ml / 'train_report.json').write_text(json.dumps({'r2_calibrator': {'live_switch_ready': False}}))
            with patch.object(local_ai._ort, 'InferenceSession', FakeSession), patch.object(local_ai, '_create_session', return_value=(None, None)):
                bundle = local_ai.LocalAiBundle.load(root)
            self.assertFalse(bundle.meta['r2_calibrator']['live_switch_ready'])
            bundled_meta = json.loads((ROOT / 'auction_tycoon/ml/residual_calibrator_meta.json').read_text(encoding='utf-8'))
            self.assertEqual(bundle.r2_meta['live_switch_ready'], bundled_meta['live_switch_ready'])

    def test_range_guidance_is_reapplied_only_for_display(self):
        evidence = replace(self.ev, display_range=(900_000, 1_300_000))
        fake = self.bundle(.20)
        before = evidence.estimate()
        actual, used = calibrated_display_prediction(evidence, self.value, self.dist, self.facts, fake)
        weight = local_ai.residual_trust(self.dist)[0]
        expected = replace(evidence, board_prediction=round(2_000_000 * (1 + .20 * weight))).estimate()[1]
        self.assertTrue(used)
        self.assertEqual(actual, max(before[0], evidence.bid_value(), expected))
        self.assertEqual(evidence.estimate(), before)
        np.testing.assert_allclose(fake.residual_calibrator.calls[0],
                                   extract_r2_features(self.dist, self.value, evidence.display_range,
                                                       len(self.facts), None))

    def test_calibrated_display_respects_the_bid_risk_floor(self):
        risk = replace(self.ev, board_low=1_700_000, board_bid_value=1_850_000)
        self.assertEqual(calibrated_display_prediction(self.ev, self.value, self.dist, self.facts,
                                                       self.bundle(-.5), risk_evidence=risk), (1_850_000, True))
        upper = replace(self.value, upper=1_750_000)
        self.assertEqual(calibrated_display_prediction(self.ev, upper, self.dist, self.facts,
                                                       self.bundle(-.5), risk_evidence=risk), (risk.estimate()[1], False))

    def test_report_and_cap_keep_raw_inputs(self):
        with TemporaryDirectory() as directory:
            app, _ = _make_app(self.catalog, Path(directory))
            app.board, app.known_facts, app.board_value, app.scenario_dist = self.board, self.facts, self.value, self.dist
            app.local_ai = self.bundle(.20)
            view = View('final', self.ev, round_no=4, spend=0, balance=8_000_000)
            raw_estimate, raw_bid = view.evidence.estimate(), view.evidence.bid_value()
            app.reconciled_live_count = 15
            app.rival_model = {'spend_quantiles': (3_500_000,), 'ratio_quantiles': (1.0,)}
            with patch('auction_tycoon.app.ev_optimal_bid_cap', return_value=123_000) as ev_cap:
                cap = app._final_bid_cap(view.evidence, 100_000, 8_000_000)
                self.assertEqual(ev_cap.call_args.kwargs['estimate_ceiling'], raw_estimate[1])
            app.report_valuation(view)
            self.assertIs(app.report_forecast[0], self.dist)
            self.assertIs(app.scenario_dist, self.dist)
            self.assertIsNot(app.report_forecast[2], self.dist)
            self.assertEqual(app.recorder.valuation_history[-1]['display_prediction'], app.hud_valuation.prediction)
            self.assertEqual(app.recorder.valuation_history[-1]['prediction'], self.value.prediction)
            self.assertEqual(view.evidence.estimate(), raw_estimate)
            self.assertEqual(view.evidence.bid_value(), raw_bid)
            with patch('auction_tycoon.app.ev_optimal_bid_cap', return_value=123_000) as ev_cap:
                self.assertEqual(app._final_bid_cap(view.evidence, 100_000, 8_000_000), cap)
                self.assertEqual(ev_cap.call_args.kwargs['estimate_ceiling'], raw_estimate[1])

    def test_fast_final_path_keeps_raw_evidence(self):
        with TemporaryDirectory() as directory:
            app, _ = _make_app(self.catalog, Path(directory))
            app.board, app.known_facts, app.board_value, app.scenario_dist = self.board, self.facts, self.value, self.dist
            app.local_ai = self.bundle(.2)
            app.ctx.controller = SimpleNamespace(is_game_window_ready=True, game_win=SimpleNamespace(is_win_active=True))
            app.ctx.ocr = SimpleNamespace(run_ocr_single_line=lambda *_a, **_k: '')
            app.screenshot = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)
            app.final_anchors = FinalRoiAnchors(4, 44_000, 8_000_000, 600_000, (100, 100), None,
                                                (101, 101), (300, 300), self.ev)
            view = View('final', self.ev, round_no=4, spend=0, balance=8_000_000)
            with patch('auction_tycoon.app.read_final_fast_view', return_value=view), \
                    patch.object(app, 'observe_final_rival', return_value=False), \
                    patch.object(app, 'handle_final') as handle:
                app.read_auction()
                self.assertIs(handle.call_args.args[0].evidence, self.ev)
                self.assertEqual(handle.call_args.args[0].evidence.estimate(), self.ev.estimate())
                self.assertEqual(app.local_ai.residual_calibrator.calls, [])


if __name__ == '__main__':
    unittest.main()
