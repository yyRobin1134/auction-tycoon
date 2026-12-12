import unittest

from tools.audit_scenario_target import forecast, summarize


class TestScenarioTarget(unittest.TestCase):
    def test_dashed_grade_correction(self):
        inputs = dict(dashed_z=True, visible_cells=30, game_display_range=[50, 200])
        valuation = dict(grade_cells={'C': 10}, low=60)
        frame = dict(valuation=valuation)
        self.assertEqual(forecast(100, inputs, frame), (100, 90, 'limited'))
        for change in [dict(visible_cells=31), dict(dashed_z=False), dict(game_display_range=None)]:
            self.assertEqual(forecast(100, inputs | change, frame)[1], 100)
        for change in [dict(whole_total=100), dict(low=None), dict(grade_cells={})]:
            self.assertEqual(forecast(100, inputs, dict(valuation=valuation | change))[1], 100)

    def test_width_requires_containment(self):
        for span, expected in [([90, 110], 'narrow'), ([80, 110], 'moderate'),
                               ([101, 102], 'limited'), ([70, 110], 'limited')]:
            self.assertEqual(forecast(100, dict(baseline=dict(scenario_p10_p90=span)), {})[2], expected)

    def test_comparisons(self):
        result = summarize([dict(aa43=100, aa48=120, aa49=110, actual=100)])
        self.assertEqual(result['worse'], 1)
        self.assertEqual(result['vs48']['better'], 1)
        self.assertEqual(result['aa49']['within_10'], 1)

    def test_shadow_preserves_exact_total_and_original(self):
        from auction_tycoon.terminal_shadow import shadow_prediction
        frame = dict(valuation=dict(display_prediction=100, cells=90), board=[],
                     display_range=[80, 200], rival_highest_seen=150)
        self.assertEqual(shadow_prediction(frame)['prediction'], 150)
        self.assertEqual(frame['valuation']['display_prediction'], 100)
        frame['valuation']['whole_total'] = 100
        self.assertIsNone(shadow_prediction(frame))

    def test_aa50_floor_exact_and_band(self):
        from auction_tycoon.terminal_shadow import calibrated_shadow
        hud = dict(source='hud', prediction=5_000_000, raw_prediction=6_000_000, low=4_800_000)
        self.assertEqual(calibrated_shadow(dict(hud=hud)), 4_800_000)
        self.assertEqual(calibrated_shadow(dict(hud=hud, valuation=dict(whole_total=5_500_000))), 5_500_000)
        hud['low'] = 0
        values = [calibrated_shadow(dict(hud=dict(hud, prediction=p)))
                  for p in (3_999_999, 4_000_000, 4_000_001)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(calibrated_shadow(dict(hud=dict(hud, source='fallback'))), 5_000_000)

    def test_aa50_inclusive_metrics(self):
        from tools.audit_live_calibration import metrics
        row = dict(hud=120, aa49=120, aa50=110, rolling=90, actual=100)
        summary = metrics([row])
        self.assertEqual(summary['aa50']['within10'], 1)
        self.assertEqual(summary['hud']['over20'], 0)
