from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from auction_tycoon.facts import Fact
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios
from tools.evaluate_hidden_value import _DisplayEvidence, _stages, evaluate, observed_quote, summary
from tools.hidden_value_calibration import hidden_targets


class TestHiddenValueReplay(unittest.TestCase):
    def test_rounded_whole_value_retains_its_interval(self):
        facts = (Fact('all', '', 'per_item', 400_000), Fact('all', '', 'count', 5))
        case = SimpleNamespace(name='rounded', facts=facts, display_range=None)
        dist = simulate_board_scenarios((), facts, load_catalog())
        stages = _stages(case, dist, None, None, (None, False, False))
        self.assertEqual(stages['scenario_p10_p90'], [1_999_995, 2_000_005])

    def test_screen_switch_only_changes_the_above_guide_pull(self):
        baseline = _DisplayEvidence(display_range=(350_000, 600_000), board_low=200_000,
                                    board_prediction=1_000_000, board_supported_prediction=500_000,
                                    board_cells=80)
        half = replace(baseline, guidance_scale=.5)
        no_pull = replace(baseline, guidance_scale=0)
        self.assertEqual(baseline.estimate(), (350_000, 700_000))
        self.assertEqual(half.estimate(), (350_000, 850_000))
        self.assertEqual(no_pull.estimate(), (350_000, 1_000_000))
        self.assertEqual(replace(no_pull, whole_total=500_000).estimate(), (500_000, 500_000))

    def test_quote_uses_only_the_evaluated_prefix(self):
        frames = [{'rival_highest_seen': 1_600_000}, {'rival_highest_seen': 2_100_000, 'early_final': True},
                  {'rival_highest_seen': 4_600_000, 'early_final': True}]
        self.assertEqual(observed_quote(frames[:2]), (2_100_000, True, False))
        self.assertEqual(observed_quote(frames), (4_600_000, True, True))
        self.assertEqual(observed_quote([{'highest': 4_600_000}]), (None, False, False))

    def test_price_cohorts_and_tail_misses_only_use_actuals_at_scoring(self):
        forecast = {'base': 8_000_000, 'display_rules': 8_000_000, 'r2': 8_000_000, 'rival': 8_000_000,
                    'scenario_p10_p90': [7_000_000, 9_000_000]}
        records = [{'actual': 6_000_000, 'variant': {'baseline': forecast}},
                   {'actual': 10_000_000, 'variant': {'baseline': forecast}}]
        scored = summary(records)
        self.assertEqual(scored['all']['baseline']['rival']['mae'], 2_000_000)
        self.assertAlmostEqual(scored['at_least_10m']['baseline']['rival']['bias'], -.2)
        self.assertEqual(scored['all']['baseline']['scenario_p10_p90']['outside'], 2)
        self.assertEqual(scored['under_10m']['baseline']['scenario_p10_p90']['below_p10'], 1)
        self.assertEqual(scored['at_least_10m']['baseline']['scenario_p10_p90']['above_p90'], 1)

    def test_partially_visible_item_is_not_a_hidden_settlement_target(self):
        items = [{'row': 0, 'col': 0, 'width': 2, 'height': 1, 'grade': 'Z', 'category': '音像文件',
                  'price': 1_300_000, 'ambiguous': False},
                 {'row': 0, 'col': 2, 'width': 1, 'height': 1, 'grade': 'S', 'category': '音像文件',
                  'price': 300_000, 'ambiguous': False}]
        row = {'reconciled': True, 'residual': 0, 'blind_box_value': 1_600_000, 'items': items}
        match = {'settlement': {'blind_box_value': 1_600_000}}
        hidden, gap = hidden_targets(frozenset({(0, 0)}), row, match)
        self.assertIsNone(gap)
        self.assertFalse(hidden.z_present)
        self.assertEqual(hidden.non_z_value, 300_000)
        reviewed, gap = hidden_targets(frozenset({(0, 0)}), row, match,
                                       reviewed={(0, 2): ('S', '收藏纪念', 1, 1, 400_000)})
        self.assertIsNone(gap)
        self.assertEqual(reviewed.non_z_value, 400_000)
        self.assertEqual(row['blind_box_value'], 1_600_000)

    def test_forward_prices_are_excluded_from_historical_count_inputs(self):
        cases = [SimpleNamespace(name=f'20261210_0000{n:02d}', actual=1_000_000) for n in range(11)]
        settlements = {case.name: {'blind_box_value': case.actual, 'items': []} for case in cases}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            matches = root / 'matches'
            matches.mkdir()
            for case in cases:
                (matches / f'{case.name}.json').write_text(json.dumps({}), encoding='utf-8')
            module = 'tools.evaluate_hidden_value'
            with (
                patch(f'{module}.load_settlements', return_value=settlements),
                patch(f'{module}.load_recorded_matches', return_value=tuple(cases)),
                patch(f'{module}._fold', return_value=[]) as fold,
            ):
                evaluate(root, cases[-2].name)
        self.assertEqual(len(fold.call_args_list), 6)
        for call in fold.call_args_list:
            prior_rows = call.args[7]
            self.assertNotIn(cases[-1].name, prior_rows)
        self.assertEqual(fold.call_args.args[1], 'forward')
        self.assertEqual(fold.call_args.args[2], tuple(cases[:-1]))
        self.assertEqual(fold.call_args.args[3], (cases[-1],))


if __name__ == '__main__':
    unittest.main()
