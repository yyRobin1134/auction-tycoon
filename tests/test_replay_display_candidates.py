import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.replay_display_candidates import _forward_cases, _matching_hud, _metrics, display_candidates, sparse_display_candidates


def variants(*, base=6_000_000, r2=6_500_000, online=6_500_000, p90=9_000_000,
             non_z=6_435_000, components=6_499_999):
    return {
        'baseline': {'base': base, 'r2': r2, 'rival': online, 'scenario_p10_p90': [4_000_000, p90]},
        'non_z': {'rival': non_z}, 'components': {'rival': components}, 'half_screen_pull': {'rival': 7_300_000},
    }


class TestReplayDisplayCandidates(unittest.TestCase):
    def test_fixed_sparse_candidates_keep_their_input_gates_and_tie_rounding(self):
        self.assertEqual(sparse_display_candidates(7_100_000, 59, 8_000_000, 7_200_000, 9_100_002, False, None),
                         (7_600_000, 7_600_000))
        self.assertEqual(sparse_display_candidates(7_100_001, 59, 8_000_000, 7_200_000, 9_100_003, False, None),
                         (7_600_002, 7_600_002))
        self.assertEqual(sparse_display_candidates(7_100_000, 60, 8_000_000, 7_200_000, 9_100_000, True, 7_000_000),
                         (7_100_000, 7_100_000))
        self.assertEqual(sparse_display_candidates(9_000_000, 31, 6_800_000, 4_000_000, 10_000_000, True, 7_600_000),
                         (9_000_000, 7_600_000))
        self.assertEqual(sparse_display_candidates(9_000_000, 31, 6_800_000, 4_000_000, 10_000_000, True, None),
                         (9_000_000, 9_000_000))

    def test_aa26_protection_still_applies_after_aa27_exception(self):
        estimates, conditions = display_candidates(variants(), 60, 7_000_000, 8_000_000, 6_100_000)
        self.assertTrue(conditions['aa26_protected'])
        self.assertTrue(conditions['aa27_exception'])
        self.assertEqual(estimates['aa26'], 6_500_000)
        self.assertEqual(estimates['aa25'], 6_435_000)
        self.assertTrue(all(estimates[stage] == 6_435_000 for stage in ('aa27', 'aa28', 'aa29', 'aa30')))
        estimates, conditions = display_candidates(variants(non_z=6_435_001), 60, 7_000_000, 8_000_000, 6_100_000)
        self.assertFalse(conditions['aa27_exception'])
        self.assertEqual(estimates['aa30'], 6_500_000)

    def test_display_candidates_use_valid_same_frame_references_and_fixed_thresholds(self):
        high = variants(base=7_000_000, p90=10_000_000)
        estimates, _ = display_candidates(high, 60, 7_000_000, 9_000_000, 7_500_000)
        self.assertEqual(estimates['aa23'], 7_300_000)
        self.assertEqual(estimates['aa24'], 6_937_500)
        self.assertEqual(estimates['aa29_high'], 7_500_000)
        estimates, _ = display_candidates(high, 60, 7_000_000, 9_000_000, 0)
        self.assertEqual(estimates['aa29'], 6_937_500)
        self.assertEqual(estimates['aa30'], 7_000_000)
        for quote, upper in ((6_999_999, 9_000_000), (7_000_000, None), (7_000_000, True)):
            estimates, _ = display_candidates(high, 60, quote, upper, 0)
            self.assertEqual(estimates['aa30'], estimates['aa29'])
        low = variants(r2=6_500_001, p90=9_999_999)
        estimates, _ = display_candidates(low, 59, 7_000_000, 9_000_000, 6_100_000)
        self.assertEqual(estimates['aa23'], 6_500_001)
        self.assertEqual(estimates['aa29_high'], estimates['aa28'])
        self.assertEqual(estimates['aa29'], 6_100_000)
        self.assertEqual(estimates['aa30'], 7_000_000)

    def test_hud_requires_matching_terminal_origin(self):
        frame = {'hud_origin_sequence': 2, 'round_no': 5, 'hud': {'prediction': 7_300_000, 'source': 'hud'},
                 'board': [], 'facts': [], 'display_range': [4_000_000, 7_500_000], 'highest': 7_000_000,
                 'own_offer': None, 'leader_is_self': False, 'own_clicks_before': 0, 'rival_highest_seen': 7_000_000}
        origin = {'phase': 'final', 'sequence': 2, **frame}
        self.assertEqual(_matching_hud(frame, [origin]), (7_300_000, None))
        self.assertEqual(_matching_hud(frame, [{**origin, 'rival_highest_seen': 6_500_000}]),
                         (None, 'missing_matching_hud_origin'))

    def test_forward_retains_unscored_post_cutoff_predictions_from_terminal_prefix(self):
        # A single exact item gives the scenario simulator a determinate result.
        fit = {'development_cutoff': '20261210_094830', 'counts': [],
               'r2': {'coefficients': [], 'mean': [], 'scale': []},
               'components': {'z_probability': [], 'z_value': [], 'non_z': []},
               'training': {'label_counts': {}}}
        frame = {'board': [{'row': 0, 'col': 0, 'width': 1, 'height': 1, 'cells': 1, 'exact_price': 4_000_000}],
                 'facts': [{'scope': 'all', 'group': '', 'metric': 'total', 'value': 4_000_000}],
                 'rival_highest_seen': 5_000_000, 'valuation': {'prediction': 4_000_000}}
        archive = {'final_snapshots': [frame], 'rival_max_bid': 8_000_000, 'settlement': {'blind_box_value': 9_000_000}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            matches = root / 'matches'
            matches.mkdir()
            (matches / '20261210_094830.json').write_text('{}', encoding='utf-8')
            later = matches / '20261210_094831.json'
            later.write_text(json.dumps(archive), encoding='utf-8')
            rows, skipped = _forward_cases(root, fit, ())
            self.assertFalse(skipped)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['input']['observed_quote'], 5_000_000)
            self.assertIsNone(rows[0]['actual'])
            self.assertIsNotNone(rows[0]['predictions']['aa30'])
            self.assertIsNone(_metrics(rows)['all']['metrics']['aa30']['mae'])
            settlements = root / 'settlements'
            settlements.mkdir()
            row = {'stamp': later.stem, 'blind_box_value': 9_000_000, 'reconciled': True, 'residual': 0,
                   'items': [{'price': 9_000_000}]}
            (settlements / 'dataset.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
            scored, _ = _forward_cases(root, fit, ())
            self.assertEqual(scored[0]['predictions'], rows[0]['predictions'])
            self.assertEqual(scored[0]['actual'], 9_000_000)
            self.assertEqual(_metrics(scored)['under_10m']['matches'], 1)
