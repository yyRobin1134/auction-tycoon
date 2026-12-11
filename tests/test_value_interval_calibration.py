import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tools.calibrate_value_intervals import chronological_split, evaluate, fit, load_rows, metrics, predict


def row(i, actual, *, lo=100, hi=200, known=False):
    return {'id': str(i), 'time': f'2026-01-{i:02}T00:00:00', 'actual': actual,
            'lo': lo, 'hi': hi, 'cells': 30 + i, 'known_total': known,
            'features': [(30 + i) / 120, 0, (hi - lo) / 150]}


class IntervalCalibrationTest(unittest.TestCase):
    def test_score_tails_and_empty_slices(self):
        rows = [row(1, 50), row(2, 150), row(3, 250)]
        result = metrics(rows, None, 'baseline')
        self.assertEqual(result['coverage'], 1 / 3)
        self.assertEqual((result['lower_misses'], result['upper_misses']), (1, 1))
        self.assertAlmostEqual(result['interval_score'], 1300 / 3)
        self.assertIsNone(metrics([], None, 'baseline')['coverage'])

    def test_signed_offsets_and_exact_total_bypass(self):
        train = [row(i, 50) for i in range(1, 13)]
        model = fit(train)
        self.assertAlmostEqual(model['low_offset'], -50)
        self.assertAlmostEqual(model['high_offset'], -150)
        self.assertEqual(predict(row(13, 300, lo=300, hi=300, known=True), model, 'linear'), (300, 300))
        self.assertEqual(predict(row(13, 300, lo=300, hi=300, known=True), model, 'uniform'), (300, 300))

    def test_chronology_and_holdout_labels_do_not_fit_model(self):
        rows = [row(i, 200 + i * 10) for i in range(1, 17)]
        train, held = chronological_split(rows)
        self.assertEqual((len(train), len(held)), (12, 4))
        first = evaluate(rows)
        json.dumps(first)
        altered = [dict(r, actual=r['actual'] + 10000) if r in held else r for r in rows]
        second = evaluate(altered)
        self.assertEqual(first['offsets'], second['offsets'])
        self.assertEqual(first['holdout_cases'][0]['intervals'], second['holdout_cases'][0]['intervals'])

    def test_tied_times_stay_together(self):
        rows = [row(i, 150) for i in range(1, 9)]
        rows[5]['time'] = rows[6]['time']
        train, held = chronological_split(rows)
        self.assertEqual(len(train), 5)
        self.assertLess(train[-1]['time'], held[0]['time'])

    def test_forward_matches_leave_historical_fit_and_holdout_frozen(self):
        past = [row(i, 200 + i * 10) for i in range(1, 17)]
        tested = evaluate(past)
        result = evaluate(past + [row(17, 10_000), row(18, 20_000)], historical_report=tested)
        self.assertEqual(result['results'], tested['results'])
        self.assertEqual(result['train_matches'], tested['train_matches'])
        self.assertEqual(result['holdout_cases'], tested['holdout_cases'])
        self.assertEqual(result['forward_matches'], ['17', '18'])
        self.assertEqual(result['forward_evaluation']['linear']['n'], 2)

    def test_replay_uses_only_final_board_and_facts_and_reconciled_index(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'settlements').mkdir()
            (root / 'matches').mkdir()
            settlements = [dict(stamp='ok', reconciled=True, residual=0, blind_box_value=2000000),
                           dict(stamp='bad', reconciled=True, residual=1, blind_box_value=2000000)]
            (root / 'settlements' / 'dataset.jsonl').write_text(
                '\n'.join(json.dumps(x) for x in settlements), encoding='utf-8')
            match = {'began_at': '2026-01-01T12:00:00',
                     'settlement': {'ready': True, 'blind_box_value': 2000000},
                     'rival_max_bid': 99999999, 'final_snapshots': [
                         {'board': [{'row': 0, 'col': 0}], 'facts': [], 'rival_highest_seen': 99999999}]}
            (root / 'matches' / 'ok.json').write_text(json.dumps(match), encoding='utf-8')
            dist = SimpleNamespace(cells=1, whole_value=None)
            with patch('tools.calibrate_value_intervals.load_catalog', return_value=()), \
                 patch('tools.calibrate_value_intervals.simulate_board_scenarios', return_value=dist) as sim, \
                 patch('tools.calibrate_value_intervals.summarize_scenario_distribution',
                       return_value={'p10': 1, 'p50': 2, 'p90': 3}) as summarize:
                rows, audit = load_rows(root)
            self.assertEqual([r['id'] for r in rows], ['ok'])
            self.assertEqual(audit['settlements']['rich_tier'], 1)
            self.assertEqual(len(sim.call_args.args), 3)
            summarize.assert_called_once_with(dist)

    def test_replay_preserves_rounded_totals_and_skips_missing_forecasts(self):
        clues = {
            'exact': {'total': 1_900_000},
            'item_mean': {'per_item': 400_000, 'count': 5},
            'cell_mean': {'per_cell': 40_000, 'cells': 50},
            'missing': {},
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'settlements').mkdir()
            (root / 'matches').mkdir()
            totals = [{'stamp': stamp, 'reconciled': True, 'residual': 0, 'blind_box_value': 2_000_000}
                      for stamp in clues]
            (root / 'settlements' / 'dataset.jsonl').write_text(
                '\n'.join(json.dumps(total) for total in totals), encoding='utf-8',
            )
            for stamp, metrics_by_clue in clues.items():
                match = {
                    'began_at': '2026-01-01T12:00:00',
                    'settlement': {'ready': True, 'blind_box_value': 2_000_000},
                    'final_snapshots': [{
                        'board': [{'row': 0, 'col': 0}],
                        'facts': [{'scope': 'all', 'group': '', 'metric': metric, 'value': value}
                                  for metric, value in metrics_by_clue.items()],
                    }],
                }
                (root / 'matches' / f'{stamp}.json').write_text(json.dumps(match), encoding='utf-8')
            with patch('tools.calibrate_value_intervals.load_catalog', return_value=()):
                loaded, audit = load_rows(root)

        rows = {item['id']: item for item in loaded}
        self.assertEqual(audit['skipped'], {'missing_forecast': 1})
        self.assertEqual(set(rows), {'exact', 'item_mean', 'cell_mean'})
        self.assertTrue(rows['exact']['known_total'])
        model = {'low_offset': -100, 'high_offset': 100}
        self.assertEqual(predict(rows['exact'], model, 'uniform'), (1_900_000, 1_900_000))
        for stamp, rounding in (('item_mean', 5), ('cell_mean', 50)):
            with self.subTest(stamp=stamp):
                loaded_row = rows[stamp]
                self.assertFalse(loaded_row['known_total'])
                self.assertEqual(loaded_row['p50'], 2_000_000)
                self.assertEqual(predict(loaded_row, model, 'baseline'), (2_000_000 - rounding, 2_000_000 + rounding))
                self.assertEqual(predict(loaded_row, model, 'uniform'),
                                 (1_999_900 - rounding, 2_000_100 + rounding))


if __name__ == '__main__':
    unittest.main()
