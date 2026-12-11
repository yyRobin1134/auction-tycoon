import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_1210_e1_to_e5 import _make_app

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.hud import HudSnapshot
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import View
from auction_tycoon.strategy import Evidence, Limits
from auction_tycoon.valuation import BoardValue, load_catalog
from tools.evaluate_round_forecasts import evaluate_rounds, load_round_samples


def _save_match(data, recorder, value):
    (data / 'matches').mkdir(exist_ok=True)
    (data / 'settlements').mkdir(exist_ok=True)
    settlement = {'stamp': recorder.stamp, 'blind_box_value': value, 'reconciled': True, 'residual': 0,
                  'items': [{'price': value}]}
    recorder.settlement = settlement
    (data / 'matches' / f'{recorder.stamp}.json').write_text(json.dumps(recorder._build_payload()), encoding='utf-8')
    (data / 'settlements' / 'dataset.jsonl').write_text(
        '\n'.join([json.dumps({**settlement, 'blind_box_value': value - 1}), json.dumps(settlement)]), encoding='utf-8',
    )
    return load_round_samples(data)


def _record(recorder, view, board, facts, hud, *, rival=None, reuse=False):
    if not reuse:
        recorder.record_hud_origin(view, board, facts, hud, rival_signal_used=False, rival_highest=rival)
    recorder.record_round_state(view, board, facts, hud, stable=True, rival_highest=rival, reuse_hud=reuse)


class TestRoundForecastRecording(unittest.TestCase):
    def test_hud_value_is_authoritative_for_both_existing_histories(self):
        risk = BoardValue(1, 4, 1, (), 1_000_000, 4_000_000, None)
        view = View('final', Evidence(board_low=1_000_000, board_prediction=4_000_000), round_no=3)
        shown = HudSnapshot(prediction=4_750_000, raw_prediction=4_400_000, low=1_000_000,
                            upper=6_000_000, r2_used=True)
        recorder = MatchRecorder(Limits())
        recorder.record_valuation_snapshot('final', 3, risk, (), hud=shown, rival_signal_used=True)
        recorder.record_final_state(view, 3_000_000, 2_000_000, 100_000, risk, (), (),
                                    hud=shown, rival_signal_used=True)
        history, final = recorder.valuation_history[0], recorder.final_snapshots[0]
        self.assertEqual(history['display_prediction'], shown.prediction)
        self.assertEqual(final['valuation']['display_prediction'], shown.prediction)
        self.assertEqual(history['hud'], final['hud'])
        self.assertTrue(final['hud']['rival_signal_used'])

    def test_regular_hud_path_records_calibrated_value_and_stable_frame(self):
        with TemporaryDirectory() as directory, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, _ = _make_app(load_catalog(), Path(directory))
            app.board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
            app.board_value = BoardValue(1, 1, 1, (), 1_000_000, 4_000_000, None, upper=6_000_000)
            view = View('buy', Evidence(board_low=1_000_000, board_prediction=4_000_000), round_no=2)
            with patch('auction_tycoon.app.calibrated_display_prediction', return_value=(4_750_000, True)):
                app.report_valuation(view)
                app._record_round_observation(view)
                app._record_round_observation(view)
                app._record_round_observation(view)
            self.assertEqual(app.recorder.rounds_reached, {2})
            self.assertEqual(len(app.recorder.round_snapshots), 1)
            row = app.recorder.round_snapshots[0]
            self.assertTrue(row['primary'])
            self.assertEqual(row['hud']['prediction'], app.hud_valuation.prediction)
            self.assertEqual(app.recorder.valuation_history[0]['display_prediction'], app.hud_valuation.prediction)

    def test_export_keys_and_inputs_survive_target_only_updates(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            recorder = MatchRecorder(Limits())
            view = View('buy', Evidence(board_prediction=5_000_000), round_no=1)
            board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
            shown = HudSnapshot(prediction=5_000_000, low=3_000_000, upper=6_000_000)
            _record(recorder, view, board, (), shown)
            recorder.record_round_state(View('final', Evidence(), round_no=2), board, (), shown, stable=False)
            samples, matches = _save_match(data, recorder, 6_300_000)
            updated, updated_matches = _save_match(data, recorder, 6_700_000)
            self.assertEqual(samples[0]['key'], updated[0]['key'])
            self.assertEqual(samples[0]['input'], updated[0]['input'])
            self.assertNotEqual(samples[0]['actual'], updated[0]['actual'])
            self.assertEqual(matches[0]['coverage_gaps'], {2: 'missing_stable_snapshot'})
            self.assertEqual(updated_matches[0]['training_samples'], 1)
            self.assertEqual(evaluate_rounds(updated, updated_matches)['phase_gate'], 'awaiting_real_rounds')

    def test_keep_empty_observation_choose_first_valid_and_preserve_new_evidence(self):
        recorder = MatchRecorder(Limits())
        view = View('public', Evidence(), round_no=2)
        board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
        shown = HudSnapshot(prediction=4_500_000)
        _record(recorder, view, (), (), HudSnapshot())
        _record(recorder, view, board, (), shown)
        _record(recorder, view, board, (Fact('grade', 'Z', 'cells', 2),), replace(shown, prediction=5_000_000))
        _record(recorder, replace(view, phase='final', highest=2_100_000, leader_is_self=False, remaining=5),
                board, (), replace(shown, prediction=5_500_000), rival=2_100_000)
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        main, terminal = samples
        self.assertEqual((main['first_observation']['sequence'], main['input']['sequence']), (1, 2))
        self.assertEqual(main['first_observation_gap'], 'missing_board_or_facts')
        self.assertEqual(terminal['input']['sequence'], 4)
        self.assertEqual(terminal['terminal_context'], 'before_own_bid')
        self.assertEqual([p['usable_observation_sequence'] for p in matches[0]['decision_points']], [2, 3, 4])
        self.assertEqual(matches[0]['training_samples'], 2)
        report = evaluate_rounds(samples, matches)
        self.assertEqual(report['actual_primary_snapshots'], 1)
        self.assertEqual(report['usable_samples'], 2)
        self.assertEqual(report['by_round'][2]['errors']['mae'], 1_800_000)
        self.assertEqual(report['sources']['recorded_hud']['terminal']['prebid_errors']['mae'], 800_000)

    def test_later_clue_does_not_fill_the_first_round_decision(self):
        recorder = MatchRecorder(Limits())
        view = View('public', Evidence(), round_no=2)
        board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
        _record(recorder, view, board, (), HudSnapshot())
        _record(recorder, view, board, (Fact('grade', 'Z', 'cells', 2),), HudSnapshot(prediction=5_000_000))
        _record(recorder, replace(view, phase='final', highest=600_000, leader_is_self=False, remaining=5),
                board, (), HudSnapshot(prediction=5_500_000), rival=600_000)
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        main, terminal = samples
        self.assertEqual(main['input']['sequence'], 1)
        self.assertEqual(main['exclusion'], 'missing_fresh_hud_prediction')
        self.assertEqual(terminal['input']['sequence'], 3)
        self.assertEqual([row['usable_observation_sequence'] for row in matches[0]['decision_points']], [None, 2, 3])
        report = evaluate_rounds(samples, matches)
        self.assertEqual(report['usable_samples'], matches[0]['training_samples'])
        self.assertEqual(report['usable_samples'], 1)
        self.assertIsNone(report['by_round'][2]['errors'])
        self.assertEqual(report['sources']['recorded_hud']['terminal']['prebid_errors']['mae'], 800_000)

    def test_reused_first_final_frame_and_later_first_fresh_within_same_context(self):
        recorder = MatchRecorder(Limits())
        view = View('final', Evidence(), round_no=4, highest=600_000, leader_is_self=False, remaining=5)
        board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
        shown = HudSnapshot(prediction=4_500_000)
        _record(recorder, replace(view, phase='public'), board, (), shown, rival=600_000)
        _record(recorder, view, board, (), shown, rival=600_000, reuse=True)
        _record(recorder, view, board, (), shown, rival=600_000)
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        terminal = samples[1]
        self.assertEqual(terminal['first_observation']['hud_origin_sequence'], 1)
        self.assertTrue(terminal['first_observation']['hud_reused'])
        self.assertEqual(terminal['input']['hud_origin_sequence'], 2)
        self.assertEqual(terminal['input']['sequence'], 3)
        self.assertEqual(matches[0]['decision_points'][-1]['usable_observation_sequence'], 3)

    def test_later_quote_does_not_fill_the_first_terminal_decision(self):
        recorder = MatchRecorder(Limits())
        view = View('final', Evidence(), round_no=4, highest=600_000, leader_is_self=False, remaining=5)
        board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
        shown = HudSnapshot(prediction=4_500_000)
        _record(recorder, replace(view, phase='public'), board, (), shown, rival=600_000)
        _record(recorder, view, board, (), shown, rival=600_000, reuse=True)
        _record(recorder, replace(view, highest=900_000), board, (), replace(shown, prediction=4_800_000),
                rival=900_000)
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        terminal = samples[1]
        self.assertEqual(terminal['first_observation']['sequence'], 2)
        self.assertEqual(terminal['first_observation_gap'], 'missing_fresh_hud_prediction')
        self.assertEqual(terminal['input']['sequence'], 3)
        self.assertEqual(terminal['terminal_context'], 'last_observed_offline_only')
        self.assertEqual(matches[0]['decision_points'][-1]['usable_observation_sequence'], 3)
        metrics = evaluate_rounds(samples, matches)['sources']['recorded_hud']['terminal']
        self.assertIsNone(metrics['prebid_errors'])
        self.assertEqual(metrics['last_observed_offline_errors']['mae'], 1_500_000)

    def test_unverified_prebid_view_only_enters_offline_terminal_errors(self):
        recorder = MatchRecorder(Limits())
        view = View('final', Evidence(), round_no=4, highest=600_000, leader_is_self=True, remaining=4)
        board = (BoardItem(0, 0, 1, 1, 1, 'S', None, ((0, 0),), True),)
        _record(recorder, view, board, (), HudSnapshot(prediction=4_000_000))
        _record(recorder, view, board, (), HudSnapshot(prediction=4_500_000))
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        self.assertEqual(samples[1]['terminal_context'], 'last_observed_offline_only')
        self.assertEqual(samples[1]['input']['sequence'], 2)
        report = evaluate_rounds(samples, matches)
        self.assertEqual(report['usable_samples'], 0)
        terminal = report['sources']['recorded_hud']['terminal']
        self.assertEqual(terminal['exclusions'], {'unverified_prebid_context': 1})
        self.assertEqual(terminal['last_observed_offline_errors']['mae'], 1_800_000)

    def test_terminal_hud_remains_auditable_without_a_stable_round_frame(self):
        recorder = MatchRecorder(Limits())
        view = View('final', Evidence(), round_no=4)
        hud = HudSnapshot(prediction=4_500_000)
        recorder.record_round_state(view, (), (), hud, stable=False)
        recorder.record_final_state(view, None, None, None, None, (), (), hud=hud)
        with TemporaryDirectory() as directory:
            samples, matches = _save_match(Path(directory), recorder, 6_300_000)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]['terminal_context'], 'last_observed_offline_only')
        report = evaluate_rounds(samples, matches)
        self.assertEqual(report['actual_primary_snapshots'], 0)
        self.assertEqual(report['legacy_final_matches'], 0)
        self.assertEqual(report['sources']['recorded_hud']['terminal']['last_observed_offline_errors']['mae'], 1_800_000)

    def test_legacy_display_history_and_offline_replay_keep_separate_baselines(self):
        recorder = MatchRecorder(Limits())
        with TemporaryDirectory() as directory:
            data = Path(directory)
            _save_match(data, recorder, 6_300_000)
            path = data / 'matches' / f'{recorder.stamp}.json'
            payload = json.loads(path.read_text(encoding='utf-8'))
            for key in ('match_format_version', 'rounds_reached', 'round_snapshots'):
                payload.pop(key)
            payload['valuation_history'] = [
                {'round_no': 1, 'phase': 'buy', 'display_prediction': 0},
                {'round_no': 1, 'phase': 'public', 'display_prediction': 3_000_000},
                {'round_no': 1, 'phase': 'clue', 'display_prediction': 4_000_000},
                {'round_no': 1, 'phase': 'final', 'display_prediction': 5_500_000},
            ]
            payload['final_snapshots'] = [{'round_no': 1, 'hud': {'source': 'legacy_evidence', 'prediction': 5_500_000}}]
            path.write_text(json.dumps(payload), encoding='utf-8')
            samples, matches = load_round_samples(data)
        report = evaluate_rounds(samples, matches, [{'id': recorder.stamp, 'actual': 6_300_000, 'p50': 5_700_000}])
        legacy = report['sources']['legacy_display_history']
        self.assertEqual(legacy['positive_rows'], 2)
        self.assertEqual(legacy['first_positive_per_round'], 1)
        self.assertEqual(legacy['by_round'][1]['mae'], 3_300_000)
        self.assertEqual(report['sources']['offline_recomputed']['errors']['mae'], 600_000)
        self.assertEqual(report['legacy_final_matches'], 1)
        self.assertEqual(report['usable_samples'], 0)
        self.assertEqual(report['sources']['recorded_hud']['terminal']['observed'], 0)

    def test_business_state_changes_are_not_deduplicated(self):
        recorder = MatchRecorder(Limits())
        shown = HudSnapshot(prediction=4_500_000)
        view = View('final', Evidence(), round_no=4, highest=600_000, own_offer=600_000, leader_is_self=True,
                    spend=100_000, balance=8_000_000, remaining=4)
        _record(recorder, view, (), (), shown)
        view = replace(view, leader_is_self=False)
        _record(recorder, view, (), (), shown, rival=600_000)
        _record(recorder, view, (), (), shown, rival=900_000)
        view = replace(view, spend=200_000)
        _record(recorder, view, (), (), shown, rival=900_000)
        view = replace(view, balance=7_900_000)
        _record(recorder, view, (), (), shown, rival=900_000)
        _record(recorder, view, (), (), shown, rival=900_000)
        self.assertEqual(len(recorder.round_snapshots), 5)
        self.assertEqual(sum(row['primary'] for row in recorder.round_snapshots), 1)

    def test_final_confirmation_has_clock_draft_and_distinct_click_receipt(self):
        with TemporaryDirectory() as directory, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, clicks = _make_app(load_catalog(), Path(directory))
            view = View('final', Evidence(), round_no=4, highest=600_000, leader_is_self=False, remaining=5,
                        draft=1_100_000, starting=600_000, add=(150, 150), confirm=(200, 200),
                        seconds=4, spend=100_000, balance=10_000_000)
            with patch.object(app, '_effective_final_cap', return_value=3_000_000):
                app.handle_final(view, view, 5.0)
                confirming = replace(view, seconds=2)
                app.handle_final(confirming, view, 7.0)
                after = replace(confirming, seconds=1, leader_is_self=True, highest=1_100_000, own_offer=1_100_000,
                                remaining=4)
                app.handle_final(after, confirming, 8.0)
            self.assertEqual(clicks, [(200, 200)])
            recorder = app.recorder
            self.assertEqual([row['seconds'] for row in recorder.final_snapshots], [4, 2, 1])
            self.assertEqual([row['own_clicks_before'] for row in recorder.final_snapshots], [0, 0, 1])
            self.assertEqual([row['confirmation_window'] for row in recorder.final_snapshots], [False, True, True])
            click = next(row for row in recorder.final_decisions if row['submitted'])
            self.assertTrue(click['can_confirm'])
            self.assertEqual(click['snapshot_sequence'], 2)
            self.assertEqual(click['target'], 1_100_000)

    def test_residual_fit_holds_out_every_round_of_later_matches(self):
        samples, matches = [], []
        for index in range(20):
            stamp = f'20261210_{index:06}'
            matches.append({
                'rounds_reached': [1, 2], 'trusted_total': 6_000_000, 'legacy_final_snapshot': False,
                'verified_item_labels': 0, 'settlement_image_available': True, 'coverage_gaps': {},
            })
            for sequence, (round_no, phase) in enumerate(((1, 'buy'), (2, 'public'), (2, 'final')), 1):
                sample = {
                    'match_id': stamp, 'actual': 6_000_000, 'exclusion': None, 'kind': 'round',
                    'input': {
                        'sequence': sequence, 'round_no': round_no, 'phase': phase,
                        'hud': {'prediction': 4_800_000 + sequence * 200_000, 'low': 4_000_000, 'upper': 7_000_000},
                        'facts': [], 'board': [{'visible_cells': [(0, col) for col in range(round_no * 2)]}],
                    },
                }
                if phase == 'final':
                    sample.update(kind='terminal', terminal_context='before_own_bid')
                samples.append(sample)
        report = evaluate_rounds(samples, matches)
        self.assertEqual((len(report['fit_matches']), len(report['holdout_matches'])), (15, 5))
        self.assertLess(report['fit_matches'][-1], report['holdout_matches'][0])
        self.assertEqual(report['metrics']['residual_with_phase']['all']['samples'], 15)
        hud_metrics = report['metrics']['current_hud']
        self.assertEqual(hud_metrics['early']['samples'], 10)
        self.assertEqual(hud_metrics['R2']['samples'], 5)
        self.assertEqual(hud_metrics['R2']['mae'], 800_000)
        self.assertEqual(hud_metrics['final']['samples'], 5)
        self.assertEqual(hud_metrics['final']['mae'], 600_000)
        self.assertLess(report['metrics']['residual_with_phase']['all']['mae'],
                        report['metrics']['current_hud']['all']['mae'])

    def test_shared_final_sample_is_counted_once_and_each_match_weights_one(self):
        from tools.evaluate_round_forecasts import _metrics
        import numpy as np

        samples = [
            {'match_id': 'first', 'actual': 10, 'exclusion': None, 'input': {
                'sequence': 1, 'round_no': 4, 'phase': 'final', 'hud': {'prediction': 7}}},
            {'match_id': 'second', 'actual': 10, 'exclusion': None, 'input': {
                'sequence': 1, 'round_no': 4, 'phase': 'public', 'hud': {'prediction': 8}}},
            {'match_id': 'second', 'actual': 10, 'exclusion': None, 'input': {
                'sequence': 2, 'round_no': 4, 'phase': 'final', 'hud': {'prediction': 10}}},
        ]
        duplicates = [{**row, 'kind': 'terminal', 'terminal_context': 'before_own_bid'}
                      for row in (samples[0], samples[2])]
        report = evaluate_rounds(samples + duplicates, [])
        self.assertEqual(report['usable_samples'], 3)
        self.assertEqual(_metrics(samples, np.array([7, 8, 10]))['mae'], 2)


if __name__ == '__main__':
    unittest.main()
