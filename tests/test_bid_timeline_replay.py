import json
from pathlib import Path
import tempfile
import unittest

from tools.replay_bid_timeline import evaluate, read_observations, replay, score, terminal_quote


def snapshot(seconds, highest, *, cap=3_000_000, remaining=5, leader=False, **fields):
    return {
        'at': '09:00:00.000', 'seconds': seconds, 'highest': highest, 'own_offer': 0,
        'leader_is_self': leader, 'remaining': remaining, 'balance': 10_000_000,
        'cap': cap, 'spend': 100_000, **fields,
    }


class TestBidTimelineReplay(unittest.TestCase):
    def test_immediate_wait_and_stop_respect_next_quotes_and_attempt_budget(self):
        rows = read_observations({'final_snapshots': [
            snapshot(29, 0, cap=600_000, remaining=1, leader=True, at='23:59:59.000'),
            snapshot(2, 1_100_000, cap=1_600_000, remaining=1, at='00:00:26.000'),
        ]})
        immediate = replay(rows, 'immediate')
        waited = replay(rows, 'wait')
        stopped = replay(rows, 'stop')
        self.assertEqual(immediate.bids, (600_000,))
        self.assertEqual(immediate.decisions[-1].reason, 'no_bids_remaining')
        self.assertEqual(immediate.decisions[-1].observed_remaining, 1)
        self.assertEqual(waited.bids, (1_600_000,))
        self.assertEqual(stopped.bids, ())
        self.assertEqual(score(immediate, 2_000_000)['net'], -100_000)
        self.assertEqual(score(waited, 2_000_000)['net'], 300_000)
        self.assertTrue(score(stopped, 2_000_000)['missed_profitable_quote_with_observed_window'])

    def test_simulated_own_bid_holds_the_lead_through_equal_rival_quote(self):
        rows = read_observations({'final_snapshots': [
            snapshot(30, 0, leader=True), snapshot(25, 600_000), snapshot(4, 1_100_000),
        ]})
        result = replay(rows, 'immediate')
        self.assertEqual(result.decisions[1].reason, 'own_bid_leads')
        self.assertEqual(result.bids, (600_000, 1_600_000))
        self.assertIn('missing_terminal_confirmation_window', result.evidence_gaps)

    def test_expired_old_snapshot_does_not_double_count_the_own_purchase(self):
        rows = read_observations({'final_snapshots': [
            snapshot(3, 1_100_000),
            snapshot(0, 1_600_000, leader=True, own_offer=1_600_000, spend=1_700_000),
        ]})
        result = replay(rows, 'wait')
        self.assertEqual(result.cost, 100_000)
        self.assertEqual(result.rival_quote, 1_100_000)
        self.assertEqual(score(result, 1_650_000)['net'], -50_000)
        self.assertTrue(score(result, 1_650_000)['losing_win'])
        self.assertTrue(score(result, 1_650_000)['above_break_even'])

    def test_091256_last_quote_reproduces_exceeded_cap_without_filling_clock(self):
        data = {'final_snapshots': [
            snapshot(30, 0, cap=4_843_350, leader=True, spend=119_000),
            snapshot(6, 4_600_000, cap=4_843_350, spend=119_000, at='09:16:27.976'),
            snapshot(0, 4_600_000, cap=4_843_350, spend=119_000),
        ]}
        result = replay(read_observations(data), 'wait')
        self.assertEqual(terminal_quote(result), {
            'at': '09:16:27.976', 'seconds': 6, 'rival_quote': 4_600_000,
            'next_quote': 5_100_000, 'recorded_cap': 4_843_350,
            'reason': 'next_quote_above_cap', 'terminal_confirmation_window_observed': False,
        })
        self.assertEqual(result.decisions[1].reason, 'next_quote_above_cap')
        self.assertEqual(result.bids, ())
        self.assertIn('missing_terminal_confirmation_window', result.evidence_gaps)
        scored = score(result, 7_223_300)
        self.assertEqual(scored['terminal_next_quote_profit_space'], 2_004_300)
        self.assertTrue(scored['missed_profitable_quote'])
        self.assertFalse(scored['missed_profitable_quote_with_observed_window'])

    def test_capture_uses_confirmation_evidence_only_for_the_linked_target(self):
        rows = read_observations({
            'final_snapshots': [
                snapshot(8, 600_000, sequence=1, confirmation_window=False),
                snapshot(3, 1_100_000, sequence=2, confirmation_window=True),
                snapshot(2, 1_100_000, sequence=3, confirmation_window=True),
            ],
            'final_decisions': [
                {'snapshot_sequence': 1, 'target': 1_100_000, 'can_confirm': False, 'reason': 'before_window'},
                {'snapshot_sequence': 2, 'target': 1_600_000, 'can_confirm': False, 'reason': 'unstable_draft'},
                {'snapshot_sequence': 2, 'target': 2_100_000, 'can_confirm': True},
                {'snapshot_sequence': 3, 'target': 1_600_000, 'can_confirm': True, 'reason': 'ready'},
            ],
        })
        waited = replay(rows, 'wait')
        self.assertEqual(waited.bids, (1_600_000,))
        self.assertEqual(waited.decisions[1].reason, 'confirmation_unavailable')
        self.assertEqual(waited.decisions[1].recorded_reason, 'unstable_draft')
        self.assertTrue(waited.decisions[2].confirmation_window)
        self.assertTrue(waited.decisions[2].confirmation_readiness)
        self.assertEqual(waited.decisions[2].recorded_reason, 'ready')
        self.assertEqual(waited.evidence_gaps, ())
        immediate = replay(rows, 'immediate')
        self.assertEqual(immediate.bids, (1_100_000,))
        self.assertIn('confirmation_readiness_unverified', immediate.evidence_gaps)

    def test_unknown_leader_and_missing_active_spend_cannot_produce_scored_win(self):
        rows = read_observations({'final_snapshots': [
            snapshot(2, 600_000, spend=None), snapshot(1, 1_100_000, leader=None, spend=None),
        ]})
        result = replay(rows, 'wait')
        self.assertEqual(result.decisions[-1].reason, 'quote_unreadable')
        self.assertIn('missing_terminal_market_quote', result.evidence_gaps)
        self.assertIsNone(score(result, 5_000_000))

    def test_settlement_can_change_the_score_but_cannot_change_the_decisions(self):
        match_id = '20261210_000000'
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / 'matches').mkdir()
            (data_dir / 'settlements').mkdir()
            payload = {'final_snapshots': [snapshot(3, 1_100_000)]}
            outputs = []
            for value in (1_500_000, 3_000_000):
                label = {'blind_box_value': value, 'reconciled': True, 'residual': 0}
                payload['settlement'] = {'ready': True, **label}
                (data_dir / 'matches' / f'{match_id}.json').write_text(json.dumps(payload), encoding='utf-8')
                (data_dir / 'settlements' / 'dataset.jsonl').write_text(
                    json.dumps({'stamp': match_id, **label}), encoding='utf-8',
                )
                outputs.append(evaluate(data_dir, match_id)['matches'][match_id]['policies']['wait'])
        self.assertEqual(outputs[0]['decisions'], outputs[1]['decisions'])
        self.assertEqual(outputs[0]['bids'], outputs[1]['bids'])
        self.assertTrue(outputs[0]['conditional_score']['losing_win'])
        self.assertFalse(outputs[1]['conditional_score']['losing_win'])


if __name__ == '__main__':
    unittest.main()
