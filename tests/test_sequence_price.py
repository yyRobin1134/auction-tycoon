import json
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.sequence_price import SequencePrice, load_sequence
from auction_tycoon.tier_completion import final_trial, load_placement, load_pooled
from tools.check_tier_trials import pair
from tools.evaluate_completion import tail_errors
from tools.train_sequence_price import fit, likelihood


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=9, round_no=2, seconds=3, rival_highest_seen=5_600_000,
                          terminal_shadow=dict(aa68=6_250_000), facts=[],
                          board=[dict(row=0, col=0, grade='A'), dict(row=8, col=2, grade='S')])

    def test_rows_normalize_for_each_shape_and_incompatible_archive_fails(self):
        model = load_pooled()
        sequence = load_sequence()
        mass = np.exp(sequence.ratios.astype(float))*model.mass[:, :, None, None, :]
        for shape in np.unique(model.shapes):
            np.testing.assert_allclose(mass[..., model.shapes == shape].sum(-1), 1., atol=1e-6)
        with self.assertRaises(ValueError):
            SequencePrice(model, dict(log_ratio=sequence.ratios, through=model.through,
                                      items=model.items[::-1], shapes=model.shapes))
        with self.assertRaises(ValueError):
            fit(model, [dict(stamp='wrong')])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            likelihood(model, None, [dict(stamp=model.through)])

    def test_successor_never_wraps_or_crosses_candidates(self):
        model = load_sequence()
        slots = np.array([[1, 2, 0], [2, 1, 1], [2, 0, 0], [0, 0, 0]])
        positions = np.array([[0, 45, -1], [0, 54, 110], [0, -1, -1], [-1, -1, -1]])
        delta = model.correction(slots, positions)
        ratio, groups = model.ratios, model.groups
        self.assertAlmostEqual(delta[0], float(ratio[0, 0, 1, groups[2], 0])+float(ratio[0, 1, 0, 0, 1]))
        self.assertAlmostEqual(delta[1], float(ratio[1, 0, 1, groups[1], 1]) +
                               float(ratio[1, 2, 1, groups[1], 0])+float(ratio[1, 3, 0, 0, 0]))
        self.assertAlmostEqual(delta[2], ratio[2, 0, 0, 0, 1])
        self.assertEqual(delta[3], 0.)

    def test_tail_diagnostics_ignore_padding_and_ambiguous_labels(self):
        model = load_sequence()
        low = int(np.flatnonzero(model.groups == 1)[0])
        high = int(np.flatnonzero(model.groups == 3)[0])
        slots = np.array([[high, low, low, low, low, 0], [low, low, low, 0, 0, 0],
                          [low, low, low, low, high, 0]])
        np.testing.assert_array_equal(model.low_tail(slots), [True, False, False])
        record = dict(items=[dict(row=0, col=i, grade=g) for i, g in enumerate('ZBCBC')])
        trial = dict(p_low_tail_base=.5, p_low_tail=.75)
        self.assertEqual(tail_errors(trial, record), (.25, .0625))
        record['items'][-1]['ambiguous'] = True
        self.assertIsNone(tail_errors(trial, record))

    def test_same_samples_weak_support_and_no_future_fields(self):
        sampler = load_placement()
        simulation = {}
        raw = sampler.complete(self.frame, 512, 71)
        np.testing.assert_array_equal(raw, sampler.complete(self.frame, 512, 71, simulation=simulation))
        seq = load_sequence()
        prev = dict(samples=512, sequence=9, through=seq.through, aa72=5_000_000)
        trial = seq.estimate(prev, simulation)
        self.assertEqual(trial['aa73_base'], prev['aa72'])
        self.assertLessEqual(trial['weight'], .75)
        with self.assertRaises(ValueError):
            seq.estimate(dict(prev, sequence=10), simulation)
        with self.assertRaises(ValueError):
            seq.estimate(prev, dict(simulation, round_no=4))
        simulation['logits'][:] = -np.inf
        self.assertFalse(seq.estimate(prev, simulation))
        simulation['logits'][0] = 0.
        self.assertFalse(seq.estimate(prev, simulation))
        self.assertEqual(prev['aa72'], 5_000_000)

    def test_flush_pair_and_failure_isolation(self):
        frame = self.frame
        later = dict(frame, seconds=0, sequence=11, actual=11_900_000, board=[])
        baseline = final_trial([frame])
        trial = final_trial([dict(frame, actual=3_100_000, settlement={'value': 20}), later])
        self.assertEqual(baseline, trial)
        json.dumps(trial, allow_nan=False)
        seq = trial['sequence_price']
        self.assertEqual(seq['sequence'], frame['sequence'])
        self.assertEqual(seq['aa73_base'], trial['placement']['aa72'])
        record = dict(items=[], blind_box_value=7_900_000)
        data = dict(plugin_version='1.2.59', final_snapshots=[frame, later], tier_trial=trial)

        def check():
            return pair(data, record, load_sequence().through, sequence=True, old_cutoff=trial['through'])

        self.assertEqual(check()[1:5], [seq['aa73_base'], seq['aa73'], True, True])
        seq['aa73_base'] = 1
        self.assertEqual(check(), 'mismatch')
        trial.pop('sequence_price')
        baseline_value = trial['placement']['aa72']
        self.assertEqual(check()[1:5], [baseline_value, baseline_value, True, False])
        with patch('auction_tycoon.tier_completion.load_sequence', side_effect=FileNotFoundError):
            self.assertEqual(final_trial([frame]), trial)
        with patch('auction_tycoon.tier_completion.load_sequence') as loader:
            self.assertNotIn('sequence_price', final_trial([dict(frame, round_no=4)]))
            loader.assert_not_called()
