import json
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.tier_completion import (
    estimate_placement, final_trial, load_placement, load_pooled, placement_features, with_placement,
)
from tools.check_tier_trials import pair
from tools.train_placement import build, evidence_table


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(round_no=2, sequence=41, seconds=4, screen_sequence=51,
                          board=[dict(row=0, col=0, grade='A'), dict(row=8, col=2, grade='S')],
                          facts=[], terminal_shadow=dict(aa68=5_300_000), rival_highest_seen=5_600_000)

    def test_right_edge_and_neighbor_across_four_cells(self):
        # A 4x3 shape can see column 5, but cannot wrap into the next row.
        top = placement_features(0, 1 << 4, 8, 1, .5, .5)
        empty = placement_features(0, 0, 8, 1, .5, .5)
        self.assertNotEqual(top, empty)
        self.assertEqual(placement_features(8, 1 << 12, 8, 1, .5, .5),
                         placement_features(8, 0, 8, 1, .5, .5))

    def test_evidence_and_immutable_baseline(self):
        pooled = load_pooled()
        fitted = load_placement()
        self.assertIsNone(pooled.placement)
        self.assertIs(fitted.mass, pooled.mass)
        coef, evidence = fitted.placement
        np.testing.assert_allclose(evidence_table(pooled), evidence)
        np.testing.assert_allclose(evidence[0, 0, 0], 1)
        np.testing.assert_array_equal(evidence[63, 0, 0], 0)
        np.testing.assert_allclose(evidence[63, 0, 1], evidence[0, 0, 1])
        with self.assertRaises(ValueError):
            with_placement(pooled, dict(through='wrong', coef=coef, evidence=evidence))
        with self.assertRaises(ValueError):
            with_placement(pooled, dict(through=pooled.through, coef=coef[:-1], evidence=evidence))
        with self.assertRaises(ValueError):
            build(pooled, [dict(stamp=pooled.through)], [dict(stamp=pooled.through)])

    def test_early_only_ignores_settlement_and_shrinks_low_support(self):
        model = load_placement()
        previous = dict(sequence=41, aa71=5_000_000, through=model.through)
        def estimate(frame):
            return estimate_placement(model, frame, previous, None, samples=256)
        result = estimate(self.frame)
        self.assertTrue(result)
        self.assertEqual(result, estimate(dict(self.frame, settlement={'actual': 10_000_000})))
        self.assertFalse(estimate(dict(self.frame, seconds=0)))
        self.assertFalse(estimate(dict(self.frame, round_no=4)))
        self.assertFalse(estimate(dict(self.frame, valuation=dict(whole_total=6_000_000))))
        with self.assertRaises(ValueError):
            estimate(dict(self.frame, sequence=42))
        draws = np.array([6., 6., 1., .1, .1, 32., 1., 12., 1.])
        with patch.object(model, 'complete', return_value=draws):
            self.assertEqual(estimate(self.frame)['aa72'], 5_300_000)
            draws[5] = 2
            self.assertFalse(estimate(self.frame))

    def test_flush_and_prospective_pair(self):
        frame = self.frame
        trial = final_trial([frame, dict(frame, seconds=0, sequence=42)])
        json.dumps(trial, allow_nan=False)
        self.assertEqual(trial['placement']['sequence'], 41)
        self.assertEqual(trial['placement']['aa72_base'], trial['pooled']['aa71'])
        record = dict(items=[], blind_box_value=5_100_000)
        payload = dict(plugin_version='1.2.58', final_snapshots=[frame], tier_trial=trial)
        def check():
            return pair(payload, record, load_placement().through, placement=True,
                        old_cutoff=trial['through'])
        self.assertEqual(check()[1:5], [trial['pooled']['aa71'], trial['placement']['aa72'], True, True])
        trial['placement']['aa72_base'] = -1
        self.assertEqual(check(), 'mismatch')
        trial.pop('placement')
        trial.pop('sequence_price', None)
        self.assertEqual(check()[1:5], [trial['pooled']['aa71']]*2+[True, False])
        with patch('auction_tycoon.tier_completion.load_placement', side_effect=FileNotFoundError):
            self.assertEqual(final_trial([frame]), trial)
