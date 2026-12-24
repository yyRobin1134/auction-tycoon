import json
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.tier_completion import (
    estimate, estimate_pooled, feasible_counts, final_trial, load, load_pooled,
    marker_penalty, refine_weights,
)
from tools.check_tier_trials import pair
from tools.train_pooled_tier import pooled_mass
from tools.evaluate_completion import run


class PooledTierTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=10, screen_sequence=101, round_no=2, seconds=3,
                          board=[dict(row=0, col=0, grade='A', cells=1, width=1, height=1),
                                 dict(row=7, col=0, grade='S', highest_quality=True)],
                          terminal_shadow=dict(aa63=6100000, aa68=6300000), facts=[],
                          rival_highest_seen=6600000)

    def test_pool_normalized_per_shape_and_positive_for_unseen(self):
        model = load_pooled()
        self.assertTrue(model.pooled)
        self.assertFalse(load().pooled)
        counts = np.zeros_like(model.mass)
        counts[2, 1, 0] = 8
        for mass in (model.mass, pooled_mass(model, counts)):
            self.assertTrue(np.all(mass > 0))
            for k in np.unique(model.shapes):
                np.testing.assert_allclose(mass[:, :, model.shapes == k].sum(axis=2), 1)
        with self.assertRaises(ValueError):
            pooled_mass(model, counts, 0.)

    def test_precision_timestamp_ambiguity_and_rounding(self):
        fact = dict(scope='category', group='日用服饰', metric='per_item', value=61273)
        readings = [dict(first_screen_sequence=15, raw_token='61,272.73'),
                    dict(first_screen_sequence=16, raw_token='61,273')]
        meta = {'category|日用服饰|per_item': {'61273': readings}}
        self.assertIsNone(feasible_counts(fact, meta, 14))
        possible = feasible_counts(fact, meta, 15)
        self.assertTrue(possible[11])
        self.assertFalse(possible[10])
        self.assertFalse(possible[0])
        self.assertIsNone(feasible_counts(fact, meta, 16))
        self.assertIsNone(feasible_counts(fact, meta, None))

    def test_tied_max_and_low_support(self):
        values = np.array([[10, 10], [4, 8]])
        marked = np.array([[10, 0], [4, 0]])
        np.testing.assert_array_equal(marker_penalty(marked, values), [0, 4])
        log = np.zeros(40)
        # One surviving draw must not drive the correction.
        np.testing.assert_array_equal(refine_weights(log, np.r_[0., np.full(39, 100)]), log)
        self.assertLess(refine_weights(log, np.r_[1., np.zeros(39)])[0], 0)

    def test_candidate_matches_baseline_and_ignores_later_frame(self):
        before = json.dumps(self.frame)
        prior = estimate(load(), self.frame, 512)
        live = estimate_pooled(load_pooled(), self.frame, prior, {}, 512)
        self.assertEqual(live['weight'], .75)
        self.assertEqual(live['aa71_base'], prior['aa70'])
        self.assertEqual(live['anchor'], 6300000)
        self.assertEqual(json.dumps(self.frame), before)
        fake = dict(self.frame, settlement={'blind_box_value': 10000000}, actual=99)
        self.assertEqual(live, estimate_pooled(load_pooled(), fake, prior, {}, 512))
        with self.assertRaises(ValueError):
            estimate_pooled(load_pooled(), fake, dict(prior, sequence=9), {}, 512)
        with patch('auction_tycoon.tier_completion.load_pooled', side_effect=FileNotFoundError):
            self.assertIn('aa70', final_trial([self.frame]))
        result = final_trial([self.frame, dict(self.frame, seconds=0, sequence=11)])
        self.assertEqual(result['pooled']['sequence'], 10)
        self.assertEqual(result['pooled']['aa71_base'], result['aa70'])
        json.dumps(result, allow_nan=False)

    def test_missing_marker_thin_board_and_normal_final(self):
        thin = dict(self.frame, board=[dict(row=2, col=1, grade='A')])
        for rnd, weight in [(2, .30), (4, .50)]:
            frame = dict(thin, round_no=rnd)
            prev = estimate(load(), frame, 512)
            trial = estimate_pooled(load_pooled(), frame, prev, {}, 512)
            self.assertEqual(trial['weight'], weight)
            if rnd == 4:
                self.assertEqual(trial['anchor'], prev['aa70'])
        self.assertFalse(estimate_pooled(load_pooled(), dict(thin, seconds=0), {}, {}, 512))

    def test_no_temporal_overlap_and_skipped_pairs(self):
        model = load_pooled()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            run(load(), dict(trained_through='0'), [dict(stamp=model.through)], 32, 12, model)
        record = dict(items=[dict(row=0, col=0, price=6200000)], blind_box_value=6200000)
        trial = dict(sequence=10, aa70=6400000, aa70_base=6300000, through='a')
        payload = dict(plugin_version='1.2.57', final_snapshots=[self.frame], tier_trial=trial)
        def check():
            return pair(payload, record, 'b', old_cutoff='a', pooled=True)
        self.assertEqual(check()[1:5], [6400000, 6400000, True, False])
        trial['pooled'] = dict(through='b', sequence=10, aa71_base=6400000, aa71=6500000)
        self.assertEqual(check()[1:5], [6400000, 6500000, True, True])
        trial['pooled']['aa71_base'] = 0
        self.assertEqual(check(), 'mismatch')
