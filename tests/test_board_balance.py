import json
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.board_balance import (
    BoardBalance, FEATURES, board_features, hidden_premium, load_balance, menu_evidence, offered_z,
)
from auction_tycoon.tier_completion import final_trial, load_placement
from tools.check_tier_trials import pair
from tools.evaluate_completion import card_available
from tools.train_board_balance import examples, optimize, synthetic, round_two_tilt
from tools.train_hidden_tail import live_card


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(sequence=9, round_no=2, seconds=3, rival_highest_seen=5_600_000,
                          terminal_shadow=dict(aa68=6_250_000),
                          facts=[dict(scope='category', group=group, metric='complete', value=1)
                                 for group in ('工业物资', '音像文件')],
                          board=[dict(row=0, col=0, grade='A'), dict(row=8, col=2, grade='S')])

    def test_features_are_invariant_to_zero_padding(self):
        items = np.array([[5, 2, 4, 1_200_000], [1, 4, 1, 300]])
        slots = np.array([[1, 2, 2, 2, 2], [2, 2, 0, 0, 0]])
        matrix = board_features(items, slots, 6.)
        self.assertEqual(matrix.shape, (2, FEATURES))
        np.testing.assert_allclose(matrix, board_features(items, np.pad(slots, [(0, 0), (0, 7)]), 6.))
        np.testing.assert_array_equal(matrix[:, 13], [1., 0.])
        np.testing.assert_allclose(matrix[:, 14], np.log1p([4, 2]))

    def test_hidden_premium_excludes_visible_anchors_padding_and_exact_million(self):
        items = np.array([[5, 2, 1, 1_200_000], [4, 3, 2, 1_000_000]])
        sim = dict(slots=np.array([[1, 2, 0], [2, 1, 0], [2, 2, 0]]),
                   anchors=np.array([[0, 12, -1], [0, 12, -1], [0, 12, -1]]))
        unseen = hidden_premium(items, sim, [dict(row=0, col=0, width=None)])
        np.testing.assert_array_equal(unseen, [False, True, False])

    def test_cutoff_catalog_and_training_labels(self):
        model = load_balance()
        with self.assertRaises(ValueError):
            BoardBalance(model.sampler, model.sequence,
                         dict(through=model.through, coef=model.coef, items=model.sampler.items[::-1],
                              shapes=model.sampler.shapes))
        with self.assertRaises(ValueError):
            list(examples(model.sampler, model.sequence, [dict(stamp='future')]))
        with self.assertRaises(ValueError):
            list(synthetic([]))
        logits = np.array([[0., 0., -np.inf]])
        features = np.zeros((1, 3, FEATURES))
        features[0, :, 0] = [0., 1., 10.]
        coef = optimize(logits, features, np.array([[3., 8., 8.]]), np.array([8.]))
        self.assertGreater(coef[0], 0.)
        np.testing.assert_array_equal(coef[1:], 0.)
        with self.assertRaises(ValueError):
            optimize(logits, features, np.array([[3., 8., 8.]]), np.array([8.]), ridge=0.)

    def test_tilt_tracks_early_selection_and_is_bounded(self):
        records = [dict(actual=5_000_000, rounds=4), dict(actual=7_000_000, rounds=2)]
        self.assertEqual(round_two_tilt(records), .15)
        self.assertAlmostEqual(round_two_tilt([dict(t, rounds=2) for t in records]), 0.)
        with self.assertRaises(ValueError):
            round_two_tilt(records[:1])

    def test_unpurchased_available_card_only_and_explicit_clues_take_priority(self):
        title = '所有Z级藏品的总数量为？件'
        card = dict(text=title, status='available', price=6000, highest=0)
        event = dict(round_no=1, phase='clue', cards=[card])
        self.assertTrue(offered_z([event], 2))
        for change in (dict(status='disabled'), dict(highest=6000), dict(text='未知Z级')):
            self.assertFalse(offered_z([dict(event, cards=[dict(card, **change)])], 2))
        self.assertFalse(offered_z([dict(event, round_no=3)], 2))
        self.assertFalse(offered_z([dict(event, phase='final')], 2))
        timed = dict(self.frame, at='00:00:12.100')
        self.assertTrue(live_card([dict(event, at='23:59:01.002')], timed))
        self.assertFalse(live_card([dict(event, at='00:00:13.000')], timed))
        self.assertFalse(live_card([dict(event, at='invalid')], timed))
        self.assertTrue(card_available(dict(f=self.frame, menu=[[1, 'buy', [[title, 6000]]]])))
        f = dict(self.frame, z_card_offered=True)
        self.assertTrue(menu_evidence(f))
        self.assertFalse(menu_evidence(dict(f, board=[dict(grade='Z')])))
        self.assertFalse(menu_evidence(dict(f, facts=[dict(scope='grade', group='Z', metric='count', value=0)])))
        self.assertFalse(menu_evidence(dict(f, facts=[dict(scope='grade', group='S', metric='highest_grade')])))

    def test_support_and_frame_checks(self):
        sampler = load_placement()
        balance = load_balance()
        simulation = {}
        sampler.complete(self.frame, 512, 71, simulation=simulation)
        prev = dict(samples=512, sequence=9, through=balance.through, aa73=5_000_000)
        trial = balance.estimate(prev, simulation, self.frame)
        self.assertEqual(trial['aa74_base'], prev['aa73'])
        self.assertLessEqual(trial['weight'], .7)
        self.assertFalse(balance.estimate(prev, simulation, dict(self.frame, facts=[])))
        self.assertFalse(balance.estimate(prev, simulation, dict(self.frame, seconds=0)))
        with self.assertRaises(ValueError):
            balance.estimate(dict(prev, sequence=10), simulation, self.frame)
        simulation['logits'][:] = -np.inf
        self.assertFalse(balance.estimate(prev, simulation, self.frame))
        simulation['logits'][0] = 0.
        self.assertFalse(balance.estimate(prev, simulation, self.frame))

    def test_same_positive_frame_and_round_specific_fallback(self):
        record = dict(items=[], blind_box_value=7_900_000)
        for stage, key, name in [(2, 'sequence_price', 'aa73'), (3, 'sequence_price', 'aa73'),
                                 (4, 'pooled', 'aa71')]:
            f = dict(self.frame, round_no=stage, z_card_offered=True)
            later = dict(f, seconds=0, sequence=11, actual=11_900_000, board=[])
            trial = final_trial([f, later])
            json.dumps(trial, allow_nan=False)
            result = trial['board_balance']
            self.assertEqual(result['aa74_base'], trial[key][name])
            self.assertEqual(result['sequence'], 9)
            self.assertTrue(result['z_card_used'])
            self.assertTrue(0 <= result['p_hidden_over_1m'] <= 1)
            data = dict(plugin_version='1.2.60', final_snapshots=[f, later], tier_trial=trial)

            def check():
                return pair(data, record, load_balance().through, balance=True, old_cutoff=trial['through'])

            self.assertEqual(check()[1:5], [trial[key][name], result['aa74'], stage < 4, True])
            result['sequence'] = -1
            self.assertEqual(check(), 'mismatch')
            trial.pop('board_balance')
            self.assertEqual(check()[1:5], [trial[key][name]]*2+[stage < 4, False])
            with patch('auction_tycoon.tier_completion.load_balance', side_effect=FileNotFoundError):
                self.assertEqual(final_trial([dict(f, actual=3_100_000)]), trial)
