import unittest

import numpy as np

from tools.train_masked_price import adjust, descriptor, select, stage_of, tune


class MaskedPriceTests(unittest.TestCase):
    def test_unseen_slots_carry_no_position_signal(self):
        table = np.ones((4, 6, 7, 13, 5))
        visible = np.array([[[3, 2, 1, 0, 4], [0, 0, 0, 0, 1]]])
        complete = np.zeros((1, 6), dtype=bool)
        expected = descriptor(table, visible, complete)
        visible[0, 1, 4] = 8
        np.testing.assert_array_equal(expected, descriptor(table, visible, complete))

    def test_selection_discounts_duplicate_evidence(self):
        cov = np.array([[1., .99, 0], [.99, 1., 0], [0, 0, 1.]])
        effects = np.array([1., .99, .5])
        self.assertEqual(select(cov, effects, [0, 1, 2], 2), [0, 2])
        self.assertEqual(select(cov, effects, [], 2), [])
        self.assertEqual(cov[0, 0], 1.)

    def test_round_limits_and_exact_values(self):
        self.assertAlmostEqual(adjust(5, 10, 2, 1, .2), 6)
        self.assertAlmostEqual(adjust(5, 3, 4, 1, .08), 4.6)
        for stage in (3, None):
            self.assertEqual(adjust(5, 10, stage, 1, .2), 5)
        self.assertIsNone(stage_of(dict(round_no=2, facts=[], valuation={'whole_total':5000000})))
        self.assertIsNone(stage_of(dict(round_no=4, facts=[dict(scope='all',metric='per_cell')])))

    def test_parameter_choice_never_reads_later_answers(self):
        frames = [dict(round_no=2, facts=[])]*60
        base, sim = np.full(60, 5.), np.full(60, 8.)
        truth = np.full(60, 6.)
        params = tune(frames, base, sim, truth, 55)
        truth[55:] = 3.
        self.assertEqual(params, tune(frames, base, sim, truth, 55))
        self.assertEqual(params[2][1], .2)
