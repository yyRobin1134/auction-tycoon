import json
import unittest

import numpy as np

from tools.auction_arena import (BASELINE, _RIVALS, _scenario, _simulate,
                                 evaluate_arena, train_arena, settle)
from auction_tycoon.strategy import MAX_FINAL_BIDS, BID_STEP, STARTING_BID


class ArenaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.values = rng.uniform(2e6, 8e6, 160)
        self.estimates = np.maximum(0, self.values[:, None] * rng.uniform(.7, 1.3, (160, 4)))
        self.costs = np.full(160, 100_000.)

    def test_deterministic_and_json_serializable(self):
        a = train_arena(self.values, self.estimates, self.costs, 7, generations=2)
        b = train_arena(self.values, self.estimates, self.costs, 7, generations=2)
        self.assertEqual(a, b)
        json.dumps(a, allow_nan=False)
        self.assertEqual(a['holdout']['baseline']['games'], 32)
        self.assertEqual(evaluate_arena(self.values, self.estimates, self.costs, BASELINE, 1)['mean_net_delta'], 0)

    def test_actions_prices_and_truth_only_at_settlement(self):
        scenario = _scenario(len(self.values), 2, _RIVALS)
        net, won, price, bids = _simulate(self.values, self.estimates, self.costs, BASELINE, scenario)
        net2, won2, price2, bids2 = _simulate(self.values * 2, self.estimates, self.costs, BASELINE, scenario)
        np.testing.assert_array_equal(won, won2)
        np.testing.assert_array_equal(price, price2)
        np.testing.assert_array_equal(bids, bids2)
        np.testing.assert_allclose((net2 - net)[won], self.values[won])
        self.assertLessEqual(bids.max(), MAX_FINAL_BIDS)
        self.assertTrue(np.all((price == 0) | ((price - STARTING_BID) % BID_STEP == 0)))
        np.testing.assert_allclose(net, settle(self.values, price, self.costs, won))

    def test_one_confirmation_per_quote(self):
        scenario = _scenario(1, 2, _RIVALS)
        scenario[2][:] = 3
        scenario[4][:] = 1
        scenario[4][0] = 0
        _, _, price, bids = _simulate(np.array([5e6]), np.full((1, 4), 10e6),
                                      np.zeros(1), dict(BASELINE, window=3), scenario)
        self.assertEqual(bids.sum(), 1)
        self.assertEqual(price[0], STARTING_BID)

    def test_compensation(self):
        self.assertEqual(settle(3199000, 5078000, 152000, False), 355750)
        self.assertEqual(settle(3199000, 5078000, 152000, True), -2031000)
        self.assertEqual(settle(4000000, 0, 100000, False), -100000)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_arena(self.values, self.estimates[:, :3], self.costs, BASELINE, 0)
        with self.assertRaises(ValueError):
            train_arena(self.values[:4], self.estimates[:4], self.costs[:4], 0)


if __name__ == '__main__':
    unittest.main()
