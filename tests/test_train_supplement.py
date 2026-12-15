import unittest

import numpy as np

from tools.auction_arena import _scenario, _RIVALS
from tools.train_supplement import continuation, aggregate, ceiling


class SupplementSimulation(unittest.TestCase):
    def run_branch(self, remaining, limit, rival, window=2):
        scenario = _scenario(1, 42, _RIVALS)
        scenario[2][:] = 1
        scenario[4][:] = 0
        price, leader, bids = continuation(
            dict(highest=4100000, seconds=4, remaining=remaining), 9100000,
            np.zeros((1, 4)), np.array([[rival, 0, 0]]), scenario, window, limit)
        return price.item(), leader.item(), bids.item()

    def test_follow_and_reserve(self):
        self.assertEqual(self.run_branch(5, 0, 5100000, 0), (4100000, 1, 0))
        self.assertEqual(self.run_branch(5, 1, 5100000), (5100000, 1, 1))
        self.assertEqual(self.run_branch(5, 3, 5100000), (5600000, 0, 2))
        self.assertEqual(self.run_branch(2, 3, 5100000), (5100000, 1, 1))
        self.assertEqual(self.run_branch(5, 5, 9900000), (7100000, 1, 3))

    def test_guard_and_population(self):
        frame = dict(highest=4100000, seconds=3, remaining=4, cap=0, leader_is_self=False,
                     balance=9000000, spend=500000, hud=dict(prediction=9000000),
                     scenario_summary=dict(p10=8500000),
                     terminal_shadow=dict(aa60=6200000, aa60_sim=7900000))
        self.assertEqual(ceiling(frame, 500000), 4600000)
        self.assertEqual(ceiling(dict(frame, risk_prediction=0), 500000), 4100000)
        self.assertEqual(aggregate([dict(results={'p': dict(gain=200)})], 4)['p']['gain'], 50)
