import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from auction_tycoon.app import AuctionApp
from auction_tycoon.residual_price import adjust, bid_signal


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.board = [NS(category='战术装备', grade='A', row=0, height=2, cells=4)] * 16
        self.dist = NS(whole_value=None, floor=0, weights=np.ones(1),
                       corrected=np.array([[300000]]), qualities=np.array([['Z']]))
        self.bounds = (100000, 8000000)

    def test_quotes_include_new_rival_once(self):
        bids = [dict(amount=2000000, seconds=13)]
        self.assertEqual(bid_signal(bids, 2500000, False, 12), (2, 1, 2000000))
        for own in (True, None):
            self.assertEqual(bid_signal(bids, 2500000, own, 8), (1, 0, 2000000))
        self.assertEqual(bid_signal(bids, 2000000, False, 10), (1, 0, 2000000))

    def test_skip_missing_and_exact(self):
        for board, bounds in ((self.board, None), (self.board*2, self.bounds)):
            self.assertEqual(adjust(4000000, board, self.dist, bounds, (1,0,0), {}), 4000000)
        self.dist.whole_value = 4000000
        self.assertEqual(adjust(4000000, self.board, self.dist, self.bounds, (1,0,0), {}), 4000000)

    def test_floor_and_limit(self):
        self.dist.floor = 3999999
        for board in (self.board, self.board[:2]):
            result = adjust(4000000, board, self.dist, self.bounds, (100,90,5000000))
            self.assertGreaterEqual(result, self.dist.floor)
            self.assertLess(result, 5140000)

    @patch('auction_tycoon.app.band_price', return_value=4000000)
    def test_cache_and_fallback(self, band):
        app = NS(board=self.board, scenario_dist=self.dist, catalog=None, recorder=NS(rival_bids=[]))
        view = NS(evidence=NS(display_range=self.bounds), highest=2000000, leader_is_self=False, seconds=12)
        for _ in range(2):
            AuctionApp._candidate_forecast(app, 4100000, view)
        self.assertEqual(band.call_count, 1)
        view.leader_is_self = True
        with patch('auction_tycoon.app.adjust', side_effect=ValueError), patch('auction_tycoon.app.log'):
            self.assertEqual(AuctionApp._candidate_forecast(app, 4100000, view), 4000000)
        self.assertEqual(band.call_count, 2)
