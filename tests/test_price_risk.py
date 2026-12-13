from dataclasses import replace
import unittest
import numpy as np

from auction_tycoon.board import BoardItem
from auction_tycoon.valuation import (Collectible, load_catalog, locked_size_total,
                                      repeat_price_guard, simulate_board_scenarios)


class TestPriceRisk(unittest.TestCase):
    def test_locked_total_only_if_no_legal_extra_shape(self):
        catalog = (Collectible('A', 'x', 2, 3, 6, 100), Collectible('A', 'x', 2, 3, 6, 150))
        board = [BoardItem(0, c, 2, 3, 6, 'A', 'x',
                           tuple((r, i) for r in range(3) for i in (c, c+1)), True) for c in (0, 2)]
        occupied = frozenset((i,j) for i in range(10) for j in range(12) if i != 9)
        self.assertEqual(locked_size_total(board, catalog, 6, 125, occupied), 250)
        self.assertIsNone(locked_size_total(board, catalog, 6, 126, occupied))
        self.assertIsNone(locked_size_total(board, catalog, 6, 125, frozenset()))
        extra = catalog + (Collectible('A', 'x', 1, 6, 6, 100),)
        self.assertIsNone(locked_size_total(board, extra, 6, 125, occupied))
        dashed = BoardItem(8, 6, None, None, None, 'A', 'x', ((8, 6),), False)
        self.assertIsNone(locked_size_total(board+[dashed], catalog, 6, 125, occupied))

    def test_repeated_wide_prices_require_two_uncertain_items(self):
        board = tuple(BoardItem(0, c, 1, 1, 1, 'S', '收藏纪念', ((0, c),), True) for c in range(3))
        dist = simulate_board_scenarios(board, (), load_catalog())
        dist = replace(dist, projected=dist.corrected.sum(axis=1), supported=dist.corrected.sum(axis=1))
        display, bid = repeat_price_guard(dist)
        self.assertLessEqual(bid, display)
        self.assertLess(display, np.median(dist.projected))
        fixed = tuple(replace(j, exact_price=60000) for j in board[:2]) + board[2:]
        self.assertIsNone(repeat_price_guard(replace(dist, sampled=fixed)))
        self.assertIsNone(repeat_price_guard(replace(dist, corrected=np.full_like(dist.corrected, 60000))))

    def test_cap_never_raises_or_overrides_exact_total(self):
        from types import SimpleNamespace
        from auction_tycoon.app import AuctionApp
        from auction_tycoon.strategy import Evidence, Limits
        view = SimpleNamespace(evidence=Evidence(), balance=10_000_000)
        app = SimpleNamespace(limits=Limits(profit=500_000), _final_bid_cap=lambda *args: 5_100_000,
                              _repeat_guard=lambda: (5_974_603, 4_757_401))
        self.assertEqual(AuctionApp._effective_final_cap(app, view, 121_000), 4_136_401)
        view.evidence = Evidence(whole_total=6_000_000)
        self.assertEqual(AuctionApp._effective_final_cap(app, view, 121_000), 5_100_000)
        view.evidence = Evidence()
        app._final_bid_cap = lambda *args: 0
        self.assertEqual(AuctionApp._effective_final_cap(app, view, 121_000), 0)

    def test_missing_z_requires_multiple_unlocated_items(self):
        from auction_tycoon.facts import Fact
        from auction_tycoon.valuation import missing_z_display_floor
        cat = load_catalog()
        item = BoardItem(0, 0, 1, 1, 1, 'Z', '日用服饰', ((0, 0),), True)
        def floor(cells, board=(item,)):
            dist = simulate_board_scenarios(board, (Fact('grade', 'Z', 'cells', cells),), cat)
            return missing_z_display_floor(dist, cat)
        self.assertGreater(floor(4), 0)
        self.assertIsNone(floor(3))
        self.assertIsNone(floor(1))
        self.assertIsNone(floor(4, (replace(item, grade=None),)))
        self.assertIsNone(floor(200))
