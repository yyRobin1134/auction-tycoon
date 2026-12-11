from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.simulator import BacktestCase, ev_optimal_bid_cap, load_recorded_matches, simulate_case
from auction_tycoon.strategy import ENTRY_FEE, STARTING_BID, next_bid, scenario_bid_prices, scenario_rival_quotes
from auction_tycoon.valuation import BoardValue, load_catalog, simulate_board_scenarios
from auction_tycoon.voi import VOI_BID_GRID, _pnl_matrix


class TestDecisionPrices(unittest.TestCase):
    def test_live_next_bid_respects_current_leader_and_cap(self) -> None:
        self.assertEqual(next_bid(0, STARTING_BID, STARTING_BID, 5, 0), STARTING_BID)
        self.assertIsNone(next_bid(None, STARTING_BID, 4_100_000, 5, None))
        self.assertIsNone(next_bid(3_600_000, STARTING_BID, 4_100_000, 5, 3_600_000))
        self.assertIsNone(next_bid(3_600_000, STARTING_BID, 3_600_000, 5, None))
        self.assertEqual(next_bid(3_600_000, STARTING_BID, 4_100_000, 5, 3_100_000), 4_100_000)

    def test_scenario_quotes_floor_estimates_but_keep_the_actual_price(self) -> None:
        estimates = np.array([[0, 599_999], [3_600_000, 4_099_999]])
        np.testing.assert_array_equal(scenario_rival_quotes(estimates), [[0, 0], [3_600_000, 3_600_000]])
        np.testing.assert_array_equal(scenario_bid_prices(estimates), [[600_000, 600_000], [4_100_000, 4_100_000]])
        np.testing.assert_array_equal(scenario_bid_prices(estimates, rival_highest=3_700_000),
                                      [[4_200_000, 4_200_000], [4_200_000, 4_200_000]])

    def test_voi_pays_one_step_above_the_opponent(self) -> None:
        pnl = _pnl_matrix(np.array([6_000_000]), ENTRY_FEE, rival_quotes=(3_600_000,), rival_ratios=(0.60,))[0]
        self.assertEqual(pnl[VOI_BID_GRID == 3_600_000].item(), -100_000)
        self.assertEqual(pnl[VOI_BID_GRID == 4_100_000].item(), 1_800_000)
        no_rivals = _pnl_matrix(np.array([6_000_000]), ENTRY_FEE, rival_quotes=(0,), rival_ratios=(0,))[0]
        self.assertEqual(no_rivals[VOI_BID_GRID == STARTING_BID].item(), 5_300_000)

    def test_ev_cap_counts_only_affordable_winning_quotes(self) -> None:
        sampled = simulate_board_scenarios((), (), load_catalog())
        values = np.full_like(sampled.projected, 6_000_000)
        dist = replace(sampled, whole_value=None, projected=values, supported=values)
        rivals = {'rival_highest': 3_600_000, 'rival_spends': (3_600_000,), 'rival_ratios': (0.60,)}
        self.assertEqual(ev_optimal_bid_cap(dist, ENTRY_FEE, 3_600_000, **rivals), 0)
        self.assertEqual(ev_optimal_bid_cap(dist, ENTRY_FEE, 4_100_000, **rivals), 4_100_000)
        self.assertEqual(ev_optimal_bid_cap(dist, ENTRY_FEE, 4_100_000, estimate_ceiling=4_000_000, **rivals), 0)
        self.assertEqual(ev_optimal_bid_cap(dist, ENTRY_FEE, STARTING_BID, rival_spends=(0,), rival_ratios=(0,)),
                         STARTING_BID)

    def test_replay_uses_quote_for_wins_and_total_for_compensation(self) -> None:
        board = BoardValue(1, 1, 1, (), 6_000_000, 6_000_000, 6_000_000)
        case = BacktestCase('one-step', (), (), None, 0, 3_600_000, 6_000_000,
                            'lost', 3_745_000, 3_600_000, None, board_value=board)
        loss = simulate_case(case, ())
        self.assertEqual((loss.won, loss.clear_price, loss.pnl), (False, None, -100_000))
        win = simulate_case(replace(case, balance=4_100_000), ())
        self.assertEqual((win.won, win.clear_price, win.pnl), (True, 4_100_000, 1_800_000))

        historically_won = replace(case, balance=4_100_000, outcome='won', winner_spend=4_700_000)
        self.assertEqual(simulate_case(historically_won, ()).clear_price, 4_100_000)
        no_rivals = replace(case, balance=STARTING_BID, outcome='won', winner_spend=700_000, rival_max_bid=None)
        self.assertEqual(simulate_case(no_rivals, ()).clear_price, STARTING_BID)

        compensated = replace(case, actual=3_500_000, outcome='compensated')
        self.assertEqual(simulate_case(compensated, ()).pnl, -38_750)

    def test_old_snapshot_with_winning_payment_recovers_the_fees(self) -> None:
        payload = {
            'settlement': {'ready': True, 'blind_box_value': 6_000_000, 'outcome': 'won', 'winner_spend': 4_233_000},
            'rival_bids': [{'amount': 3_600_000}],
            'final_snapshots': [{'spend': 4_233_000, 'balance': 0, 'highest': 4_100_000,
                                 'own_offer': 4_100_000, 'leader_is_self': True}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            matches = Path(tmp)
            (matches / 'legacy.json').write_text(json.dumps(payload), encoding='utf-8')
            case, = load_recorded_matches(matches)
        self.assertEqual((case.spend, case.balance, case.rival_max_bid), (33_000, 0, 3_600_000))


if __name__ == '__main__':
    unittest.main()
