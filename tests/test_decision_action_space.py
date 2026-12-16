from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

import numpy as np

from test_1210_e1_to_e5 import _make_app

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import ClueSelectionPlan, select_clue_plan
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.screen import ClueCard, View
from auction_tycoon.strategy import ENTRY_FEE, Clue, Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import VoiEvaluation, _pnl_matrix, build_voi_context, evaluate_clue_voi


class TestDecisionActionSpace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.board = (BoardItem(0, 0, 2, 2, 4, 'S', None, ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),)
        cls.dist = simulate_board_scenarios(cls.board, (), cls.catalog)
        cls.title = '所有S级藏品的总占格数为?格'

    def scenario_context(self, bid_ceiling):
        values = np.repeat([3_000_000.0, 8_000_000.0], 100)
        pnl = _pnl_matrix(values, ENTRY_FEE, rival_quotes=(3_600_000,), rival_ratios=())
        ctx = build_voi_context(self.dist, self.catalog, bid_ceiling=bid_ceiling)
        return replace(ctx, values=values, weights=np.ones(len(values)), pnl=pnl)

    def test_ordinary_clue_voi_uses_the_same_affordable_actions_before_and_after(self):
        keys = [0] * 100 + [1] * 100
        with patch('auction_tycoon.voi._partition_keys_for_clue', return_value=(keys, 'grade_S_cells', True)):
            def estimate(cap):
                return evaluate_clue_voi(self.title, 6_000, self.dist, self.board, (), self.catalog,
                                         context=self.scenario_context(cap), round_no=3)
            self.assertEqual(estimate(600_000).voi, 0)
            self.assertEqual(estimate(3_600_000).voi, 0)
            self.assertGreater(estimate(4_100_000).net_value, 0)

    def test_clue_cash_is_reserved_before_computing_the_information_gain(self):
        keys = [0] * 100 + [1] * 100
        candidate = Clue(0, self.title, 6_000, (100, 100))
        value = summarize_distribution(self.dist)
        with patch('auction_tycoon.voi._partition_keys_for_clue', return_value=(keys, 'grade_S_cells', True)), \
                patch('auction_tycoon.voi.build_voi_context', return_value=self.scenario_context(4_100_000)):
            def plan(balance, cap):
                return select_clue_plan((candidate,), (candidate,), self.dist.cells, self.board, (), value,
                                        self.dist, self.catalog, 30_000, 100_000, round_no=3, phase='buy',
                                        bid_ceiling=cap, bid_balance=balance)
            poor = plan(4_100_000, 4_100_000)
            self.assertEqual(poor.voi_evals[0].voi, 0)
            self.assertIsNone(poor.chosen)
            constrained = plan(12_600_000, 600_000)
            self.assertEqual(constrained.voi_evals[0].voi, 0)
            self.assertIsNone(constrained.chosen)
            funded = plan(4_106_000, 4_100_000)
            self.assertGreater(funded.voi_evals[0].voi, candidate.price)
            self.assertEqual(funded.chosen, candidate)

    def test_hot_reload_with_previous_limits(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, _ = _make_app(self.catalog, Path(tmp))
            app.limits = SimpleNamespace(**{k:v for k,v in vars(app.limits).items()
                                           if k not in ('learned_clues', 'supplemental_bid')})
            app.last_phase, app.last_round_no, app.base_spend = 'buy', 1, 0
            view = View('buy', Evidence(), round_no=1, seconds=12, spend=0, balance=8000000,
                        clues=(Clue(0, self.title, 6000, (100, 100)),))
            app.handle_clue(view, view, monotonic())

    def test_rejected_raise_preserves_the_accepted_auction_action(self):
        with TemporaryDirectory() as tmp, patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, clicks = _make_app(self.catalog, Path(tmp))
            app.last_phase, app.last_round_no, app.base_spend = 'clue', 1, 6_000

            def frame(price, highest):
                candidate = Clue(0, self.title, price, (100, 100), highest)
                return View('clue', Evidence(), round_no=1, seconds=12, spend=6_000, balance=8_000_000,
                            clues=(candidate,))

            def choose(view, voi):
                clue = view.clues[0]
                evaluation = VoiEvaluation(self.title, 'grade_S_cells', voi, voi - clue.price, '测试')
                plan = ClueSelectionPlan(clue, {self.title: (2, '测试', voi)}, {0: evaluation},
                                         {self.title: 2}, {self.title: voi}, None, (), (), False)
                with patch('auction_tycoon.app.select_clue_plan', return_value=plan):
                    app.handle_clue(view, view, monotonic())

            choose(frame(10_000, 4_000), 35_000)
            first = app.clue_action_id
            choose(frame(16_000, 10_000), 48_000)
            raised = app.clue_action_id
            self.assertEqual(clicks, [(100, 100), (100, 100)])
            rejected = View('unknown', Evidence(), bid_rejected=True)
            app.handle_bid_rejection(rejected, None, monotonic())
            self.assertEqual(app.clue_action_id, first)

            settled = View('public', Evidence(), round_no=2, spend=16_000)
            app.update_phase(settled)
            app.settle_clue_reservation(settled, settled)
            self.assertEqual(app.recorder.clue_settlements[0]['action_id'], first)
            self.assertEqual(app.recorder.clue_settlements[0]['charged'], 10_000)
            states = {row['id']: (row['status'], row['voi']) for row in app.recorder.clue_actions}
            self.assertEqual(states, {first: ('won', 35_000), raised: ('rejected', 48_000)})


if __name__ == '__main__':
    unittest.main()
