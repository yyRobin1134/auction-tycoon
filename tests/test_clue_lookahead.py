from dataclasses import replace
import unittest

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import Fact
from auction_tycoon.strategy import Clue, ENTRY_FEE, STARTING_BID
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import _expected_windows, _later_opportunities


class TestClueLookahead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        # Real opening layout. Replace the original B-area card with the issue's average.
        layout = [(0, 0, 4, 3, 'Z'), (0, 8, 2, 2, 'S'), (1, 6, 2, 2, 'Z'),
                  (2, 10, 2, 2, 'S'), (6, 10, 1, 1, 'A'), (7, 4, 2, 2, 'S'),
                  (8, 3, 1, 2, 'S'), (8, 8, 1, 1, 'A'), (8, 9, 2, 1, 'S'),
                  (9, 2, 1, 1, 'S'), (9, 4, 1, 1, 'S')]
        cls.board = tuple(BoardItem(r, c, w, h, w*h, grade, '音像文件',
                          tuple((r+i, c+j) for i in range(h) for j in range(w)), True)
                          for r, c, w, h, grade in layout)
        cls.avg = Clue(2, '所有藏品占格每格的均价为', 6000, (0, 0))

    def plan(self, cards, facts=(), remaining=100000, phase='buy', round_no=1, **kwargs):
        dist = simulate_board_scenarios(self.board, facts, self.catalog)
        value = summarize_distribution(dist)
        return select_clue_plan(cards, cards, value.cells, self.board, facts, value, dist,
                                self.catalog, remaining, 100000, phase=phase, round_no=round_no,
                                decision_cost=ENTRY_FEE, **kwargs)

    def test_issue_four(self):
        for suffix in ('', '和品类', '和品质'):
            cards = (Clue(0, '所有s级藏品的总数量为?件', 6000, (0, 0)),
                     Clue(1, '随机显示4件藏品的轮廓'+suffix, 6000, (0, 0)), self.avg)
            for phase in ('buy', 'clue'):
                plan = self.plan(cards, phase=phase)
                self.assertEqual(plan.chosen, self.avg)
                self.assertGreater(plan.voi_evals[2].forward_bonus, 0)
                self.assertEqual(plan.voi_ranking[0]['slot'], 2)

    def test_four_round_horizon_and_budget(self):
        for stage in range(1, 5):
            for phase in ('buy', 'clue'):
                n = _later_opportunities(stage, phase, 100000)
                self.assertEqual(n, 2*(4-stage) + (phase == 'buy'))
                self.assertLessEqual(_expected_windows(stage, phase, n), n)
        self.assertLess(_expected_windows(2, 'clue', 4), 4)
        self.assertEqual(_later_opportunities(1, 'buy', 5999), 0)
        self.assertEqual(_later_opportunities(1, 'buy', 6000), 1)
        for phase, remaining, windows in [('buy', 12000, 1), ('buy', 11999, 0), ('clue', 100000, 0)]:
            plan = self.plan((self.avg,), remaining=remaining, round_no=4, phase=phase)
            self.assertEqual(plan.voi_evals[2].later_opportunities, windows)
            self.assertEqual(plan.chosen, self.avg)

    def test_exclusions(self):
        for fact in (Fact('all', '', 'per_cell', 50924), Fact('all', '', 'total', 6000000)):
            self.assertIsNone(self.plan((self.avg,), (fact,)).chosen)
        self.assertIsNone(self.plan((self.avg,), remaining=5999).chosen)
        self.assertIsNone(self.plan((self.avg,), bid_balance=STARTING_BID+5999).chosen)
        self.assertIsNone(self.plan((replace(self.avg, price=50000),)).chosen)

    def test_empty_opening_is_not_a_known_box(self):
        self.board = ()
        self.assertEqual(self.plan((self.avg,)).chosen, self.avg)

    def test_similar_questions_and_redundancy(self):
        for title in ('所有藏品的单格均价为', '所有藏品的平均单件价值为', '所有藏品的总价值为'):
            card = replace(self.avg, text=title)
            plan = self.plan((card,))
            self.assertEqual(plan.chosen, card)
            self.assertGreater(plan.voi_evals[2].forward_bonus, 0)
        same = replace(self.avg, text='所有藏品的单格均价为')
        self.assertIsNone(self.plan((same,), (Fact('all', '', 'per_cell', 50924),)).chosen)
        weak = replace(self.avg, text='所有s级藏品的总占格数为?格')
        self.assertIsNone(self.plan((weak,)).chosen)

    def test_later_coverage_does_not_discount_exact_total(self):
        total = replace(self.avg, text='所有藏品的总价值为')
        buy = self.plan((total,), round_no=1).voi_evals[2]
        final = self.plan((total,), round_no=4, phase='clue').voi_evals[2]
        self.assertEqual(buy.voi, final.voi)
        opening = self.plan((self.avg,)).voi_evals[2]
        closing = self.plan((self.avg,), round_no=4, phase='clue').voi_evals[2]
        self.assertEqual(opening.valuation_error_reduction, closing.valuation_error_reduction)
        self.assertLess(opening.forward_bonus, closing.forward_bonus)

    def test_raise_counts_existing_reservation_once(self):
        card = replace(self.avg, price=9000, highest=8000)
        plan = self.plan((card,), remaining=3000, phase='clue', tracked_slot=2, reserved=6000)
        self.assertEqual(plan.chosen, card)
        self.assertEqual(plan.voi_evals[2].later_opportunities, 0)
        self.assertIsNone(self.plan((card,), remaining=2999, phase='clue',
                                    tracked_slot=2, reserved=6000).chosen)
