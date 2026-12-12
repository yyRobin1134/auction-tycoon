from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import Fact
from auction_tycoon.strategy import Clue, STARTING_BID, clue_rejection
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import VoiEvaluation, _valuation_gain_cv, build_voi_context, evaluate_clue_voi


class TestClueDualScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.board = (BoardItem(0, 0, 1, 2, 2, 'S', None, ((0, 0), (1, 0)), True, False),)
        cls.dist = simulate_board_scenarios(cls.board, (), cls.catalog)
        cls.value = summarize_distribution(cls.dist)

    def test_valuation_score_is_available_without_an_affordable_bid(self):
        title = '所有S级藏品的平均单件价值为?'
        context = build_voi_context(self.dist, self.catalog, bid_ceiling=STARTING_BID - 1)
        values = np.repeat([3_000_000.0, 7_000_000.0], len(context.values) // 2)
        context = replace(context, values=values, weights=np.ones_like(values))
        keys = [0 if value < 5_000_000 else 1 for value in values]
        with patch('auction_tycoon.voi._partition_keys_for_clue', return_value=(keys, 'grade_S_per_item', True)):
            result = evaluate_clue_voi(title, 6_000, self.dist, self.board, (), self.catalog, context=context)
        self.assertEqual(result.kind, 'bid_unactionable')
        self.assertEqual((result.voi, result.net_value), (0, -6_000))
        self.assertEqual(result.valuation_error_reduction, 2_000_000)

    def test_noisy_answer_draw_is_unobserved(self):
        context = build_voi_context(self.dist, self.catalog)
        values = np.repeat([3_000_000.0, 7_000_000.0], len(context.values) // 2)
        context = replace(context, values=values, weights=np.ones_like(values))
        separating_answer = [0 if value < 5_000_000 else 1 for value in values]
        inverse = [1 - answer for answer in separating_answer]
        self.assertEqual(_valuation_gain_cv(context, separating_answer), 2_000_000)
        self.assertEqual(_valuation_gain_cv(context, [separating_answer, inverse]), 0)

    def test_one_reference_and_one_executable_limit_for_buy_and_raise(self):
        card = Clue(0, '随机1件最高品质藏品的占格数为?格', 6_000, (0, 0))
        score = VoiEvaluation(card.text, 'highest_grade_cells', 6_661, 661, 'VOI 6,661')
        with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value={card.slot: score}):
            plan = select_clue_plan((card,), (card,), self.dist.cells, self.board, (), self.value,
                                    self.dist, self.catalog, 10_000, 100_000, round_no=1, phase='clue')
            raise_card = replace(card, price=9_000, highest=6_000)
            follow = select_clue_plan((raise_card,), (raise_card,), self.dist.cells, self.board, (), self.value,
                                      self.dist, self.catalog, 5_000, 100_000, raise_card.slot, 3_000,
                                      round_no=1, phase='clue')
        self.assertEqual(plan.chosen, card)
        self.assertEqual(plan.price_limits[card.text], 6_661)
        self.assertEqual(plan.voi_ranking[0]['legacy_reference_limit'], 5_000)
        self.assertEqual(plan.voi_ranking[0]['execution_limit'], 6_661)
        reason = plan.assessments[card.text][1]
        self.assertIn('规则参考限价 5,000', reason)
        self.assertIn('执行限价 6,661', reason)
        self.assertEqual(reason.count('执行限价'), 1)
        self.assertIsNone(follow.chosen)
        self.assertEqual(follow.price_limits[card.text], 6_661)
        self.assertEqual(follow.voi_ranking[0]['execution_limit'], 6_661)
        self.assertEqual(clue_rejection(raise_card, follow.priorities[card.text], follow.price_limits[card.text],
                                        5_000, 100_000, raise_card.slot, 3_000), '超过信息限价')

    def test_fallback_budget_and_known_scores(self):
        revealed = Clue(0, '所有S级藏品的总数量为?件', 6_000, (0, 0))
        fact = Fact('grade', 'S', 'count', 4)
        result = evaluate_clue_voi(revealed.text, revealed.price, self.dist, self.board, (fact,), self.catalog)
        self.assertEqual(result.valuation_error_reduction, 0)

        card = Clue(0, '随机1件最高品质藏品的占格数为?格', 4_000, (0, 0))
        plan = select_clue_plan((card,), (card,), self.dist.cells, self.board, (), self.value,
                                None, self.catalog, 3_000, 100_000)
        self.assertIsNone(plan.chosen)
        ranking = plan.legacy_ranking[0]
        self.assertEqual(ranking['legacy_reference_limit'], 5_000)
        self.assertEqual(ranking['policy_limit'], 5_000)
        self.assertEqual(ranking['budget_limit'], 3_000)
        self.assertEqual(ranking['execution_limit'], 3_000)
        self.assertIn('执行限价 3,000', plan.assessments[card.text][1])

    def test_valuation_gain_cannot_raise_purchase_or_ranking(self):
        preferred = Clue(0, '所有Z级藏品的总价值为?', 6_000, (0, 0))
        high_gain = Clue(1, '所有S级藏品的平均单件价值为?', 6_000, (0, 0))
        cards = (preferred, high_gain)
        scores = {
            preferred.slot: VoiEvaluation(preferred.text, 'grade_Z_total', 8_000, 2_000, 'VOI 8,000'),
            high_gain.slot: VoiEvaluation(high_gain.text, 'grade_S_per_item', 0, -6_000, 'VOI 0',
                                           valuation_error_reduction=900_000),
        }
        with patch('auction_tycoon.clue_policy.rank_clues_by_voi', return_value=scores):
            plan = select_clue_plan(cards, cards, self.dist.cells, self.board, (), self.value,
                                    self.dist, self.catalog, 100_000, 100_000, round_no=2, phase='buy')
        self.assertEqual(plan.chosen, preferred)
        self.assertEqual(plan.voi_ranking[1]['valuation_error_reduction'], 900_000)
        self.assertEqual(plan.voi_ranking[1]['execution_limit'], 0)


if __name__ == '__main__':
    unittest.main()
