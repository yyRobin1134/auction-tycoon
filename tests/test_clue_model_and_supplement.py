import unittest
from unittest.mock import patch

from auction_tycoon.clue_model import annotate, tie_score
from auction_tycoon.strategy import Limits, supplemental_quote
from tools.train_clue_model import examples


class TestSupplement(unittest.TestCase):
    def test_offer_guards(self):
        f = dict(cap=0, leader_is_self=False, highest=5600000, rival_highest_seen=5600000,
                 seconds=3, remaining=2, spend=106000, balance=10000000, own_offer=0,
                 terminal_shadow=dict(aa60=8500000, aa60_sim=9000000),
                 scenario_summary=dict(p10=8100000, unseen_z_mean=1000000), hud=dict(prediction=8800000))
        self.assertFalse(Limits().supplemental_bid)
        self.assertEqual(supplemental_quote(f, 500000), 6100000)
        self.assertIsNone(supplemental_quote(f, 2000000))
        for change in [dict(risk_prediction=6500000), dict(remaining=1), dict(balance=6000000), dict(leader_is_self=None),
                       dict(leader_is_self=True), dict(seconds=0), dict(seconds=6), dict(spend=None),
                       dict(own_offer=5600000), dict(cap=None), dict(cap=4500000),
                       dict(rival_highest_seen=6100000), dict(scenario_summary={}),
                       dict(terminal_shadow=dict(aa60=7000000, aa60_sim=9500000)),
                       dict(scenario_summary=dict(p10=7000000, unseen_z_mean=1000000))]:
            with self.subTest(change=change):
                self.assertIsNone(supplemental_quote(dict(f, **change), 500000))

    def test_clue_outcomes_and_model_fallback(self):
        action = dict(title='随机显示3件藏品的完整信息', offer=5000, phase='clue', round_no=1)
        data = dict(clue_actions=[dict(action, status=s) for s in
                                  ('won', 'lost', 'superseded', 'pending', 'rejected')])
        self.assertEqual([r[-1] for r in examples(data)], [1, 0, 0])
        cards = [dict(text=action['title'], price=5000, status=s) for s in ('available', 'sold')]
        annotate(cards, 1)
        self.assertEqual(round(cards[0]['win_at_offer'] * 100), tie_score(action['title'], 5000, 1))
        self.assertNotIn('win_at_offer', cards[1])
        with patch('auction_tycoon.clue_model.load_model', side_effect=OSError):
            self.assertEqual(tie_score('随机', 5000, 1), 0)

    def test_competing_offers_are_captured_at_selection_only(self):
        action = dict(title='随机显示3件藏品的完整信息', offer=10000, phase='clue', round_no=1,
                      status='won', at='13:00:02', slot=0, candidate_event_sequence=1)
        cards = [dict(slot=0, text=action['title'], price=10000, highest=5000, status='available'),
                 dict(slot=1, text='总价值', price=8000, highest=4000, status='available')]
        event = dict(at='13:00:01', cards=cards, selected_slot=0, sequence=1, phase='clue', round_no=1)
        data = dict(clue_events=[event, dict(event, sequence=2, at='13:00:03', cards=cards[:1])],
                    clue_actions=[action])
        self.assertEqual(list(examples(data, with_context=True)), [(action['title'], 10000, 1, 5000, 1, 1)])
        annotate(cards, 1)
        self.assertEqual(round(cards[0]['win_at_offer'] * 100), tie_score(action['title'], 10000, 1, 5000, 1))
        self.assertGreater(tie_score(action['title'], 10000, 1, 5000, 1),
                           tie_score(action['title'], 10000, 1, 5000, 0))
        action['candidate_event_sequence'] = 2
        self.assertEqual(list(examples(data, with_context=True)), [])
