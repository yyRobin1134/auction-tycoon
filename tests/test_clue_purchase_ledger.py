import unittest

from auction_tycoon.recorder import MatchRecorder, render_match_review
from auction_tycoon.screen import ClueCard, View
from auction_tycoon.strategy import Evidence, Limits


class CluePurchaseLedgerTests(unittest.TestCase):
    def setUp(self):
        self.rec = MatchRecorder(Limits())

    def view(self, round_no, phase='buy'):
        card = ClueCard(0, '同名线索', 6_000, None, 'available')
        return View(phase, Evidence(), round_no=round_no, clue_cards=(card,))

    def test_same_title_uses_selected_action_not_best_later_quote(self):
        first = self.rec.record_clue_action(self.view(1), 0, '同名线索', 6_000,
                                            {'voi': 9_000, 'supported': True})
        self.rec.record_clue_settlement('buy', 1, '同名线索', 6_000, 6_000, 0, None, (),
                                        action_id=first, outcome='won')
        second = self.rec.record_clue_action(self.view(2), 0, '同名线索', 6_000,
                                             {'voi': 80_000, 'supported': True})
        self.rec.record_clue_settlement('buy', 2, '同名线索', 6_000, 6_000, 0, None, (),
                                        action_id=second, outcome='won')
        md = render_match_review(self.rec._build_payload())
        first_line = next(line for line in md.splitlines() if '第1回合 buy' in line)
        self.assertIn('VOI=9,000 / 实付净值=+3,000', first_line)
        self.assertIn('VOI=80,000 / 实付净值=+74,000', md)

    def test_refund_partial_loss_and_unobserved_action(self):
        a = self.rec.record_clue_action(self.view(1, 'clue'), 0, '同名线索', 6_000, {'voi': 80_000})
        self.rec.record_clue_settlement('clue', 1, '同名线索', 6_000, 0, 6_000, None, (),
                                        action_id=a, outcome='lost')
        b = self.rec.record_clue_action(self.view(2, 'clue'), 0, '同名线索', 6_000, {'voi': 90_000})
        self.rec.record_clue_settlement('clue', 2, '同名线索', 6_000, 2_000, 4_000, None, (),
                                        action_id=b, outcome='lost')
        self.rec.record_clue_action(self.view(3, 'clue'), 0, '同名线索', 6_000, {'voi': 100_000})
        md = render_match_review(self.rec._build_payload())
        self.assertIn('VOI=80,000 / 实付净值=+0', md)
        self.assertIn('VOI=90,000 / 实付净值=-2,000', md)
        self.assertIn('VOI=100,000 / 实付净值=未知', md)

    def test_legacy_records_match_round_and_selected_slot(self):
        for number, voi in ((1, 9_000), (2, 80_000)):
            self.rec.record_clue_round(self.view(number), {}, 0, None, (),
                                       {'voi': [{'slot': 0, 'text': '同名线索', 'price': 6_000, 'voi': voi}]})
            self.rec.record_clue_settlement('buy', number, '同名线索', 6_000, 6_000, 0, None, ())
        md = render_match_review(self.rec._build_payload())
        self.assertIn('VOI=9,000 / 实付净值=+3,000', md)
        self.assertIn('VOI=80,000 / 实付净值=+74,000', md)

    def test_decision_state_and_rejected_actions(self):
        state = {'balance': 1_000_000, 'board': [], 'facts': []}
        self.rec.record_clue_round(self.view(1), {}, 0, None, (), decision_state=state)
        action = self.rec.record_clue_action(self.view(1), 0, '同名线索', 6_000, {'voi': 9_000})
        self.rec.reject_clue_action(action)
        self.assertEqual(self.rec.clue_events[0]['decision_state'], state)
        self.assertEqual(self.rec.clue_settlements, [])
        self.assertIn('报价被拒绝', render_match_review(self.rec._build_payload()))

    def test_legacy_ambiguous_snapshots_and_free_win(self):
        event = {'at': '10:00:00.000', 'phase': 'buy', 'round_no': 1, 'selected_slot': 0,
                 'extra_rankings': {'voi': [{'slot': 0, 'text': '同名线索', 'price': 6_000, 'voi': 9_000}]}}
        payload = {'clue_events': [event, {**event, 'at': '10:00:01.000'}],
                   'clue_settlements': [{'at': '10:00:02.000', 'kind': 'buy', 'round_no': 1,
                                         'title': '同名线索', 'offer': 6_000, 'charged': 6_000}]}
        self.assertIn('VOI 未记录 / 实付净值=未知', render_match_review(payload))
        action = self.rec.record_clue_action(self.view(1), 0, '免费线索', 0, {'voi': 9_000})
        self.rec.record_clue_settlement('buy', 1, '免费线索', 0, 0, 0, None, (),
                                        action_id=action, outcome='won')
        self.assertIn('VOI=9,000 / 实付净值=+9,000', render_match_review(self.rec._build_payload()))

    def test_lazy_state_only_runs_for_new_event(self):
        calls = []
        def state():
            calls.append(True)
            return {'board': []}
        self.rec.record_clue_round(self.view(1), {}, 0, None, (), decision_state=state)
        self.rec.record_clue_round(self.view(1), {}, 0, None, (), decision_state=state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.rec.clue_events[0]['decision_state'], {'board': []})

    def test_confirmed_purchase_without_debit_is_unknown(self):
        action = self.rec.record_clue_action(self.view(1), 0, '同名线索', 6_000, {'voi': 9_000})
        self.rec.record_clue_settlement('buy', 1, '同名线索', 6_000, None, None, None, (),
                                        action_id=action, outcome='won')
        md = render_match_review(self.rec._build_payload())
        self.assertIn('已拿到，实扣 **未知**', md)
        self.assertIn('VOI=9,000 / 实付净值=未知', md)
        self.assertIsNone(self.rec._build_payload()['clue_settlements'][0]['charged'])


if __name__ == '__main__':
    unittest.main()
