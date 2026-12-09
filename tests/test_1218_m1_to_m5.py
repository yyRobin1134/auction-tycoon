from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from test_1210_e1_to_e5 import _make_app

from auction_tycoon import app as app_module
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.config import AuctionConfig
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.recorder import render_match_review
from auction_tycoon.screen import ClueCard, Text, View, read_view
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Clue, Evidence, should_trigger_snipe
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import evaluate_clue_voi
from tools.health_check import health_lines


FIXTURE = Path(__file__).with_name('fixtures') / 'coverage_182317.json'
OUTLINE = '随机显示6件藏品的轮廓'
COMPLETE = '随机显示6件藏品的完整信息'
HIGHEST = '随机显示1件最高品质藏品的轮廓'


class Test1218M1ToM5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
        cls.r2 = _parse_board(cls.fixture['late_r2_board'])
        cls.facts_r2 = _parse_facts(cls.fixture['late_r2_facts'])
        cls.r1 = tuple(cls.r2[idx] for idx in cls.fixture['r1_item_indices'])
        cls.facts_r1 = tuple(cls.facts_r2[idx] for idx in cls.fixture['r1_fact_indices'])

    def app(self, directory):
        with patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            return _make_app(self.catalog, Path(directory))

    def cards(self, key):
        return tuple(Clue(c['slot'], c['text'], c['price'], (1500, 430 + c['slot'] * 200))
                     for c in self.fixture[key])

    def test_m1_post_scan_click_creates_offer_and_binds_lagged_receipt(self):
        with TemporaryDirectory() as tmp, patch.object(app_module, 'monotonic', return_value=100.0):
            app, clicks = self.app(tmp)
            app.board = tuple(self.r2[idx] for idx in (0, 2, 8))
            app.known_facts = self.facts_r1
            app.stable_board = ()
            app.scenario_dist = simulate_board_scenarios(app.board, app.known_facts, self.catalog)
            app.board_value = summarize_distribution(app.scenario_dist)
            self.assertEqual(app.board_value.cells, 9)
            cards = self.cards('r1_buy')
            before = View('buy', Evidence(), round_no=1, seconds=10, spend=0, balance=12_000_000,
                          clues=cards, clue_cards=tuple(ClueCard(c.slot, c.text, c.price, None, 'available') for c in cards))
            app.handle_clue(replace(before, spend=None), before, 100.0)
            self.assertEqual(clicks, [cards[2].button])
            self.assertEqual(app.highest_outline_offer.board_before, app.board)
            self.assertEqual(app.highest_outline_offer.spend_before, 0)

            purchased = replace(before, clues=(), purchases=1,
                                clue_cards=(ClueCard(cards[2].slot, HIGHEST, None, None, 'purchased'),))
            app.bind_highest_outline(purchased, app.board, 100.81)
            visible = app.board + (self.r2[9],)
            self.assertFalse(app.bind_highest_outline(purchased, visible, 101.10)[-1].highest_quality)
            bound = app.bind_highest_outline(replace(purchased, spend=6_000), visible, 102.33)
            self.assertTrue(bound[-1].highest_quality)
            self.assertEqual(len(app.recorder.highest_bindings), 1)
            self.assertEqual(app.recorder.highest_bindings[0]['cells'], 2)

    def test_m1_recovers_offer_when_purchase_receipt_precedes_spend(self):
        with TemporaryDirectory() as tmp:
            app, _ = self.app(tmp)
            app.board = (self.r2[0], self.r2[2], self.r2[8])
            previous = View('buy', Evidence(), round_no=1, spend=0,
                            clue_cards=(ClueCard(2, HIGHEST, 6_000, None, 'available'),))
            paid_later = replace(previous, purchases=1, clue_cards=(ClueCard(2, HIGHEST, None, None, 'purchased'),))
            app.observe_highest_purchase(paid_later, previous, 100)
            self.assertEqual(app.highest_outline_offer.board_before, app.board)
            self.assertEqual(app.highest_outline_offer.price, 6_000)

    def test_m2_reconstructs_r1_and_r2_from_recorded_match(self):
        r2 = simulate_board_scenarios(self.r2, self.facts_r2, self.catalog)
        self.assertEqual(r2.cells, 29)
        candidates = self.cards('r2_buy')
        rank = select_clue_plan(candidates, candidates, r2.cells, self.r2, self.facts_r2, summarize_distribution(r2),
                                r2, self.catalog, 91_000, 100_000, round_no=2, phase='buy')
        self.assertEqual(rank.chosen.text, OUTLINE)
        def score(card, round_no):
            return evaluate_clue_voi(card.text, card.price, r2, self.r2, self.facts_r2, self.catalog, round_no=round_no).voi
        self.assertGreaterEqual(score(candidates[2], 2), 12_000)
        self.assertLess(score(candidates[2], 2), 23_000)
        for card in candidates[:2]:
            self.assertEqual(score(card, 2), score(card, 3))

        r1 = simulate_board_scenarios(self.r1, self.facts_r1, self.catalog)
        self.assertEqual(r1.cells, 17)
        low_cover = evaluate_clue_voi(COMPLETE, 48_000, r1, self.r1, self.facts_r1, self.catalog, round_no=1)
        self.assertLessEqual(55_000, low_cover.voi)
        self.assertLessEqual(low_cover.voi, 75_000)
        self.assertGreater(low_cover.net_value, 0)
        for title, dist in ((COMPLETE, replace(r1, cells=65)), ('随机显示1件藏品的轮廓', r1)):
            scores = [evaluate_clue_voi(title, 6_000, dist, self.r1, self.facts_r1, self.catalog, round_no=n).voi
                      for n in (1, 3)]
            self.assertEqual(*scores)

    def test_m3_screen_detects_lit_entry_and_modal_relative_coordinates(self):
        words = [Text('第2回合公共线索', 800, 55), Text('提前竞拍', 975, 985), Text('30,000', 810, 997)]
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertIsNone(read_view(words, image).snipe_button)
        image[970:995, 938:1015] = 255
        view = read_view(words, image)
        self.assertEqual((view.phase, view.snipe_button, view.snipe_cost), ('public', (975, 985), 30_000))
        self.assertIsNone(read_view(words + [Text('40,000', 850, 985)], image).snipe_cost)
        prompt = [Text('确认支付', 820, 430), Text('30,000', 970, 431), Text('进行抢拍？', 1110, 429)]
        buttons = [Text('取消', 777, 548), Text('确认', 1120, 551), Text('确认', 1120, 720)]
        modal = read_view(words + prompt + buttons)
        self.assertTrue(modal.snipe_modal)
        self.assertEqual((modal.snipe_cancel_button, modal.snipe_confirm_button, modal.snipe_modal_cost),
                         ((777, 548), (1120, 551), 30_000))
        invalid = read_view(prompt[:1] + buttons, expecting_snipe=True)
        self.assertTrue(invalid.snipe_modal)
        self.assertIsNone(invalid.snipe_modal_cost)

    def test_m3_decision_gates(self):
        signals = dict(round_no=2, board_cells=54, has_large_spread=False, private_clue_wins=1,
                       bid_value=8_400_000, ev_cap=6_300_000, balance=12_000_000, snipe_cost=30_000, spend=60_000)
        self.assertTrue(should_trigger_snipe(**signals))
        self.assertTrue(should_trigger_snipe(**{**signals, 'round_no': 3}))
        for overrides in ({'round_no': 1}, {'round_no': 4}, {'has_large_spread': True}, {'private_clue_wins': 0},
                          {'board_cells': 65}, {'snipe_cost': None}, {'snipe_cost': 200_000}, {'balance': 6_400_000},
                          {'auto_snipe': False}, {'ev_cap': 5_499_999}, {'bid_value': 6_100_000}, {'spend': 720_000}):
            with self.subTest(overrides=overrides):
                self.assertFalse(should_trigger_snipe(**{**signals, **overrides}))

    def test_m3_two_frame_open_and_confirm_consume_fee_once(self):
        with TemporaryDirectory() as tmp, patch.object(app_module, 'monotonic', return_value=100.0):
            app, clicks = self.app(tmp)
            app.board = self.r2
            dist = simulate_board_scenarios(self.r2, (), self.catalog)
            app.board_value = replace(summarize_distribution(dist), premium_range=None, premium_joint_range=None)
            app.recorder.record_clue_settlement('buy', 1, HIGHEST, 6_000, 6_000, 0, app.board_value, ())
            base = View('public', Evidence(whole_total=8_800_000), round_no=2, seconds=8, spend=6_000,
                        balance=12_000_000, snipe_button=(975, 985), snipe_cost=30_000)
            with patch.object(app, '_final_bid_cap', return_value=8_100_000) as final_cap:
                self.assertFalse(app.maybe_snipe(base, replace(base, snipe_cost=31_000), 100))
                self.assertTrue(app.maybe_snipe(base, base, 100))
                self.assertEqual(final_cap.call_args.args[1], 136_000)
                self.assertEqual(clicks, [(975, 985)])
                modal = View('unknown', Evidence(), snipe_modal=True, snipe_modal_cost=30_000,
                             snipe_cancel_button=(777, 548), snipe_confirm_button=(1120, 551))
                app.handle_snipe_modal(modal, base, 100.8)
                self.assertEqual(clicks, [(975, 985)])
                app.handle_snipe_modal(modal, modal, 101.1)
                app.handle_snipe_modal(modal, modal, 101.4)
                self.assertEqual(clicks, [(975, 985), (1120, 551)])
                final = replace(base, phase='final')
                self.assertEqual(app._final_spend(final), 136_000)
                self.assertEqual(app._final_spend(replace(final, spend=36_000)), 136_000)
                self.assertEqual(app._effective_final_cap(final, 136_000), 7_164_000)
                restarted, _ = self.app(tmp)
                restarted._try_restore_runtime_state(final, self.r2)
                self.assertTrue(restarted.snipe_attempted)
                self.assertEqual(restarted._final_spend(final), 136_000)
                self.assertEqual(restarted.snipe_bid_cap, 7_164_000)
            payload = app.recorder._build_payload()
            self.assertEqual([event['action'] for event in payload['snipe_events']], ['opened', 'confirmed'])
            self.assertIn('已确认 费用 30000', render_match_review(payload))

    def test_m3_cancels_unowned_expired_or_changed_modal(self):
        modal = View('unknown', Evidence(), snipe_modal=True, snipe_modal_cost=30_000,
                     snipe_cancel_button=(777, 548), snipe_confirm_button=(1120, 551))
        good = app_module.PendingSnipe(2, 30_000, 6_500_000, 6_000, 12_000_000, 100)
        for pending, view, clock in ((None, modal, 101), (good, modal, 105.01),
                                     (good, replace(modal, snipe_modal_cost=31_000), 101),
                                     (good, replace(modal, balance=6_000_000), 101)):
            with self.subTest(pending=pending, view=view, clock=clock), TemporaryDirectory() as tmp:
                app, clicks = self.app(tmp)
                app.snipe_pending = pending
                app.handle_snipe_modal(view, view, clock)
                app.handle_snipe_modal(view, view, clock + .1)
                self.assertEqual(clicks, [(777, 548)])
                self.assertIsNone(app.snipe_spend_floor)

    def test_m3_disabled_setting_reports_advice_and_old_config_defaults_on(self):
        config = AuctionConfig(0, 'test')
        for data, expected in (({}, True), ({'auto_snipe': False}, False), ({'auto_snipe': True}, True)):
            with patch.object(config, 'get', side_effect=data.get):
                self.assertIs(config.auto_snipe, expected)
        with patch.object(config, 'get', side_effect={'auto_snipe': 1}.get):
            with self.assertRaises(ValueError):
                _ = config.auto_snipe

        with TemporaryDirectory() as tmp:
            app, clicks = self.app(tmp)
            app.limits = replace(app.limits, auto_snipe=False)
            app.board_value = summarize_distribution(simulate_board_scenarios(self.r2, (), self.catalog))
            app.recorder.record_clue_settlement('buy', 1, HIGHEST, 6_000, 6_000, 0, app.board_value, ())
            view = View('public', Evidence(whole_total=8_800_000), round_no=2, seconds=10, spend=6_000,
                        balance=12_000_000, snipe_button=(975, 985), snipe_cost=30_000)
            with patch.object(app, '_final_bid_cap', return_value=6_500_000):
                self.assertFalse(app.maybe_snipe(view, view, 100))
                self.assertFalse(app.maybe_snipe(view, view, 101))
            self.assertEqual(clicks, [])
            self.assertEqual([event['action'] for event in app.recorder.snipe_events], ['suggested'])

    def test_m4_broken_or_invalid_training_report_warns(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'settlements').mkdir()
            (data / 'settlements/dataset.jsonl').write_text('{"stamp":"good","residual":0}\n', encoding='utf-8')
            report = data / 'report.json'
            for corrupt in ('{"reconciled_live_count":', '{"reconciled_live_count":true}', '{"reconciled_live_count":"1"}'):
                report.write_text(corrupt, encoding='utf-8')
                self.assertIn('[WARN] 重训节奏 缺少训练基线或结算数据', health_lines(data, 20, train_report=report)[-1])

    def test_m5_manifest_version(self):
        package = Path(__file__).resolve().parents[1] / 'auction_tycoon'
        manifest = json.loads((package / 'plugin.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(manifest['versionCode'], 28)
        if manifest['versionCode'] == 28:
            self.assertEqual(manifest['version'], '1.2.18')


if __name__ == '__main__':
    unittest.main()
