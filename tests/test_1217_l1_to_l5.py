from dataclasses import FrozenInstanceError, replace
import io
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_1210_e1_to_e5 import _make_app

from auction_tycoon import app as app_module
from auction_tycoon.board import BoardItem
from auction_tycoon.config import AuctionConfig
from auction_tycoon.hud import HudSnapshot, NullHud, create_hud, format_hud_lines
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.screen import View
from auction_tycoon.strategy import Evidence, Limits
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.health_check import health_lines


class Test1217Hud(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.evidence = Evidence(board_low=4_000_000, board_prediction=5_000_000, board_bid_value=4_200_000)

    def make_app(self, directory):
        with patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            app, _ = _make_app(self.catalog, Path(directory))
        return app

    def test_four_lines_for_unknown_clue_and_final_states(self):
        empty = HudSnapshot()
        self.assertEqual(len(format_hud_lines(empty)), 4)
        self.assertIn('预测 —', format_hud_lines(empty)[1])
        with self.assertRaises(FrozenInstanceError):
            empty.prediction = 100

        clue = HudSnapshot(phase_label='线索 R2', prediction=4_800_000, low=4_100_000, upper=6_100_000,
                           cells=94, z_count=1, facts_count=3, clue_budget_left=182_000, status_hint='推荐最高品质')
        lines = format_hud_lines(clue)
        self.assertIn('线索 R2', lines[0])
        self.assertIn('94格 · 1Z · 3线索', lines[0])
        self.assertIn('预测 480.0万', lines[1])
        self.assertIn('线索余 18.2万', lines[3])
        self.assertIn('推荐最高品质', lines[3])

        final = replace(clue, phase_label='终拍 8s', raw_prediction=5_650_000, r2_used=True,
                        bid_cap=4_190_000, remaining_bids=5, status_hint='等待 3s 窗口')
        lines = format_hud_lines(final)
        self.assertIn('原565.0万 · R2', lines[1])
        self.assertIn('限价 419.0万', lines[2])
        self.assertIn('剩 5 次｜等待 3s 窗口', lines[3])
        watch = replace(final, bid_cap=0, cap_reason='观望补偿', status_hint='继续观望')
        self.assertIn('限价 0 观望补偿', format_hud_lines(watch)[2])

    def test_disabled_no_qt_and_no_qapplication_are_noops(self):
        with patch.dict(sys.modules, {'PySide6': None, 'PySide6.QtCore': None, 'PySide6.QtWidgets': None}):
            for enabled in (False, True):
                hud = create_hud(enabled)
                self.assertIsInstance(hud, NullHud)
                hud.update(HudSnapshot(), 123)
                hud.hide()
                hud.close()
        self.assertIsInstance(create_hud(True), NullHud)

    def test_config_defaults_and_explicit_boolean_roundtrip(self):
        config = AuctionConfig(0, 'test')
        for original in ({}, {'show_hud': False}, {'show_hud': True}):
            settings = json.loads(json.dumps(original))
            with patch.object(config, 'get', side_effect=settings.get):
                self.assertEqual(config.show_hud, original.get('show_hud', True))
                self.assertEqual(config.limits, Limits(show_hud=original.get('show_hud', True)))
        self.assertTrue(Limits().show_hud)

        with TemporaryDirectory() as tmp:
            app = self.make_app(tmp)
            with patch.object(app.auction_config, 'get', side_effect={'show_hud': False}.get), \
                    patch.object(app_module, 'create_hud', wraps=create_hud) as factory, \
                    patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
                app.handle_init()
            factory.assert_called_once_with(False)
            self.assertIsInstance(app.hud, NullHud)

    def test_background_pause_resume_and_end(self):
        with TemporaryDirectory() as tmp:
            app = self.make_app(tmp)
            app.hud = Mock()
            window = SimpleNamespace(is_win_active=False, get_hwnd=lambda: 101)
            app.ctx.controller = SimpleNamespace(is_game_window_ready=True, game_win=window)
            app.read_auction()
            app.hud.hide.assert_called_once()
            app.hud.update.assert_not_called()

            window.is_win_active = True
            view = View('final', self.evidence, seconds=8, remaining=5)
            app.final_hud_cap = 3_300_000
            app._publish_hud(view, '等待确认窗口')
            snapshot, handle = app.hud.update.call_args.args
            self.assertEqual((handle, snapshot.phase_label, snapshot.bid_cap, snapshot.remaining_bids),
                             (101, '终拍 8s', 3_300_000, 5))
            self.assertEqual(snapshot.prediction, 5_000_000)
            app.recorder.final_snapshots.append(dict(highest=view.highest,
                                                     terminal_shadow=dict(aa57=5_000_000, aa60=5_300_000)))
            app._publish_hud(view)
            trial = app.hud.update.call_args.args[0]
            self.assertEqual((trial.prediction, trial.candidate_prediction, trial.bid_cap),
                             (5_000_000, 5_300_000, 3_300_000))
            self.assertIsNone(app.hud_valuation.candidate_prediction)
            app.recorder.final_snapshots.clear()

            parent = type(app).__bases__[0]
            with patch.object(parent, 'handle_pause', create=True), patch.object(parent, 'handle_resume', create=True), \
                    patch.object(parent, 'after_operation_done', create=True) as done:
                app.handle_pause()
                self.assertEqual(app.hud.hide.call_count, 2)
                app.hud.update.reset_mock()
                app._publish_hud(view)
                app.hud.update.assert_not_called()
                app.handle_resume()
                app._publish_hud(view)
                app.hud.update.assert_called_once()
                result = object()
                app.after_operation_done(result)
                done.assert_called_once_with(result)
                app.hud.close.assert_called_once()
                app.hud.update.reset_mock()
                app._publish_hud(view)
                app.hud.update.assert_not_called()

    def test_valuation_shows_one_info_line_and_keeps_file_detail(self):
        with TemporaryDirectory() as tmp:
            app = self.make_app(tmp)
            item = BoardItem(0, 0, 1, 1, 1, 'Z', '战术装备', ((0, 0),), True, False)
            app.board = (item,)
            app.scenario_dist = simulate_board_scenarios(app.board, (), self.catalog)
            app.board_value = summarize_distribution(app.scenario_dist)
            path = Path(tmp) / 'log.txt'
            log = logging.Logger('test_hud_file_detail', level=logging.INFO)
            file_log = logging.FileHandler(path, encoding='utf-8')
            file_log.setFormatter(logging.Formatter('%(levelname)s %(message)s'))
            file_log.setLevel(logging.INFO)
            stream = io.StringIO()
            log.addHandler(file_log)
            log.addHandler(logging.StreamHandler(stream))
            try:
                with patch.object(app_module, 'log', log):
                    view = View('buy', self.evidence, round_no=1)
                    app.report_valuation(view)
                    app.report_valuation(view)
            finally:
                file_log.close()
            visible = stream.getvalue().splitlines()
            self.assertEqual(len(visible), 1)
            self.assertIn('【估价】预测', visible[0])
            self.assertIn('1Z', visible[0])
            self.assertIn('DEBUG 估价：1 件完整轮廓', path.read_text(encoding='utf-8'))

    def test_final_wait_and_over_cap_share_one_throttle(self):
        with TemporaryDirectory() as tmp:
            app = self.make_app(tmp)
            view = View('final', self.evidence, round_no=4, seconds=8, highest=4_000_000,
                        starting=500_000, remaining=5, spend=0, balance=8_000_000, leader_is_self=False)
            clock = [100.0]
            with patch.object(app_module, 'monotonic', side_effect=lambda: clock[0]), \
                    patch.object(app_module, 'log', logging.getLogger('test_hud_throttle')), \
                    self.assertLogs('test_hud_throttle', level='INFO') as messages:
                app.handle_final(view, None, clock[0])
                clock[0] = 103.999
                app.handle_final(replace(view, seconds=7, draft=4_200_000), view, clock[0])
                clock[0] = 104
                app.handle_final(view, view, clock[0])
                app.handle_final(replace(view, highest=4_100_000), view, clock[0])
            self.assertEqual(len(messages.output), 3)
            self.assertTrue(all('超过限价，继续观望' in row and '[估 500.0万｜限 ' in row for row in messages.output))

    def test_health_check_skips_bad_rows_and_match_files(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'settlements').mkdir()
            (data / 'matches').mkdir()
            good = {'stamp': 'good', 'residual': 0, 'reconciled': True}
            dataset = data / 'settlements' / 'dataset.jsonl'
            dataset.write_bytes((json.dumps(good) + '\n{"stamp":\n[]\n').encode() + b'\xff\n')
            (data / 'matches/bad.json').write_text('{"settlement":', encoding='utf-8')
            (data / 'matches/bad_shape.json').write_text('[]', encoding='utf-8')
            match = {'settlement': {'ready': True, 'blind_box_value': 100_000, 'outcome': 'won', 'own_pnl': 10_000},
                     'final_snapshots': [{'valuation': {'prediction': 100_000, 'display_prediction': 100_000}}]}
            (data / 'matches/good.json').write_text(json.dumps(match), encoding='utf-8')
            lines = health_lines(data, 20)
            self.assertEqual(len(lines), 5)
            self.assertIn('[WARN] 对账健康 1 局，零差额率 100.0%，跳过坏记录 3 条', lines[0])
            self.assertIn('[WARN] 估值准度', lines[1])
            self.assertIn('跳过坏对局 2 个', lines[1])
            self.assertIn('全量获拍 1 局，净收益 +10,000', lines[2])


if __name__ == '__main__':
    unittest.main()
