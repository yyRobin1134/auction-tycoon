from dataclasses import replace
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_1210_e1_to_e5 import _make_app

from auction_tycoon import app as app_module
from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import ClueSelectionPlan
from auction_tycoon.facts import Fact, parse_fact_details
from auction_tycoon.local_ai import FEATURE_NAMES, R2_FEATURE_REVISION, LocalAiBundle, extract_board_features, residual_trust
from auction_tycoon.screen import View
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Clue, Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import evaluate_clue_voi
from tools.evaluate_item_priors import estimate
from tools.train_local_ai import FORECAST_91_MATCH_TARGET


ROOT = Path(__file__).resolve().parents[1]


def solid_item(row, col, w, h, grade='S', **kwargs):
    squares = tuple((r, c) for r in range(row, row + h) for c in range(col, col + w))
    return BoardItem(row, col, w, h, w * h, grade, None, squares, True, **kwargs)


class Test1220O1ToO6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.fixture = json.loads((ROOT / 'tests/fixtures/valuation_091256.json').read_text(encoding='utf-8'))
        cls.board = _parse_board(cls.fixture['board'])
        cls.facts = _parse_facts(cls.fixture['facts'])
        cls.dist = simulate_board_scenarios(cls.board, cls.facts, cls.catalog)

    def app(self, directory):
        with patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            return _make_app(self.catalog, Path(directory))

    def test_o1_quality_reveal_receipts_are_not_questions(self):
        for text, grades in (
            ('已揭示所有B级藏品的轮廓', 'B'),
            ('已揭示B级品质下全部藏品的轮廓和品质', 'B'),
            ('已揭示B、C级藏品的全部轮廓', 'BC'),
            ('已显示全部B级藏品的轮廓', 'B'),
            ('已揭示S级、A级藏品的完整信息', 'SA'),
        ):
            with self.subTest(text=text):
                facts = {detail.fact for detail in parse_fact_details(text)}
                self.assertEqual(facts, {Fact('grade', g, 'complete', 1) for g in grades})
        for text in ('随机显示1件B级藏品的轮廓', '已揭示随机1件B级藏品的轮廓', '已揭示所有B级藏品的轮廓?'):
            self.assertFalse(parse_fact_details(text))

    def test_o1_complete_grade_stops_dark_samples_and_duplicate_cards(self):
        facts = self.facts + (Fact('grade', 'B', 'complete', 1),)
        dist = simulate_board_scenarios(self.board, facts, self.catalog)
        self.assertIn('B', dist.complete_grades)
        self.assertIn('B', dist.accounted_grades)
        self.assertTrue(all(row.grade != 'B' for row in dist.non_z_catalog))
        for title in ('所有b级藏品的总占格数为?格', '所有b级藏品的总数量为?件', '显示b级藏品的轮廓'):
            result = evaluate_clue_voi(title, 6_000, dist, self.board, facts, self.catalog, round_no=4)
            self.assertTrue(result.supported)
            self.assertEqual(result.voi, 0)

        board = (solid_item(0, 0, 3, 3, revealed=False),)
        no_z = (Fact('grade', 'Z', 'complete', 1),)
        absent = simulate_board_scenarios(board, no_z, self.catalog)
        self.assertIn('Z', absent.absent_grades)
        self.assertEqual(absent.unseen_z_count.sum(), 0)
        contradictory = simulate_board_scenarios(board, no_z + (Fact('grade', 'Z', 'count', 1),), self.catalog)
        self.assertNotIn('Z', contradictory.absent_grades)

    def test_o2_091256_quality_statistics_preserve_real_signal(self):
        r3_board = tuple(replace(item, category=None, revealed=False)
                         if (item.row, item.col) in {(2, 7), (5, 0), (5, 9)} else item
                         for item in self.board if (item.row, item.col) != (0, 8))
        r3_facts = tuple(f for f in self.facts if f != Fact('grade', 'B', 'cells', 25))
        r3 = simulate_board_scenarios(r3_board, r3_facts, self.catalog)
        self.assertEqual(r3.cells, 76)
        b = evaluate_clue_voi('所有b级藏品的总占格数为?格', 6_000, r3, r3_board, r3_facts, self.catalog,
                              cost=113_000, round_no=3)
        self.assertLess(b.voi, 3_000)
        self.assertEqual((self.dist.cells, self.dist.inferred), (80, 5))
        def r4(clue):
            return evaluate_clue_voi(clue, 6_000, self.dist, self.board, self.facts, self.catalog, cost=119_000, round_no=4).voi
        self.assertGreater(r4('所有s级藏品的总价值为?'), 0)
        self.assertGreater(r4('所有s级藏品的总占格数为?格'), r4('所有b级藏品的总占格数为?格'))

    def test_o3_expected_s_area_and_directional_trust(self):
        value = summarize_distribution(self.dist)
        features = extract_board_features(self.dist, value, tuple(self.fixture['display_range']), len(self.facts))
        self.assertEqual(len(features), 23)
        self.assertEqual(dict(value.grade_cells)['S'], 4)
        self.assertGreater(features[FEATURE_NAMES.index('s_cells_ratio')], .18)
        self.assertEqual(residual_trust(self.dist), (.50, 1.0))
        no_spread = replace(self.dist, premium_range=None, premium_joint_range=None)
        self.assertEqual(residual_trust(no_spread), (.65, 1.0))
        self.assertEqual(residual_trust(replace(no_spread, inferred=0)), (1.0, 1.0))

    def test_o3_current_bundle_fires_and_holds_real_replay_below_ceiling(self):
        package = ROOT / 'auction_tycoon'
        bundle = LocalAiBundle.load(None)
        report = bundle.meta
        self.assertEqual(bundle.r2_meta['feature_revision'], R2_FEATURE_REVISION)
        self.assertGreaterEqual(report['reconciled_live_count'], 91)
        self.assertTrue(report['auto_gate']['passed'] and report['auto_gate']['deployed'])
        fold = report['forecast_oof']
        self.assertGreaterEqual(fold['calibrated_display']['cases'], 90)
        self.assertLessEqual(fold['calibrated_display']['mape'], FORECAST_91_MATCH_TARGET)
        self.assertLessEqual(abs(fold['calibrated_display']['bias']), .03)
        self.assertTrue(fold['replay_091256']['r2_used'])
        self.assertLess(fold['replay_091256']['calibrated_display'], 10_000_000)
        from auction_tycoon.item_priors import load_item_priors
        case = SimpleNamespace(name='091256', board=self.board, facts=self.facts,
                               display_range=tuple(self.fixture['display_range']), actual=self.fixture['actual'])
        actual = estimate(case, self.catalog, load_item_priors(), {'total_cells': self.fixture['actual_cells']}, bundle)
        self.assertTrue(actual['r2_used'])
        self.assertLess(actual['calibrated_display'], 10_000_000)
        self.assertGreaterEqual(json.loads((package / 'plugin.json').read_text(encoding='utf-8'))['versionCode'], 30)

    def test_o3_old_local_feature_schema_falls_back_to_the_bundle(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'ml').mkdir()
            (data / 'ml/residual_calibrator.onnx').write_bytes(b'legacy')
            (data / 'ml/residual_calibrator_meta.json').write_text(json.dumps({'live_switch_ready': True}))
            self.assertIsNone(LocalAiBundle.load(data, allow_bundled=False).residual_calibrator)
            self.assertEqual(LocalAiBundle.load(data).r2_meta['feature_revision'], R2_FEATURE_REVISION)

    def test_o4_new_match_does_not_restore_its_own_or_previous_save(self):
        with TemporaryDirectory() as tmp:
            prior, _ = self.app(tmp)
            prior.board = (solid_item(0, 0, 3, 3, revealed=False),)
            prior._save_runtime_state(0)
            after, clicks = self.app(tmp)
            buy = View('buy', Evidence(), round_no=1, seconds=6, spend=0, open_clues=(300, 990))
            after._try_restore_runtime_state(buy, prior.board)
            self.assertTrue(after.fresh_match_started)
            self.assertEqual(after.board, ())
            after.board = prior.board
            after._save_runtime_state(0)
            payload = json.loads((Path(tmp) / 'runtime_state.json').read_text(encoding='utf-8'))
            self.assertEqual(payload['session'], after.recorder.stamp)
            paid = replace(buy, spend=6_000)
            after._try_restore_runtime_state(paid, prior.board)
            for phase in ('buy', 'public', 'clue'):
                self.assertFalse(after.maybe_open_clues(replace(paid, phase=phase), None, 100))
            self.assertEqual(clicks, [])
            after.runtime_restored = False
            after.board = ()
            after._try_restore_runtime_state(paid, prior.board)
            self.assertEqual(after.board, ())

    def test_o4_true_restart_restores_flags_and_only_scans_once(self):
        with TemporaryDirectory() as tmp:
            writer, _ = self.app(tmp)
            objects = (solid_item(0, 0, 3, 3, revealed=False),
                       replace(solid_item(0, 5, 1, 1, revealed=True), outline_confirmed=False),
                       replace(solid_item(7, 8, 2, 1, 'Z', revealed=True), exact_price=1_250_000))
            writer.board = objects
            writer._save_runtime_state(6_000)
            reader, clicks = self.app(tmp)
            view = View('clue', Evidence(), round_no=2, seconds=6, spend=6_000, open_clues=(300, 990))
            reader.pending_purchase = app_module.PendingPurchase('开图', 6_000, 0, 99)
            self.assertFalse(reader.maybe_open_clues(view, None, 100))
            reader.pending_purchase = None
            reader._try_restore_runtime_state(view, objects)
            self.assertEqual(reader.board, objects)
            self.assertTrue(reader.maybe_open_clues(view, None, 100))
            self.assertFalse(reader.maybe_open_clues(replace(view, phase='public'), None, 101))
            self.assertEqual(clicks, [(300, 990)])

    def test_o5_rejects_shrink_and_confirms_z_only_on_consecutive_frames(self):
        with TemporaryDirectory() as tmp:
            app, _ = self.app(tmp)
            original = solid_item(0, 0, 3, 3, revealed=False)
            smaller = solid_item(0, 0, 2, 2, revealed=False)
            z = solid_item(3, 3, 2, 1, 'Z', revealed=True)
            app.board = (original,)
            self.assertEqual(app.update_board((smaller,)), (original,))
            app._observe_board_frame((z,), frame_id=1)
            for _ in range(3):
                app.board = app.update_board((z,))
                self.assertFalse(app.board[-1].revealed)
            app._observe_board_frame((z,), frame_id=3)
            app.board = app.update_board((z,))
            self.assertFalse(app.board[-1].revealed)
            app._observe_board_frame((z,), frame_id=4)
            app.board = app.update_board((z,))
            self.assertTrue(app.board[-1].revealed)
            app._observe_board_frame((replace(z, revealed=False),), frame_id=5)
            self.assertTrue(app.update_board((replace(z, revealed=False),))[-1].revealed)

    def test_o6_waiting_for_clue_auction_logs_each_message_once(self):
        title = '所有b级藏品的总占格数为?格'
        card = Clue(0, title, 24_000, (100, 100), 18_000)
        with TemporaryDirectory() as tmp:
            app, clicks = self.app(tmp)
            view = View('clue', Evidence(), round_no=3, seconds=12, spend=13_000, clues=(card,))
            plan = ClueSelectionPlan(None, {title: (2, '超过信息限价', 2_000)}, {}, {title: 2}, {title: 2_000}, None,
                                     ({'slot': 0, 'kind': 'grade_B_cells', 'net_value': -22_000},),
                                     ({'slot': 0, 'priority': 2, 'price': 24_000},), True)
            with patch.object(app_module, 'select_clue_plan', return_value=plan), \
                    patch.object(app_module, 'log', logging.getLogger('test_o6')), self.assertLogs('test_o6', 'INFO') as capture:
                for i in range(10):
                    app.handle_clue(replace(view, seconds=12 - i), view, 100 + i)
            self.assertEqual(sum('线索双排序' in row for row in capture.output), 1)
            self.assertEqual(sum('没有符合选择规则和预算的项目' in row for row in capture.output), 1)
            self.assertEqual(clicks, [])


if __name__ == '__main__':
    unittest.main()
