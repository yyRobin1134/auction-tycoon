import builtins
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import re
import symtable
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_1210_e1_to_e5 import _make_app

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import assess_clue
from auction_tycoon.facts import Fact, parse_fact_detail, validate_fact
from auction_tycoon.local_ai import LocalAiBundle, calibrated_display_prediction
from auction_tycoon.screen import ClueCard, View, red_outline
from auction_tycoon.simulator import ev_optimal_bid_cap
from auction_tycoon.strategy import BID_STEP, Clue, Evidence, STARTING_BID
from auction_tycoon.valuation import empty_board_mask, load_catalog, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import build_voi_context, evaluate_clue_voi
from tools.health_check import health_lines


def item(row: int, col: int, width: int = 1, height: int = 1,
         grade: str | None = 'A', category: str | None = '工业物资') -> BoardItem:
    cells = tuple((r, c) for r in range(row, row + height) for c in range(col, col + width))
    return BoardItem(row, col, width, height, len(cells), grade, category, cells, True)


CLUE_TITLES = (
    '所有藏品的总价值为',
    '所有藏品的总数量为?件',
    '所有藏品占用的总格数为?格',
    '显示音像文件类藏品的轮廓',
    '音像文件类藏品的平均单件价值为',
    '所有A级藏品的平均每格价值为',
    '随机显示1件最高价值藏品的完整信息',
    '随机显示1件最高品质藏品的轮廓',
    '随机显示1件藏品的品类',
    '随机显示5件藏品的品质和轮廓',
    '随机选择2种品类，显示所选品类全部藏品的品质',
    '显示所有藏品的轮廓',
)


class Test1216K1ToK5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.board = (item(0, 0, 2, 2), item(3, 4, grade='S', category='音像文件'))
        cls.dist = simulate_board_scenarios(cls.board, (), cls.catalog)
        cls.board_value = summarize_distribution(cls.dist)

    def test_forty_seeded_matches_keep_budget_and_bid_state_valid(self) -> None:
        rng = random.Random(20261209)
        clock = [100.0]
        evidence = Evidence(board_low=4_000_000, board_prediction=5_000_000, board_bid_value=4_200_000)
        with TemporaryDirectory() as tmp, patch('auction_tycoon.app.monotonic', side_effect=lambda: clock[0]), \
                patch('auction_tycoon.app.sleep'), patch.object(LocalAiBundle, 'load', return_value=LocalAiBundle()):
            for match in range(40):
                with self.subTest(match=match):
                    app, _ = _make_app(self.catalog, Path(tmp))
                    app.board, app.board_value = self.board, self.board_value
                    previous = None
                    for round_no in range(1, 5):
                        for phase, frame_count in (('buy', 2), ('public', 2), ('clue', 6)):
                            for frame in range(frame_count):
                                cards, clues = [], []
                                for slot, title in enumerate(CLUE_TITLES[8:11]):
                                    status = rng.choice(('active', 'active', 'disabled', 'sold_out', 'mine', 'missing'))
                                    if status == 'missing':
                                        continue
                                    highest = (frame + slot) * 6_000 if phase == 'clue' else None
                                    price = (highest or 0) + 6_000
                                    cards.append(ClueCard(slot, title, price, highest, status))
                                    if status in ('active', 'mine'):
                                        clues.append(Clue(slot, title, price, (100 + slot, 100), highest))
                                clock[0] += 0.35
                                view = View(phase, evidence, round_no=round_no, seconds=12 - frame,
                                            spend=(round_no - 1) * 6_000, balance=8_000_000,
                                            clue_cards=tuple(cards), clues=tuple(clues))
                                app.update_phase(view)
                                app.settle_clue_reservation(view, previous)
                                if phase in ('buy', 'clue'):
                                    app.handle_clue(view, previous, clock[0])
                                self.assertGreaterEqual(min(app.clue_reserved, app.clue_bid_spend or 0, app.clue_offer), 0)
                                previous = view
                    highest = STARTING_BID
                    for frame in range(25):
                        if rng.random() < .22:
                            highest += BID_STEP
                        clock[0] += 0.35
                        view = View(
                            'final', evidence, round_no=4, seconds=None if frame % 7 == 0 else max(1, 12 - frame // 2),
                            spend=24_000, balance=rng.choice((600_000, 4_000_000, 8_000_000)),
                            highest=highest, starting=STARTING_BID, draft=highest + BID_STEP,
                            remaining=max(0, 5 - frame // 8), add=(100, 100), confirm=(120, 100),
                            leader_is_self=False, bid_rejected=frame in (11, 20),
                        )
                        app.update_phase(view)
                        app.settle_clue_reservation(view, previous)
                        if view.bid_rejected:
                            app.handle_bid_rejection(view, previous, clock[0])
                        app.handle_final(view, previous, clock[0])
                        self.assertGreaterEqual(min(app.clue_reserved, app.clue_bid_spend or 0, app.clue_offer), 0)
                        self.assertLessEqual(app.final_remaining, 5)
                        self.assertGreaterEqual(app.final_remaining, 0)
                        previous = view
                    app.update_phase(View('settlement', evidence))

    def test_disabled_card_flicker_releases_reserve_only_once(self) -> None:
        with TemporaryDirectory() as tmp:
            app, clicks = _make_app(self.catalog, Path(tmp))
            title = CLUE_TITLES[9]
            app.clue_slot, app.clue_title, app.clue_offer = 1, title, 60_000
            app.clue_reserved, app.clue_bid_spend = 66_000, 6_000
            disabled = View('clue', Evidence(), round_no=2, seconds=9, spend=6_000, balance=200_000,
                            clue_cards=(ClueCard(1, title, 120_000, 114_000, 'disabled'),))
            missing = replace(disabled, clue_cards=())
            previous = None
            for frame in (disabled, missing, disabled):
                app.handle_clue(frame, previous, 100.0)
                self.assertEqual(app.clue_reserved, 66_000)
                previous = frame
            for _ in range(3):
                app.handle_clue(disabled, disabled, 100.0)
            self.assertEqual(app.clue_reserved, 6_000)
            self.assertEqual([row['released'] for row in app.recorder.clue_settlements], [60_000])
            self.assertEqual(clicks, [])

    def test_noisy_ocr_never_creates_nonfinite_clue_values(self) -> None:
        context = build_voi_context(self.dist, self.catalog)
        tokens = ('', '-500', '-1万', '9' * 24, 'NaN', 'inf', '1..50', '0', '1,200,000')
        templates = ('所有藏品的总价值为{}', 'A级藏品的平均每格价值为{}',
                     '所有Z级藏品的总数量为{}件', '最高品质的藏品为{}')
        for text in ('', '?', '所有藏品', '已揭示品类', *(template.format(token) for template in templates for token in tokens)):
            with self.subTest(text=text):
                detail = parse_fact_detail(text)
                if detail is not None:
                    validate_fact(detail.fact, self.catalog, self.board)
                assess_clue(text, self.dist.cells, self.board, (), self.board_value, self.catalog, 100_000)
                result = evaluate_clue_voi(text, 6_000, self.dist, self.board, (), self.catalog, context=context)
                self.assertTrue(math.isfinite(result.voi))
                self.assertGreaterEqual(result.voi, 0)

    def test_extreme_boards_and_conflicting_facts_have_valid_ranges(self) -> None:
        z = item(0, 0, grade='Z', category='战术装备')
        boards = (
            (),
            (replace(z, cells=0, visible_cells=()),),
            (z, item(10, 12), item(-1, -1)),
            (z, item(0, 0, 2, 2)),
            tuple(item(row, col, 3, 2) for row in range(0, 10, 2) for col in range(0, 12, 3)),
            tuple(item(row, 0, grade='Z', category='战术装备') for row in range(10)),
            (item(0, 0, grade=None, category=None),),
        )
        for board_no, board in enumerate(boards):
            for fact in (None, Fact('grade', 'Z', 'count', 0), Fact('all', '', 'total', 100_000),
                         Fact('all', '', 'count', 0), Fact('grade', 'Z', 'per_item', 0), Fact('all', '', 'total', -500)):
                with self.subTest(board=board_no, fact=fact):
                    facts = () if fact is None else (fact,)
                    dist = simulate_board_scenarios(board, facts, self.catalog)
                    value = summarize_distribution(dist)
                    self.assertGreaterEqual(value.low, 0)
                    for bound in (value.low, value.prediction, value.upper):
                        if bound is not None:
                            self.assertTrue(math.isfinite(bound))
                            self.assertGreaterEqual(bound, value.low)
                    if value.prediction is not None and value.upper is not None:
                        self.assertLessEqual(value.prediction, value.upper)
                    evidence = Evidence(board_low=value.low, board_prediction=value.prediction)
                    display, _ = calibrated_display_prediction(evidence, value, dist, facts, None)
                    cap = ev_optimal_bid_cap(dist, 100_000, 2_000_000)
                    for number in (display, cap):
                        if number is not None:
                            self.assertTrue(math.isfinite(number))
                            self.assertGreaterEqual(number, 0)

    def test_corrupt_r2_output_keeps_uncalibrated_prediction(self) -> None:
        value = replace(self.board_value, low=1_000_000, prediction=2_000_000, bid_value=1_200_000, upper=3_000_000)
        evidence = Evidence(board_low=1_000_000, board_prediction=2_000_000, board_bid_value=1_200_000)
        for delta in (math.nan, math.inf, -math.inf, 100.0, -100.0, None):
            with self.subTest(delta=delta):
                predict = Mock(return_value=delta)
                bundle = SimpleNamespace(residual_calibrator=SimpleNamespace(predict=predict),
                                         r2_meta={'live_switch_ready': True})
                with patch('auction_tycoon.local_ai.logging.getLogger'):
                    self.assertEqual(
                        calibrated_display_prediction(evidence, value, self.dist, (), bundle), (2_000_000, False),
                    )
                predict.assert_called_once()

    def test_empty_candidates_and_tiny_capture_are_safe(self) -> None:
        dist = replace(self.dist, non_z_catalog=(), non_z_missing=np.zeros_like(self.dist.non_z_missing))
        context = build_voi_context(dist, self.catalog)
        for title in CLUE_TITLES:
            with self.subTest(title=title):
                result = evaluate_clue_voi(title, 6_000, dist, self.board, (), self.catalog, context=context)
                self.assertGreaterEqual(result.voi, 0)

        free = empty_board_mask(frozenset({(0, 0), (-1, 0), (10, 12)}))
        self.assertEqual(free.shape, (10, 12))
        self.assertEqual(int(free.sum()), 119)
        for fill, shape in ((0, (1080, 1920, 3)), (255, (1080, 1920, 3)), (0, (10, 10, 3))):
            self.assertIsNone(red_outline(np.full(shape, fill, dtype=np.uint8)))

    def test_no_undefined_globals_or_personal_paths(self) -> None:
        special = {'__file__', '__name__', '__package__', '__path__', '__spec__', '__annotations__'}
        undefined = []
        personal_paths = []
        for directory in ('auction_tycoon', 'tools', 'tests'):
            for file in sorted((ROOT / directory).glob('*.py')):
                content = file.read_text(encoding='utf-8')
                if re.search(r'(?i)\b[a-z]:[\\/]+users[\\/]|/(?:home|Users)/[\w.-]+/|file:' r'///', content):
                    personal_paths.append(file.name)
                if directory == 'tests':
                    continue
                module = symtable.symtable(content, file.name, 'exec')
                available = set(dir(builtins)) | special | {
                    symbol.get_name() for symbol in module.get_symbols()
                    if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
                }
                scopes = [module]
                while scopes:
                    scope = scopes.pop()
                    undefined.extend(
                        f'{file.name}:{scope.get_lineno()}: {symbol.get_name()}'
                        for symbol in scope.get_symbols()
                        if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in available
                    )
                    scopes.extend(scope.get_children())
        self.assertEqual(undefined, [])
        self.assertEqual(personal_paths, [])

    def test_health_check_reports_loss_and_model_refresh_threshold(self) -> None:
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'matches').mkdir()
            (data / 'settlements').mkdir()
            matches = (
                ('case01', True, 'lost', 20, 900, 950),
                ('case02', True, 'won', -120, 600, 910),
                ('case03', False, 'won', -5_000, 80, 100),
            )
            for stamp, ready, outcome, pnl, raw, displayed in matches:
                payload = {'settlement': {'ready': ready, 'outcome': outcome, 'own_pnl': pnl, 'blind_box_value': 1_000},
                           'final_snapshots': [{'valuation': {'prediction': raw, 'display_prediction': displayed}}]}
                (data / 'matches' / f'{stamp}.json').write_text(json.dumps(payload), encoding='utf-8')
            rows = [{'stamp': f'clean{i}', 'reconciled': True, 'residual': 0} for i in range(20)]
            rows.append({'stamp': 'case02', 'reconciled': False, 'residual': 15})
            (data / 'settlements' / 'dataset.jsonl').write_text(
                '\n'.join(map(json.dumps, rows)), encoding='utf-8',
            )
            log = data / 'log.txt'
            log.write_text(
                '[10:00:00.000] [other] [ERROR] unrelated\n'
                '[10:01:00.000] [auction_tycoon] [ERROR] operation failed\n'
                'Traceback (most recent call last):\nNameError: sample\n', encoding='utf-8',
            )
            train_report = data / 'train_report.json'
            train_report.write_text('{"reconciled_live_count": 0}', encoding='utf-8')

            lines = health_lines(data, 1, log, train_report=train_report)
            self.assertEqual(len(lines), 5)
            self.assertIn('95.2%', lines[0])
            self.assertIn('case02 +15', lines[0])
            self.assertIn('MAPE 40.0%', lines[1])
            self.assertIn('MAPE 9.0%', lines[1])
            self.assertIn('[ALERT]', lines[2])
            self.assertIn('case02', lines[2])
            self.assertNotIn('case03', lines[2])
            self.assertIn('1 次，最近 10:01:00.000', lines[3])
            self.assertIn('新增 20 局', lines[4])
            self.assertIn('--auto-gate', lines[4])


if __name__ == '__main__':
    unittest.main()
