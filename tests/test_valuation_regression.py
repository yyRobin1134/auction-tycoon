from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import mean
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import qualifies_for_final_bid_buffer
from auction_tycoon.facts import Fact, parse_fact
from auction_tycoon.strategy import BID_STEP, BOARD_CAPACITY, STARTING_BID, Evidence, Limits
from auction_tycoon.valuation import estimate_board, load_catalog, simulate_board_scenarios


def load_frames_13() -> list[dict]:
    raw = json.loads((ROOT / 'tests' / 'fixtures' / 'frames_13.json').read_text('utf-8'))
    for case in raw:
        case['board'] = tuple(
            BoardItem(**{**item, 'visible_cells': tuple(map(tuple, item['visible_cells']))})
            for item in case['board']
        )
        case['facts'] = tuple(Fact(**row) for row in case['facts'])
    return raw


class TestValuationRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.cases = load_frames_13()

    def test_cached_13_and_73_low_coverage_regression(self) -> None:
        errors = []
        for case in self.cases:
            val = estimate_board(case['board'], case['facts'], self.catalog)
            evidence = Evidence(
                display_range=case['display'],
                board_low=val.low,
                board_prediction=val.prediction,
                board_bid_value=val.bid_value,
                board_supported_prediction=val.supported_prediction,
                whole_total=val.whole_total,
                final_bid_buffer_allowed=qualifies_for_final_bid_buffer(val),
            )
            pred = evidence.estimate()[1]
            errors.append(abs(pred - case['actual']) / case['actual'])
            cost = 100_000 + (case['spend'] or 0)
            cap = Limits().cap(evidence, cost, case['balance'])
            if cap is not None and cap >= STARTING_BID:
                grid = STARTING_BID + (cap - STARTING_BID) // BID_STEP * BID_STEP
                self.assertLessEqual(grid, case['actual'] - cost, case['name'])
                if evidence.final_bid_buffer_allowed:
                    base_ev = replace(evidence, final_bid_buffer_allowed=False)
                    base_cap = Limits().cap(base_ev, cost, case['balance']) or 0
                    base_grid = 0 if base_cap < STARTING_BID else STARTING_BID + (base_cap - STARTING_BID) // BID_STEP * BID_STEP
                    if grid > base_grid:
                        self.assertLessEqual(grid, case['actual'] - cost - 500_000, case['name'])
        self.assertLess(mean(errors), 0.18)

        rng = random.Random(5885)
        low_errors = []
        for case in self.cases:
            board = case['board']
            for mask in ('tl', 'br', 'random', 'select'):
                for fraction in (.43, .6):
                    if mask == 'tl':
                        ranked = sorted(board, key=lambda i: (i.row, i.col))
                    elif mask == 'br':
                        ranked = sorted(board, key=lambda i: (-i.row, -i.col))
                    else:
                        ranked = rng.sample(board, len(board))
                    if mask == 'select':
                        ranked = [i for i in ranked if i.grade not in ('Z', 'S') or (i.grade == 'S' and rng.random() < .5)]
                    board_slice = tuple(ranked[:round(len(board) * fraction)])
                    visible = {cell for i in board_slice for cell in i.visible_cells}
                    if 24 <= len(visible) < 65:
                        val = estimate_board(board_slice, case['facts'], self.catalog)
                        ev = Evidence(board_low=val.low, board_prediction=val.prediction,
                                      board_bid_value=val.bid_value, board_supported_prediction=val.supported_prediction)
                        low_errors.append(abs(ev.estimate()[1] - case['actual']) / case['actual'])
        self.assertEqual(len(low_errors), 73)
        self.assertLess(mean(low_errors), 0.25)

    def test_unseen_z_scenarios_and_confirmed_no_z(self) -> None:
        # 1) 确认无 Z（最高品质为 S 或 Z 件数为 0）时，不抽取未见 Z，且预测不高于无约束状态
        for case in self.cases:
            if any(item.grade == 'Z' for item in case['board']):
                continue
            base = estimate_board(case['board'], case['facts'], self.catalog)
            no_z_grade = estimate_board(case['board'], case['facts'] + (Fact('grade', 'S', 'highest_grade', 1),), self.catalog)
            no_z_count = estimate_board(case['board'], case['facts'] + (Fact('grade', 'Z', 'count', 0),), self.catalog)
            self.assertLessEqual(no_z_grade.prediction, base.prediction, case['name'])
            self.assertLessEqual(no_z_count.prediction, base.prediction, case['name'])
            dist = simulate_board_scenarios(case['board'], case['facts'] + (Fact('grade', 'Z', 'count', 0),), self.catalog)
            self.assertEqual(int(dist.unseen_z_count.sum()), 0, case['name'])

        # 2) 低覆盖且 Z 尚未现身时，未见 Z 情景抽取满足物理占格上界且在 Z 线索确认后归零
        case_with_z = next(c for c in self.cases if any(i.grade == 'Z' for i in c['board']))
        partial = tuple(i for i in case_with_z['board'] if i.grade != 'Z')[:8]
        dist_open = simulate_board_scenarios(partial, (), self.catalog)
        self.assertGreater(int(dist_open.unseen_z_count.sum()), 0)
        self.assertTrue(((dist_open.used_cells + dist_open.unseen_z_cells) <= BOARD_CAPACITY).all())
        dist_z_done = simulate_board_scenarios(partial, (Fact('grade', 'Z', 'count', 1),), self.catalog)
        self.assertEqual(int(dist_z_done.unseen_z_count.sum()), 0)

    def test_highest_value_grade_and_cells_constraints(self) -> None:
        latest = self.cases[-1]
        base = estimate_board(latest['board'], latest['facts'], self.catalog)
        max_price_fact = parse_fact('随机1件最高价值藏品的价值为1,500,000')
        constrained = estimate_board(latest['board'], latest['facts'] + (max_price_fact,), self.catalog)
        self.assertLess(constrained.prediction, base.prediction)
        self.assertIsNone(constrained.premium_range)
        ev = Evidence(
            display_range=latest['display'],
            board_low=constrained.low,
            board_prediction=constrained.prediction,
            board_bid_value=constrained.bid_value,
            board_supported_prediction=constrained.supported_prediction,
        )
        cap = Limits().cap(ev, 100_000 + latest['spend'], latest['balance'])
        self.assertLessEqual(cap, latest['actual'] - (100_000 + latest['spend']))

        # Synthesize highest_value item capping all other items on board
        board_no_z = tuple(item for item in latest['board'] if item.grade != 'Z')
        v_with_z = estimate_board(board_no_z, (), self.catalog)
        v_no_z = estimate_board(board_no_z, (Fact('grade', 'S', 'highest_grade', 1),), self.catalog)
        self.assertLess(v_no_z.prediction, v_with_z.prediction)

        # max_cells constraint
        dashed = BoardItem(0, 0, None, None, None, 'S', '收藏纪念', ((0, 0),), False)
        v_all = estimate_board((dashed,), (), self.catalog)
        v_4 = estimate_board((dashed,), (Fact('all', '', 'max_cells', 4),), self.catalog)
        self.assertNotEqual(v_all.prediction, v_4.prediction)


if __name__ == '__main__':
    unittest.main()
