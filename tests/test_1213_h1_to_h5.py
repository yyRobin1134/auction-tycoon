import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.facts import Fact
from auction_tycoon.simulator import _parse_board, _parse_facts, compare_strategies, load_backtest_cases
from auction_tycoon.valuation import (ARCHIVED_GRADE_COUNTS, GRADE_PRIOR_COUNTS, Z_COUNT_PRIOR, load_catalog,
                                      possible_highest_grades, simulate_board_scenarios, summarize_distribution,
                                      weighted_percentile)
from auction_tycoon.voi import (_adaptive_value_bins, _partition_keys_for_clue, _unclipped_values,
                                build_voi_context, evaluate_clue_voi)


FIXTURES = ROOT / 'tests' / 'fixtures'


class Test1213H1ToH5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        fixture = json.loads((FIXTURES / 'valuation_102023.json').read_text(encoding='utf-8'))
        cls.board = _parse_board(fixture['final']['board'])
        cls.facts = _parse_facts(fixture['final']['facts'])
        cls.dist = simulate_board_scenarios(cls.board, cls.facts, cls.catalog)
        cls.round4_board = _parse_board(fixture['round4']['board'])
        cls.round4_facts = _parse_facts(fixture['round4']['facts'])
        cls.round4_dist = simulate_board_scenarios(cls.round4_board, cls.round4_facts, cls.catalog)

    def test_h1_bound_z_prices_and_positive_mean_presence(self) -> None:
        self.assertEqual(possible_highest_grades(self.board, self.facts), ('Z',))
        positive = self.dist.weights > 0
        visible_z = (self.dist.qualities == 'Z').sum(axis=1)
        self.assertTrue(np.all((visible_z + self.dist.unseen_z_count)[positive] >= 1))
        idx = next(i for i, item in enumerate(self.dist.sampled) if (item.row, item.col) == (1, 7))
        self.assertTrue(np.all(self.dist.qualities[positive, idx] == 'Z'))
        self.assertEqual(weighted_percentile(self.dist.corrected[:, idx], self.dist.weights, 0.50), 1_200_000)
        self.assertGreaterEqual(summarize_distribution(self.dist).low, 6_300_000)

    def test_h1_zero_means_imply_absence_and_positive_mean_can_locate_hidden_z(self) -> None:
        board = (next(item for item in self.board if item.grade == 'A' and item.cells),)
        for metric, value in (('per_item', 1_200_000), ('per_cell', 450_000)):
            with self.subTest(metric=metric):
                absent = simulate_board_scenarios(board, (Fact('grade', 'Z', metric, 0),), self.catalog)
                self.assertIn('Z', absent.absent_grades)
                self.assertFalse(absent.unseen_z_count.any())
                present = simulate_board_scenarios(board, (Fact('grade', 'Z', metric, value),), self.catalog)
                self.assertEqual(present.top_grades, ('Z',))
                self.assertTrue(np.all(present.unseen_z_count[present.weights > 0] >= 1))
                self.assertTrue(np.all(present.unseen_z_price[present.weights > 0] > 0))

    def test_h2_closed_category_correction_does_not_consume_dark_value(self) -> None:
        dist = self.dist
        self.assertIn('收藏纪念', dist.complete_categories)
        self.assertGreater(weighted_percentile(dist.extra, dist.weights, 0.50), 0)
        self.assertEqual(weighted_percentile(np.maximum(dist.extra - dist.accounted_value, 0), dist.weights, 0.50), 0)
        dark_value = dist.non_z_missing * dist.non_z_density + dist.unseen_z_price
        self.assertGreater(weighted_percentile(dark_value, dist.weights, 0.50), 0)
        np.testing.assert_allclose(_unclipped_values(dist), dist.projected)
        memorial_subtotal = (dist.corrected * (dist.categories == '收藏纪念')).sum(axis=1)
        memorial_gap = np.maximum(4_050_000 - memorial_subtotal, 0)
        closed_axis = (memorial_gap > 0) & np.isclose(dist.extra, memorial_gap)
        self.assertGreater(np.count_nonzero(closed_axis & (dist.weights > 0)), 0)
        np.testing.assert_allclose(dist.projected[closed_axis], (dist.modeled + dark_value)[closed_axis])

    def test_h3_rate_partitions_and_small_span_guard(self) -> None:
        dist, board, facts = self.round4_dist, self.round4_board, self.round4_facts
        ctx = build_voi_context(dist, self.catalog)
        for title in ('工业物资类藏品的平均单件价值为', '工业物资类藏品的平均每格价值为',
                      '所有a级藏品的平均单件价值为', '所有a级藏品的平均每格价值为'):
            with self.subTest(title=title):
                keys, _, supported = _partition_keys_for_clue(title, dist, board, facts, ctx)
                self.assertTrue(supported)
                draws = keys if isinstance(keys[0], list) else [keys]
                self.assertTrue(all(len(set(draw)) >= 3 for draw in draws))
        for grade in ('b', 'c'):
            for label in ('单件', '每格'):
                title = f'所有{grade}级藏品的平均{label}价值为'
                with self.subTest(title=title):
                    self.assertEqual(evaluate_clue_voi(title, 4_000, dist, board, facts, self.catalog, context=ctx).voi, 0)
        supported_weights = np.array([1., 1., 1., 1., 0.])
        rates = np.array([0., 5_000., 10_000., 14_999., 10_000_000.])
        self.assertEqual(_adaptive_value_bins(rates, supported_weights), [0] * 5)

    def test_h3_paired_rates_are_scored_as_totals(self) -> None:
        dist, board, facts = self.round4_dist, self.round4_board, self.round4_facts
        ctx = build_voi_context(dist, self.catalog)
        for title, fact in (('工业物资类藏品的平均单件价值为', Fact('category', '工业物资', 'count', 2)),
                            ('所有a级藏品的平均每格价值为', Fact('grade', 'A', 'cells', 2))):
            with self.subTest(title=title), patch('auction_tycoon.voi._adaptive_value_bins',
                                                 wraps=_adaptive_value_bins) as bins:
                keys, _, supported = _partition_keys_for_clue(title, dist, board, facts + (fact,), ctx)
                self.assertTrue(supported)
                self.assertIsNotNone(keys)
                self.assertTrue(any(call.kwargs.get('total') is True for call in bins.call_args_list))

    def test_h4_reconciled_priors_and_archive_gate(self) -> None:
        self.assertEqual(ARCHIVED_GRADE_COUNTS, {'C': 360, 'B': 324, 'A': 853, 'S': 651, 'Z': 102})
        self.assertAlmostEqual(sum(GRADE_PRIOR_COUNTS.values()), 1294)
        self.assertLess(Z_COUNT_PRIOR[0], 0.375)
        self.assertGreater(Z_COUNT_PRIOR[-1], 0.020)
        self.assertAlmostEqual(sum(Z_COUNT_PRIOR), 1.0)
        archive = load_backtest_cases(FIXTURES / 'backtest_cases.json')
        report = compare_strategies(archive, self.catalog)['ev_optimal']
        self.assertEqual((report.cases_evaluated, report.unsafe_count), (15, 0))

    def test_h5_release_manifest(self) -> None:
        manifest = json.loads((ROOT / 'auction_tycoon' / 'plugin.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(tuple(map(int, manifest['version'].split('.'))), (1, 2, 13))
        self.assertGreaterEqual(manifest['versionCode'], 23)

    def test_h5_bundled_training_report_passed_deployment_gates(self) -> None:
        report = json.loads((ROOT / 'auction_tycoon' / 'ml' / 'train_report.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(report['reconciled_live_count'], 67)
        self.assertGreaterEqual(report['r1_embedder']['z_holdout_sim080_acc'], 0.90)
        self.assertGreaterEqual(report['r2_calibrator']['pure_live_matches'], 66)
        self.assertGreaterEqual(report['r3_rival']['samples'], 66)
        gate = report['auto_gate']
        self.assertTrue(gate['passed'] and gate['deployed'])
        self.assertGreaterEqual(gate['live_backtest']['cases'], 66)
        self.assertEqual(gate['live_backtest']['ev_unsafe'], 0)
        self.assertEqual((gate['arch_backtest']['cases'], gate['arch_backtest']['ev_unsafe']), (15, 0))
