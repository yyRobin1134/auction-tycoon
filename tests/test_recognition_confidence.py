import json
from pathlib import Path
import tempfile
import unittest

from tools.evaluate_recognition_confidence import (
    FixedThreshold, LogisticScorer, VisualEvidence, candidate_recall, evaluate,
    index_rows, join_reviews, metrics,
)
from tools.review_settlement_labels import REGRESSION_GOLD


def template(category, price, support, total=20, width=2, height=1):
    return dict(category=category, price=price, support=support, total=total, width=width, height=height)


def diagnostics(candidates, current_price, current_category='actual', *, ambiguous=False, r1=None):
    return {'width': 2, 'height': 1, 'sift_candidates': candidates, 'r1': r1,
            'pre_reconciliation': {'price': current_price, 'category': current_category, 'ambiguous': ambiguous}}


def annotation(price=None, category=None, *, source='Independent comparison with the item icon on card S-24'):
    return {'human_price': price, 'human_category': category, 'evidence': source}


def cohort(wrong=True):
    evidence, annotations = {}, {}
    for day in range(1, 9):
        stamp = f'202612{day:02d}_100000'
        for col in range(4):
            cell = (stamp, 0, col)
            price = 700_000 if col == 0 else 100_000
            is_wrong = wrong and col == 0
            chosen = price + 200_000 if is_wrong else price
            category = 'wrong' if is_wrong else 'actual'
            r1 = dict(price=price, category='actual', similarity=.98, margin=.39)
            pre = diagnostics([template(category, chosen, 18), template('other', price + 50_000, 7)],
                              chosen, category, r1=r1)
            evidence[cell] = {'diagnostics': pre, 'current': dict(price=42), 'original': dict(price=43)}
            annotations[cell] = annotation(price, 'actual')
    return evidence, annotations


class RecognitionConfidenceTests(unittest.TestCase):
    def test_documented_regressions_and_machine_answers_cannot_supply_labels(self):
        first = ('20261210_100000', 0, 0)
        second = (first[0], 0, 1)
        third = (first[0], 0, 2)
        evidence = {cell: {'independent_gold': gold} for cell, gold in REGRESSION_GOLD.items()}
        evidence[first] = {'original': {'price': 400}, 'current': {'price': 400}, 'independent_gold': {'price': 400}}
        evidence[second] = {'diagnostics': diagnostics([], None, ambiguous=True)}
        annotations = {cell: annotation(gold['price'], gold['category']) for cell, gold in REGRESSION_GOLD.items()}
        annotations.update({first: annotation(400, source='  '), second: annotation(), third: annotation(300)})

        report = evaluate(evidence, annotations)
        self.assertEqual(report['status'], 'insufficient_independent_labels')
        self.assertFalse(report['aa7_eligible'])
        self.assertEqual(report['counts']['independent_price_cells'], 0)
        self.assertEqual(report['counts']['regression_cells_excluded'], 2)
        self.assertEqual(report['counts']['without_independent_evidence'], 1)
        self.assertEqual(report['counts']['without_confirmed_price_or_category'], 1)
        self.assertEqual(report['counts']['without_matching_evidence_row'], 1)
        self.assertNotIn('holdout', report)

    def test_holdout_is_chronological_and_holdout_labels_do_not_change_fit(self):
        evidence, annotations = cohort()
        report = evaluate(evidence, annotations)
        self.assertFalse(report['aa7_eligible'])
        self.assertEqual(report['status'], 'withheld')
        self.assertIn('holdout_not_proven_unseen_by_frozen_recognizers_and_prior_threshold_selection', report['reasons'])
        self.assertEqual(report['split']['fit_price_cells'], 20)
        self.assertEqual(report['split']['holdout_price_cells'], 12)
        self.assertLess(max(report['split']['fit_price_matches']), min(report['split']['holdout_price_matches']))
        self.assertEqual(report['current_rule_replay_mismatches'], [])
        self.assertEqual(report['holdout']['current_fixed']['wrong_prices'], 3)
        self.assertEqual(report['holdout']['current_fixed']['wrong_price_amount'], 600_000)
        self.assertEqual(report['holdout']['current_fixed']['severe_high_value_errors'], 3)
        self.assertEqual(report['holdout']['logistic']['wrong_prices'], 0)
        self.assertGreater(report['timing']['current_fixed_ms_per_cell'], 0)
        self.assertEqual(report['split']['holdout_candidate_recall']['price_found'], 12)

        clean = evaluate(evidence, annotations, reference_cutoff='20261205_100000')
        self.assertEqual(clean['status'], 'passed_offline_comparison')
        self.assertTrue(clean['aa7_eligible'])

        for cell in annotations:
            if cell[0] in report['split']['holdout_price_matches']:
                annotations[cell] = annotation(752_000, 'another')
        changed = evaluate(evidence, annotations, reference_cutoff='20261205_100000')
        self.assertEqual(changed['fixed_thresholds'], report['fixed_thresholds'])
        self.assertEqual(changed['logistic_threshold'], report['logistic_threshold'])
        self.assertEqual(changed['holdout']['logistic']['confirmed_prices'], report['holdout']['logistic']['confirmed_prices'])
        self.assertEqual(changed['holdout']['current_fixed']['wrong_prices'], 12)
        self.assertNotIn('holdout_not_proven_unseen_by_frozen_recognizers_and_prior_threshold_selection', changed['reasons'])

    def test_no_verified_wrong_confirmations_means_no_adoption(self):
        evidence, annotations = cohort(wrong=False)
        report = evaluate(evidence, annotations, reference_cutoff='20261205_100000')
        self.assertEqual(report['status'], 'withheld')
        self.assertIn('too_few_independently_verified_wrong_confirmations_across_holdout_matches', report['reasons'])

    def test_price_can_be_scored_when_category_remains_uncertain(self):
        first = ('20261210_100000', 0, 0)
        second = (first[0], 0, 1)
        third = (first[0], 0, 2)
        visual = diagnostics([template('a', 500, 18), template('b', 500, 19), template('a', 600, 8)],
                             500, 'b', ambiguous=True)
        evidence = {cell: {'diagnostics': visual} for cell in (first, second, third)}
        reviews, _ = join_reviews(evidence, {first: annotation(500), second: annotation(category='b'),
                                             third: annotation(400, 'a')})
        scorer = LogisticScorer.fit([reviews[0]])
        self.assertIsNotNone(scorer)
        self.assertEqual(scorer.score(reviews[0].visual)[0], (500, None))
        self.assertEqual(candidate_recall(reviews), dict(price_labels=2, price_found=1, category_labels=2,
                                                         category_found=2, both_labels=1, pair_found=0,
                                                         no_candidates=0, price_missing_cells=[third]))
        score = metrics(reviews, [(500, None), (600, 'a'), None])
        self.assertEqual(score['confirmed_prices'], 1)
        self.assertEqual(score['wrong_prices'], 0)
        self.assertEqual(score['wrong_categories'], 1)

    def test_fixed_replay_prefers_trusted_exact_orientation_and_falls_back_to_r1(self):
        upright = template('a', 500, 14)
        rotated = template('b', 600, 19, width=1, height=2)
        raw = VisualEvidence.from_export(diagnostics([upright, rotated], 500, 'a'))
        self.assertEqual(FixedThreshold().decision(raw), (500, 'a'))
        self.assertEqual(list(raw.price_features())[1][2][5], 19)

        r1 = dict(price=700, category='c', similarity=.77, margin=.22)
        raw = VisualEvidence.from_export(diagnostics([template('a', 500, 3)], 700, 'c', r1=r1))
        self.assertEqual(FixedThreshold().decision(raw), (700, 'c'))
        raw.r1['margin'] = .13
        self.assertIsNone(FixedThreshold().decision(raw))

    def test_duplicate_json_lines_cannot_silently_override_annotations(self):
        row = json.dumps({'stamp': '20261210_100000', 'row': 0, 'col': 0})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'labels.jsonl'
            path.write_text(row + '\n' + row, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate cell'):
                index_rows(path)


if __name__ == '__main__':
    unittest.main()
