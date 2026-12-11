"""Compare AA7 confidence rules offline using completed blind-review JSONL.

Fill human_price and/or human_category and cite independent screenshot, item
details, or catalog evidence in each row's evidence field. Leave uncertain
fields blank. Keep the same stamp, row, and col as the evidence export.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
from time import process_time_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.settlement import _disputed_exact_price
from tools.review_settlement_labels import REGRESSION_GOLD


Cell = tuple[str, int, int]
Candidate = tuple[str, int]
Decision = tuple[int, str | None] | None
HIGH_PRICE = 500_000
SEVERE_ERROR = 100_000
FIT_MIN_MATCHES = 5
FIT_MIN_PRICES = 20
HOLDOUT_MIN_MATCHES = 3
HOLDOUT_MIN_PRICES = 10
HOLDOUT_MIN_WRONG_MATCHES = 2


def match_stamp(value):
    if type(value) is not str or datetime.strptime(value, '%Y%m%d_%H%M%S').strftime('%Y%m%d_%H%M%S') != value:
        raise ValueError(f'invalid match stamp {value!r}; expected YYYYMMDD_HHMMSS')
    return value


def index_rows(path):
    result = {}
    with path.open(encoding='utf-8-sig') as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            stamp, r, c = row.get('stamp'), row.get('row'), row.get('col')
            key = (match_stamp(stamp), r, c)
            if type(r) is not int or type(c) is not int or not (0 <= r < 10 and 0 <= c < 12):
                raise ValueError(f'{path}:{line_no}: invalid cell {key!r}')
            if key in result:
                raise ValueError(f'{path}:{line_no}: duplicate cell {key!r}')
            result[key] = row
    return result


def read_price(price):
    return price if type(price) is int and price > 0 else None


def read_text(text):
    return (text.strip() or None) if isinstance(text, str) else None


@dataclass
class VisualEvidence:
    sift: dict[Candidate, tuple[int, int]]
    sift_exact: dict[Candidate, tuple[int, int]]
    r1: dict | None
    current: Decision
    orientation_guard: bool = False
    catalog_geometry: Decision = None

    @classmethod
    def from_export(cls, diagnostics):
        diagnostics = diagnostics or {}
        sift, exact = {}, {}
        for raw in diagnostics.get('sift_candidates', ()):
            key = (raw['category'], raw['price'])
            score = (raw['support'], raw['total'])
            sift[key] = max(score, sift.get(key, (0, 0)))
            if (raw['width'], raw['height']) == (diagnostics['width'], diagnostics['height']):
                exact[key] = max(score, exact.get(key, (0, 0)))
        r1 = diagnostics.get('r1')
        pre = diagnostics.get('pre_reconciliation') or {}
        current = None
        if pre.get('ambiguous') is False and read_price(pre.get('price')) is not None:
            current = (pre['price'], pre.get('category'))
        geometry = diagnostics.get('catalog_geometry')
        verified = (geometry['price'], geometry['category']) if geometry else None
        return cls(sift, exact, r1, current, 'sift_price_conflict' in diagnostics, verified)

    def candidates(self):
        keys = set(self.sift)
        if self.r1 is not None:
            keys.add((self.r1['category'], self.r1['price']))
        return keys

    def price_features(self):
        categories = {}
        for category, price in sorted(self.candidates()):
            categories.setdefault(price, []).append(category)
        best = {price: max(self.sift.get((cat, price), (0, 0)) for cat in cats)
                for price, cats in categories.items()}
        ranked = sorted(best, key=best.__getitem__, reverse=True)
        for price, cats in categories.items():
            support, total = best[price]
            rival_price = next((other for other in ranked[:2] if other != price), None)
            rival_support = best[rival_price][0] if rival_price is not None else 0
            exact = max(self.sift_exact.get((cat, price), (0, 0))[0] for cat in cats)
            r1 = self.r1 or {}
            features = (support, total, support / total if total else 0.0,
                        support - rival_support, exact, support - exact, len(cats),
                        float(r1.get('price') == price), r1.get('similarity', 0.0), r1.get('margin', 0.0))
            yield price, cats[0] if len(cats) == 1 else None, features


@dataclass
class Review:
    cell: Cell
    price: int | None
    category: str | None
    visual: VisualEvidence


def join_reviews(evidence_rows, annotation_rows):
    regression_cells = REGRESSION_GOLD.keys() | {
        cell for cell, row in evidence_rows.items() if row.get('gold_role') == 'regression_only'
    }
    counts = Counter(evidence_cells=len(evidence_rows), annotation_cells=len(annotation_rows),
                     regression_cells_excluded=len(regression_cells & (evidence_rows.keys() | annotation_rows.keys())))
    reviews = []
    for cell, annotation in sorted(annotation_rows.items()):
        if cell in regression_cells:
            continue
        price = read_price(annotation.get('human_price'))
        category = read_text(annotation.get('human_category'))
        if price is None and category is None:
            counts['without_confirmed_price_or_category'] += 1
        elif not read_text(annotation.get('evidence')):
            counts['without_independent_evidence'] += 1
        elif cell not in evidence_rows:
            counts['without_matching_evidence_row'] += 1
        else:
            diagnostics = evidence_rows[cell].get('diagnostics')
            counts['without_segmentation_diagnostics'] += diagnostics is None
            reviews.append(Review(cell, price, category, VisualEvidence.from_export(diagnostics)))
    counts.update(independent_price_cells=sum(row.price is not None for row in reviews),
                  independent_category_cells=sum(row.category is not None for row in reviews))
    return reviews, dict(counts)


def audit_annotations(evidence_rows, annotations, reviews):
    """Score archived and current labels against the same independently inspected cells."""
    audit = {}
    for source in ('original', 'current'):
        by_field = {field: Counter(correct=0, wrong=0, no_reference=0, no_reading=0)
                    for field in ('grade', 'category', 'price')}
        stats = Counter(flagged_prices=0, high_value_wrong_prices=0, high_value_wrong_confirmations=0)
        errors = []
        for review in reviews:
            observed = evidence_rows[review.cell].get(source) or {}
            grade = read_text(annotations[review.cell].get('human_grade'))
            for field, gold in (('grade', grade), ('category', review.category), ('price', review.price)):
                if gold is None:
                    status = 'no_reference'
                elif observed.get(field) is None:
                    status = 'no_reading'
                else:
                    status = 'correct' if observed[field] == gold else 'wrong'
                by_field[field][status] += 1
            price = read_price(observed.get('price'))
            flagged = bool(observed.get('ambiguous'))
            stats['flagged_prices'] += flagged or price is None
            if price is not None and review.price is not None and price != review.price:
                high_value = max(price, review.price) >= HIGH_PRICE
                stats['high_value_wrong_prices'] += high_value
                stats['high_value_wrong_confirmations'] += high_value and not flagged
                pre = (evidence_rows[review.cell].get('diagnostics') or {}).get('pre_reconciliation') or {}
                errors.append({'cell': review.cell, 'reference_price': review.price, 'read_price': price,
                               'flagged': flagged, 'pre_reconciliation_price': pre.get('price') if source == 'current' else None})
        audit[source] = {'by_field': {field: dict(counts) for field, counts in by_field.items()},
                         'price_errors': errors, **stats}
    return audit


@dataclass(frozen=True)
class FixedThreshold:
    support: int = 8
    fraction: float = .60
    lead: int = 4
    ratio: float = 1.8
    r1_confirm_margin: float = .14

    def decision(self, visual: VisualEvidence) -> Decision:
        def sift_decision(scores):
            if not scores:
                return None
            (category, price), (support, total) = max(scores.items(), key=lambda item: item[1])
            rival = max((value[0] for key, value in scores.items() if key != (category, price)), default=0)
            if (support >= self.support and total > 0 and support / total >= self.fraction
                    and support >= self.ratio * rival and support - rival >= self.lead):
                return price, category
            return None

        exact = sift_decision(visual.sift_exact)
        choice = exact or sift_decision(visual.sift)
        disputed = bool(exact and visual.orientation_guard and _disputed_exact_price(
            exact[0], visual.sift_exact[exact[1], exact[0]][0], visual.sift,
        ))
        if choice is not None and not disputed:
            return choice
        r1_confirmation = None
        if (r1 := visual.r1) is not None:
            similarity, margin = r1['similarity'], r1['margin']
            eligible = (similarity >= .80 and margin >= .08) or (similarity >= .74 and margin >= .20)
            adopted = not visual.sift or margin >= .12 or similarity >= .85
            if eligible and adopted and margin >= self.r1_confirm_margin:
                r1_confirmation = r1['price'], r1['category']
                if not disputed or choice == r1_confirmation:
                    return r1_confirmation
        if (verified := visual.catalog_geometry) is not None and r1_confirmation in (None, verified):
            return verified
        return None


@dataclass(frozen=True)
class LogisticScorer:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, rows):
        features, labels, weights = [], [], []
        for row in rows:
            candidates = list(row.visual.price_features())
            for price, _, feature in candidates:
                features.append(feature)
                labels.append(price == row.price)
                weights.append(1 / len(candidates))
        if not labels or all(labels) or not any(labels):
            return None
        x = np.asarray(features, dtype=float)
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-6] = 1.0
        x = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        y = np.asarray(labels, dtype=float)
        weights = np.asarray(weights)
        penalty = np.diag([0.0] + [1.0] * (x.shape[1] - 1))
        beta = np.zeros(x.shape[1])
        for _ in range(40):
            p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
            gradient = x.T @ (weights * (p - y)) + penalty @ beta
            hessian = (x.T * (weights * p * (1 - p))) @ x + penalty
            step = np.linalg.solve(hessian, gradient)
            beta -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        return cls(mean, scale, beta)

    def score(self, visual):
        candidates = list(visual.price_features())
        if not candidates:
            return None, 0.0
        features = np.asarray([features for _, _, features in candidates])
        logits = (features - self.mean) / self.scale @ self.coefficients[1:] + self.coefficients[0]
        order = np.argsort(-logits, kind='stable')
        index = order[0]
        if len(order) > 1 and abs(logits[index] - logits[order[1]]) < 1e-8:
            return None, 0.0
        price, category, _ = candidates[index]
        return (price, category), float(1 / (1 + np.exp(-np.clip(logits[index], -30, 30))))


def fit_rank(rows, decisions, target):
    confirmed = sum(decision is not None for decision in decisions)
    wrong = [abs(pred[0] - row.price) for row, pred in zip(rows, decisions)
             if pred is not None and pred[0] != row.price]
    return abs(confirmed - target), len(wrong), sum(wrong)


def fit_fixed(rows, target):
    presets = ((6, .50, 2, 1.4), (7, .55, 3, 1.6), (8, .60, 4, 1.8),
               (9, .65, 5, 2.0), (10, .70, 6, 2.2), (12, .75, 7, 2.4))
    options = [FixedThreshold()] + [FixedThreshold(*sift, margin) for sift in presets
                                    for margin in (.10, .12, .14, .16, .18, .20, .24)]
    return min(options, key=lambda rule: fit_rank(rows, [rule.decision(row.visual) for row in rows], target))


def fit_logistic_threshold(rows, scorer, target):
    ranked = [scorer.score(row.visual) for row in rows]
    thresholds = {0.5, 1.0, *(score for _, score in ranked if score >= 0.5)}
    return min(sorted(thresholds), key=lambda threshold: fit_rank(
        rows, [choice if score >= threshold else None for choice, score in ranked], target))


def metrics(rows, decisions):
    price_rows = [(row, decision) for row, decision in zip(rows, decisions) if row.price is not None]
    category_rows = [(row, decision) for row, decision in zip(rows, decisions) if row.category is not None]
    confirmed = [(row, decision) for row, decision in price_rows if decision is not None]
    category_confirmed = [(row, decision) for row, decision in category_rows
                          if decision is not None and decision[1] is not None]
    errors = []
    for row, (price, _) in confirmed:
        if price != row.price:
            amount = abs(price - row.price)
            high = max(price, row.price) >= HIGH_PRICE
            errors.append({'cell': row.cell, 'actual': row.price, 'confirmed': price, 'absolute_error': amount,
                           'high_value': high, 'severe_high_value': high and amount >= SEVERE_ERROR})
    return {
        'price_labels': len(price_rows), 'confirmed_prices': len(confirmed), 'abstained_prices': len(price_rows) - len(confirmed),
        'price_coverage': len(confirmed) / len(price_rows) if price_rows else None,
        'wrong_prices': len(errors), 'wrong_price_amount': sum(error['absolute_error'] for error in errors),
        'high_value_wrong_prices': sum(error['high_value'] for error in errors),
        'severe_high_value_errors': sum(error['severe_high_value'] for error in errors),
        'category_labels': len(category_rows), 'confirmed_categories': len(category_confirmed),
        'wrong_categories': sum(row.category != result[1] for row, result in category_confirmed),
        'price_errors': errors,
    }


def candidate_recall(rows):
    counts = Counter(price_labels=0, price_found=0, category_labels=0, category_found=0,
                     both_labels=0, pair_found=0, no_candidates=0)
    missing_prices = []
    for row in rows:
        candidates = row.visual.candidates()
        counts['no_candidates'] += not candidates
        if row.price is not None:
            counts['price_labels'] += 1
            found = any(price == row.price for _, price in candidates)
            counts['price_found'] += found
            if not found:
                missing_prices.append(row.cell)
        if row.category is not None:
            counts['category_labels'] += 1
            counts['category_found'] += any(category == row.category for category, _ in candidates)
        if row.price is not None and row.category is not None:
            counts['both_labels'] += 1
            counts['pair_found'] += (row.category, row.price) in candidates
    return dict(counts, price_missing_cells=missing_prices)


def cpu_ms_per_cell(rows, predict):
    repetitions = max(3, 500 // len(rows))
    decisions = 0
    start = process_time_ns()
    # Accumulate several Windows CPU-clock ticks even for a small holdout.
    for _ in range(12):
        for _ in range(repetitions):
            for row in rows:
                predict(row.visual)
        decisions += len(rows) * repetitions
        elapsed = process_time_ns() - start
        if elapsed >= 50_000_000:
            return elapsed / (decisions * 1_000_000)
        repetitions *= 2
    return None


def evaluate(evidence_rows, annotation_rows, reference_cutoff=None):
    reviews, counts = join_reviews(evidence_rows, annotation_rows)
    if reference_cutoff is not None:
        match_stamp(reference_cutoff)
    report = {'status': 'insufficient_independent_labels', 'aa7_eligible': False, 'counts': counts,
              'sample_scope': 'Independently annotated cells in the supplied review cohort',
              'reference_cutoff': reference_cutoff, 'candidate_recall': candidate_recall(reviews),
              'label_audit': audit_annotations(evidence_rows, annotation_rows, reviews),
              'limits': {'fit_min_matches': FIT_MIN_MATCHES, 'fit_min_prices': FIT_MIN_PRICES,
                         'holdout_min_matches': HOLDOUT_MIN_MATCHES, 'holdout_min_prices': HOLDOUT_MIN_PRICES,
                         'holdout_min_wrong_matches': HOLDOUT_MIN_WRONG_MATCHES,
                         'high_price': HIGH_PRICE, 'severe_error_amount': SEVERE_ERROR}, 'reasons': []}
    price_matches = sorted({row.cell[0] for row in reviews if row.price is not None})
    holdout_size = max(HOLDOUT_MIN_MATCHES, (len(price_matches) + 3) // 4)
    if len(price_matches) < FIT_MIN_MATCHES + holdout_size:
        report['reasons'].append('too_few_matches_with_independently_verified_prices')
        return report
    fit_matches, holdout_matches = price_matches[:-holdout_size], price_matches[-holdout_size:]
    first_holdout = holdout_matches[0]
    fit = [row for row in reviews if row.cell[0] < first_holdout and row.price is not None]
    holdout = [row for row in reviews if row.cell[0] >= first_holdout]
    holdout_price_count = sum(row.price is not None for row in holdout)
    report['split'] = {'fit_price_matches': fit_matches, 'holdout_price_matches': holdout_matches,
                       'fit_price_cells': len(fit), 'holdout_price_cells': holdout_price_count,
                       'holdout_candidate_recall': candidate_recall(holdout)}
    if len(fit) < FIT_MIN_PRICES or holdout_price_count < HOLDOUT_MIN_PRICES:
        report['reasons'].append('too_few_independently_verified_prices_in_fit_or_holdout')
        return report
    scorer = LogisticScorer.fit(fit)
    if scorer is None:
        report['reasons'].append('fit_has_no_verified_correct_and_incorrect_candidate_prices')
        return report
    target = sum(row.visual.current is not None for row in fit)
    fixed_rule = fit_fixed(fit, target)
    cutoff = fit_logistic_threshold(fit, scorer, target)

    def logistic(visual):
        choice, score = scorer.score(visual)
        return choice if score >= cutoff else None

    current = metrics(holdout, [row.visual.current for row in holdout])
    retuned = metrics(holdout, [fixed_rule.decision(row.visual) for row in holdout])
    candidate = metrics(holdout, [logistic(row.visual) for row in holdout])
    default_rule = FixedThreshold()
    replay_mismatches = [row.cell for row in holdout + fit
                         if default_rule.decision(row.visual) != row.visual.current]
    fit_coverage = {'current_fixed': target / len(fit),
                    'retuned_fixed': sum(fixed_rule.decision(row.visual) is not None for row in fit) / len(fit),
                    'logistic': sum(logistic(row.visual) is not None for row in fit) / len(fit)}
    report.update(status='withheld', fit_price_coverage=fit_coverage,
                  fixed_thresholds=vars(fixed_rule), logistic_threshold=cutoff, current_rule_replay_mismatches=replay_mismatches,
                  holdout={'current_fixed': current, 'retuned_fixed': retuned, 'logistic': candidate})
    report['timing'] = {'scope': 'CPU decision on exported SIFT/R1 results; excludes segmentation, SIFT and R1 inference',
                        'cell_count': len(holdout),
                        'current_fixed_ms_per_cell': None if replay_mismatches else cpu_ms_per_cell(holdout, default_rule.decision),
                        'retuned_fixed_ms_per_cell': cpu_ms_per_cell(holdout, fixed_rule.decision),
                        'logistic_ms_per_cell': cpu_ms_per_cell(holdout, logistic)}
    reasons = report['reasons']
    if reference_cutoff is None or reference_cutoff >= first_holdout:
        reasons.append('holdout_not_proven_unseen_by_frozen_recognizers_and_prior_threshold_selection')
    if replay_mismatches:
        reasons.append('current_rule_replay_differs_from_exported_decision')
    baselines = current, retuned
    if any(len({error['cell'][0] for error in row['price_errors']}) < HOLDOUT_MIN_WRONG_MATCHES for row in baselines):
        reasons.append('too_few_independently_verified_wrong_confirmations_across_holdout_matches')
    if any(candidate['confirmed_prices'] != row['confirmed_prices'] for row in baselines):
        reasons.append('holdout_price_confirmation_coverage_differs')
    if any(candidate['wrong_prices'] >= row['wrong_prices'] for row in baselines):
        reasons.append('logistic_did_not_reduce_wrong_prices_against_both_baselines')
    severe = {error['cell'] for error in candidate['price_errors'] if error['severe_high_value']}
    if any(severe - {error['cell'] for error in row['price_errors'] if error['severe_high_value']} for row in baselines):
        reasons.append('new_severe_high_value_error')
    if not reasons:
        report.update(status='passed_offline_comparison', aa7_eligible=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True, help='Pre-reconciliation recognition evidence JSONL')
    parser.add_argument('--annotations', type=Path, required=True, help='Independently reviewed blind JSONL')
    parser.add_argument('--reference-cutoff', help='Latest match used by frozen SIFT/R1 assets or previous threshold selection (YYYYMMDD_HHMMSS)')
    args = parser.parse_args()
    try:
        report = evaluate(index_rows(args.evidence), index_rows(args.annotations), args.reference_cutoff)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
