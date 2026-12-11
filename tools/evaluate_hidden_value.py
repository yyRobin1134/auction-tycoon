"""Offline terminal replay with match-held-out calibration and one change per comparison."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.clue_policy import qualifies_for_final_bid_buffer
from auction_tycoon.item_priors import count_items
from auction_tycoon.local_ai import calibrated_display_prediction
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.simulator import load_recorded_matches
from auction_tycoon.strategy import BID_STEP, Evidence
from auction_tycoon.valuation import (load_catalog, rival_display_estimate, simulate_board_scenarios,
                                     summarize_distribution, weighted_percentile)
from tools.data_paths import default_data_dir
from tools.evaluate_item_priors import archive_settlements, count_inputs, folds, load_settlements
from tools.hidden_value_calibration import (ComponentExample, apply_hidden_components, component_features,
                                            component_predictions, component_targets, fit_hidden_components,
                                            hidden_targets)
from tools.train_local_ai import _build_tabular_datasets, _fit_r2_calibrator


@dataclass(frozen=True)
class _DisplayEvidence(Evidence):
    guidance_scale: float = 1.0

    def display_guidance(self) -> tuple[int, float]:
        guide, strength = super().display_guidance()
        return guide, strength * self.guidance_scale


@dataclass(frozen=True)
class _FoldR2:
    coefficients: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def predict(self, features: np.ndarray) -> float:
        return float(self.coefficients[0] + ((features - self.mean) / self.scale) @ self.coefficients[1:])


class MissingTerminalPrediction(ValueError):
    """The terminal frame does not support an AA22 estimate."""


def _evidence(case, value, guidance=1.0):
    return _DisplayEvidence(display_range=case.display_range, board_low=value.low, board_prediction=value.prediction,
                            board_bid_value=value.bid_value, board_supported_prediction=value.supported_prediction,
                            whole_total=value.whole_total, board_cells=value.cells, guidance_scale=guidance,
                            final_bid_buffer_allowed=qualifies_for_final_bid_buffer(value))


def observed_quote(snapshots):
    """Read quote history only from the prefix ending at the evaluated snapshot."""
    tail = snapshots[-1]
    highest = tail.get('rival_highest_seen')
    if type(highest) is not int or highest <= 0:
        return None, bool(tail.get('early_final')), False
    increasing = []
    for frame in snapshots:
        seen = frame.get('rival_highest_seen')
        if type(seen) is int and 0 < seen <= highest and (not increasing or seen > increasing[-1]):
            increasing.append(seen)
    return highest, bool(tail.get('early_final')), any(b - a >= 2 * BID_STEP for a, b in zip(increasing, increasing[1:]))


def _stages(case, dist, risk, r2, quote, guidance=1.0):
    value = summarize_distribution(dist)
    evidence = _evidence(case, value, guidance)
    raw, _ = calibrated_display_prediction(evidence, value, dist, case.facts, None, risk_evidence=risk)
    calibrated, used = calibrated_display_prediction(evidence, value, dist, case.facts, r2, risk_evidence=risk)
    highest, early, jump = quote
    fusion = (rival_display_estimate(dist, value, calibrated, highest, early_final=early, has_large_jump=jump)
              if calibrated and highest else None)
    if calibrated is None or raw is None:
        raise MissingTerminalPrediction(f'Missing display prediction for {case.name}')
    if dist.whole_value is not None:
        if value.prediction is None or value.upper is None:
            raise MissingTerminalPrediction(f'Missing scenario bounds for {case.name}')
        bounds = [value.low, value.upper]
    else:
        bounds = [weighted_percentile(dist.projected, dist.weights, p) for p in (.10, .90)]
    return {'base': value.prediction or value.low, 'display_rules': raw, 'r2': calibrated,
            'rival': fusion[0] if fusion is not None else calibrated, 'r2_used': used,
            'scenario_p10_p90': bounds}


def fit_terminal_models(data_dir, train, settlements, archived, priors_by_match, catalog, reviewed):
    """Fit the AA22 models with the supplied count inputs and explicit training matches."""
    priors = count_items(priors_by_match.values())
    # The training entry emits one real terminal row per case. The corpus is
    # ignored here so only the training side of these same historical matches fits R2.
    allowed = {case.name for case in train}
    excluded = frozenset(path.stem for path in (data_dir / 'matches').glob('*.json') if path.stem not in allowed)
    datasets, _ = _build_tabular_datasets(data_dir, item_priors=priors, excluded_matches=excluded)
    if datasets['live'] is None:
        raise ValueError('No eligible real R2 training rows')
    x, response, groups = datasets['live']
    if set(groups) - {f'live_{stamp}' for stamp in allowed}:
        raise ValueError('R2 training includes matches outside the training fold')
    r2 = _FoldR2(*_fit_r2_calibrator(x, response))

    component_train, training_gaps = [], Counter()
    for case in train:
        dist = simulate_board_scenarios(case.board, case.facts, catalog, item_priors=priors)
        target, gap = hidden_targets(dist.visible_footprint, settlements[case.name], archived[case.name],
                                     board=case.board, reviewed=reviewed.get(case.name))
        if target is not None:
            component_train.append(ComponentExample(component_features(dist, case.board, case.facts, catalog),
                                                    target, case.name))
        if gap is not None:
            training_gaps[gap] += 1
    component_model = fit_hidden_components(component_train)
    return priors, r2, component_model, {
        'prior_training_matches': len(priors_by_match), 'r2_training_matches': len(groups),
        'hidden_training_matches': len(component_train), 'hidden_training_exclusions': dict(training_gaps),
        'label_counts': component_model.training_counts,
    }


def terminal_variants(case, snapshots, catalog, priors, r2, component_model):
    """Predict one captured terminal prefix without reading any settlement fields."""
    dist = simulate_board_scenarios(case.board, case.facts, catalog, item_priors=priors)
    shape = component_features(dist, case.board, case.facts, catalog)
    quote = observed_quote(snapshots)
    risk = _evidence(case, summarize_distribution(simulate_board_scenarios(case.board, case.facts, catalog)))
    bundle = SimpleNamespace(residual_calibrator=r2, r2_meta={'live_switch_ready': True})
    variants = {'baseline': _stages(case, dist, risk, bundle, quote)}
    switches = {'z_probability': {'z_probability': True}, 'z_value': {'z_value': True},
                'non_z': {'non_z': True}, 'components': {'z_probability': True, 'z_value': True, 'non_z': True}}
    for key, switches_on in switches.items():
        changed = apply_hidden_components(dist, shape, component_model, **switches_on)
        variants[key] = _stages(case, changed, risk, bundle, quote)
    for key, strength in (('half_screen_pull', .5), ('no_screen_pull', 0.0)):
        variants[key] = _stages(case, dist, risk, bundle, quote, strength)
    return dist, shape, quote, variants


def _fold(data_dir, name, train, test, settlements, archived, reports, priors_by_match, catalog, reviewed):
    held = {case.name for case in test}
    eligible = {stamp: row for stamp, row in priors_by_match.items() if stamp not in held}
    priors, r2, component_model, fit = fit_terminal_models(data_dir, train, settlements, archived, eligible,
                                                          catalog, reviewed)
    out = []
    for case in test:
        dist, shape, quote, variants = terminal_variants(case, archived[case.name]['final_snapshots'],
                                                        catalog, priors, r2, component_model)
        target, gap = hidden_targets(dist.visible_footprint, settlements[case.name], archived[case.name],
                                     board=case.board, reviewed=reviewed.get(case.name))
        aligned = component_targets(shape, target) if target is not None else (None, None, None)
        full_hidden = (None if target is None else
                       {'z_present': target.z_present, 'z_value': target.z_value, 'non_z_value': target.non_z_value})
        out.append({'match': case.name, 'actual': case.actual, 'visible_cells': dist.cells,
                    'observed_quote': quote[0], 'variant': variants,
                    'hidden_targets': full_hidden, 'hidden_target_exclusion': gap, 'aligned_targets': aligned,
                    'component_before': component_predictions(shape),
                    'component_after': component_predictions(shape, component_model)})
    reports.append({'name': name, **fit, 'held_out': sorted(held)})
    return out


def _point_metrics(rows, variant, stage):
    errors = [row['variant'][variant][stage] - row['actual'] for row in rows]
    relative = [err / row['actual'] for err, row in zip(errors, rows)]
    return {'matches': len(rows), 'mae': float(np.mean(np.abs(errors))), 'bias_amount': float(np.mean(errors)),
            'mape': float(np.mean(np.abs(relative))), 'bias': float(np.mean(relative))}


def _interval_metrics(rows, variant):
    ranges = [row['variant'][variant]['scenario_p10_p90'] for row in rows]
    below = sum(row['actual'] < lo for row, (lo, _) in zip(rows, ranges))
    above = sum(row['actual'] > hi for row, (_, hi) in zip(rows, ranges))
    return {'below_p10': below, 'above_p90': above, 'outside': above + below,
            'mean_width': float(np.mean([hi - lo for lo, hi in ranges]))}


def _component_metrics(rows):
    results = {}
    for label, index in (('z_probability', 0), ('conditional_z_value', 1), ('non_z_value', 2)):
        usable = [row for row in rows if row['aligned_targets'][index] is not None
                  and (index != 1 or row['aligned_targets'][0] is True)]
        if not usable:
            results[label] = {'matches': 0}
            continue
        actual = np.asarray([row['aligned_targets'][index] for row in usable], dtype=float)
        scores = {'matches': len(usable), 'actual_mean': float(actual.mean())}
        for variant in ('before', 'after'):
            estimated = np.asarray([row[f'component_{variant}'][index] for row in usable])
            error = estimated - actual
            scores[variant] = {'forecast_mean': float(estimated.mean()),
                               'brier' if index == 0 else 'mae':
                               float(np.mean(error ** 2 if index == 0 else abs(error)))}
        results[label] = scores
    return results


def _cohorts(rows):
    return {'all': rows, 'at_least_10m': [row for row in rows if row['actual'] >= 10_000_000],
            'under_10m': [row for row in rows if row['actual'] < 10_000_000]}


def summary(rows):
    if not rows:
        return {}
    return {name: {
        variant: {**{stage: _point_metrics(group, variant, stage) for stage in ('base', 'display_rules', 'r2', 'rival')},
                  'scenario_p10_p90': _interval_metrics(group, variant)}
        for variant in rows[0]['variant']
    } for name, group in _cohorts(rows).items() if group}


def evaluate(data_dir: Path, cutoff: str):
    settlements = load_settlements(data_dir)
    cases = tuple(case for case in load_recorded_matches(data_dir / 'matches')
                  if case.name in settlements and case.actual == settlements[case.name]['blind_box_value'])
    historical = tuple(case for case in cases if case.name <= cutoff)
    later = tuple(case for case in cases if case.name > cutoff)
    if len(historical) < 10:
        raise ValueError('At least 10 historical terminal matches are needed for five-fold R2 fitting')
    archived = {case.name: json.loads((data_dir / 'matches' / f'{case.name}.json').read_text(encoding='utf-8'))
                for case in cases}
    reviews = load_reviewed_crop_labels(data_dir)
    reviewed_by_match = defaultdict(dict)
    for (stamp, row, col), label in reviews.items():
        reviewed_by_match[stamp][row, col] = label
    priors, _ = count_inputs({stamp: row for stamp, row in settlements.items() if stamp <= cutoff},
                             archive_settlements(), reviews)
    catalog = load_catalog()
    reports, history = [], []
    for number, test in enumerate(folds(historical), 1):
        train = tuple(case for case in historical if case not in test)
        history.extend(_fold(data_dir, number, train, test, settlements, archived, reports, priors, catalog,
                             reviewed_by_match))
    forward = (_fold(data_dir, 'forward', historical, later, settlements, archived, reports, priors, catalog,
                     reviewed_by_match)
               if later else [])
    return {'development_cutoff': cutoff, 'folds': reports, 'history': summary(history), 'history_cases': history,
            'hidden_components': {k: _component_metrics(rows) for k, rows in _cohorts(history).items()},
            'forward': {'matches': len(forward), 'metrics': summary(forward), 'cases': forward},
            'notes': ['Final snapshots are historical and do not establish pre-bid timing.',
                      'High-value cohorts are selected only after prediction for scoring.',
                      'Independent cell reviews revise component labels only; the archived box total is unchanged.',
                      'Only the above-guide screen pull changes in the screen-only variants.',
                      'Scenario P10–P90 measures the projected simulations; it is not the HUD display range.',
                      'This process fits R2 in memory; neither runtime pricing nor bundled assets are changed.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--development-cutoff', default='20261210_094830')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.development_cutoff)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: {v: stats['rival'] for v, stats in values.items()}
                      for k, values in report['history'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
