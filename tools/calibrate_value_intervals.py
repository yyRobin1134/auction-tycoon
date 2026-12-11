"""Offline chronological evaluation of final-board risk intervals; no model files are written.

Only the last archived final snapshot's board and facts are replayed. The archive
does not prove that this snapshot preceded the player's last bid. No quotes,
settlement details, or later events are used as valuation inputs.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_scenario_distribution
from tools.data_paths import default_data_dir, reconciled_settlements


def load_rows(data_dir):
    settlements, counts = reconciled_settlements(data_dir)
    if settlements is None:
        raise FileNotFoundError(data_dir / 'settlements' / 'dataset.jsonl')
    catalog, rows, skipped = load_catalog(), [], Counter()
    for stamp, settlement in settlements.items():
        path = data_dir / 'matches' / (stamp + '.json')
        if not path.is_file():
            skipped['missing_match'] += 1
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        try:
            began = datetime.fromisoformat(data['began_at'])
        except (KeyError, TypeError, ValueError):
            skipped['invalid_time'] += 1
            continue
        recorded = data.get('settlement') or {}
        if not recorded.get('ready') or recorded.get('blind_box_value') != settlement['blind_box_value']:
            skipped['settlement_mismatch_or_not_ready'] += 1
            continue
        snaps = data.get('final_snapshots') or []
        if not snaps:
            skipped['missing_final_snapshot'] += 1
            continue
        final = snaps[-1]
        board = _parse_board(final.get('board') or [])
        if not board:
            skipped['empty_board'] += 1
            continue
        dist = simulate_board_scenarios(board, _parse_facts(final.get('facts') or []), catalog)
        whole = dist.whole_value
        known_total = whole is not None and whole.whole_total is not None
        if known_total:
            lo = p50 = hi = whole.whole_total
        elif whole is not None:
            # An average multiplied by a count retains the bounds from the clue's rounding.
            lo, p50, hi = whole.low, whole.prediction, whole.upper
        else:
            summary = summarize_scenario_distribution(dist)  # deliberately no rival signal
            lo, p50, hi = summary['p10'], summary['p50'], summary['p90']
        if p50 is None:
            skipped['missing_forecast'] += 1
            continue
        if lo is None or hi is None or not np.isfinite([lo, p50, hi]).all() or not 0 <= lo <= p50 <= hi:
            skipped['invalid_interval'] += 1
            continue
        lo, p50, hi = float(lo), float(p50), float(hi)
        exact_sum = sum(max(0, i.exact_price or 0) for i in board)
        scale = max(p50, 1.0)
        rows.append({'id': stamp, 'time': began.isoformat(), 'actual': float(settlement['blind_box_value']), 'p50': p50,
                     'lo': lo, 'hi': hi, 'cells': int(dist.cells), 'known_total': known_total,
                     'features': [dist.cells / 120.0, exact_sum / scale, (hi - lo) / scale]})
    rows.sort(key=lambda r: (r['time'], r['id']))
    return rows, {'settlements': counts, 'skipped': dict(skipped)}


def chronological_split(rows, holdout_fraction=.25):
    if len(rows) < 4 or not 0 < holdout_fraction < 1:
        raise ValueError('need at least four matches and a holdout fraction between zero and one')
    cut = max(1, min(len(rows) - 1, int(len(rows) * (1 - holdout_fraction))))
    while cut > 0 and rows[cut - 1]['time'] == rows[cut]['time']:
        cut -= 1
    if not cut:
        raise ValueError('cannot split tied timestamps chronologically')
    return rows[:cut], rows[cut:]


def fit_quantile(x, y, quantile, penalty=.05, steps=4000):
    """Deterministic Adam fit of smooth pinball loss plus L2 on slopes.

    x includes an intercept; y is in millions. Smoothness is 0.02 million.
    """
    beta = np.zeros(x.shape[1]); beta[0] = np.quantile(y, quantile)
    m = np.zeros_like(beta); v = np.zeros_like(beta)
    for t in range(1, steps + 1):
        residual = y - x @ beta
        z = np.clip(residual / .02, -40, 40)
        grad = x.T @ (1 - quantile - 1 / (1 + np.exp(-z))) / len(y)
        grad[1:] += penalty * beta[1:]
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad * grad
        beta -= .02 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    return beta


def fit(train):
    rows = [r for r in train if not r['known_total']]
    if len(rows) < 8:
        raise ValueError('at least eight non-exact training matches are required')
    x = np.asarray([r['features'] for r in rows], dtype=float)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-8, 1, sd)
    design = np.column_stack((np.ones(len(x)), (x - mu) / sd))
    low_res = np.array([(r['actual'] - r['lo']) / 1e6 for r in rows])
    high_res = np.array([(r['actual'] - r['hi']) / 1e6 for r in rows])
    return {'mu': mu, 'sd': sd, 'low_offset': float(np.quantile(low_res, .1) * 1e6),
            'high_offset': float(np.quantile(high_res, .9) * 1e6),
            'low_beta': fit_quantile(design, low_res, .1),
            'high_beta': fit_quantile(design, high_res, .9)}


def predict(row, model, method):
    lo, hi = row['lo'], row['hi']
    if row['known_total'] or method == 'baseline':
        return lo, hi
    if method == 'uniform':
        lo += model['low_offset']; hi += model['high_offset']
    elif method == 'linear':
        x = np.r_[1., (np.asarray(row['features']) - model['mu']) / model['sd']]
        lo += float(x @ model['low_beta']) * 1e6
        hi += float(x @ model['high_beta']) * 1e6
    else:
        raise ValueError(method)
    # Prices cannot be negative; a crossing collapses to the midpoint.
    lo, hi = max(0., lo), max(0., hi)
    if lo > hi:
        lo = hi = (lo + hi) / 2
    return lo, hi


def metrics(rows, model, method):
    if not rows:
        return {'n': 0, 'coverage': None, 'mean_width': None, 'lower_misses': 0,
                'upper_misses': 0, 'interval_score': None}
    bounds = [predict(r, model, method) for r in rows]
    widths = [hi - lo for lo, hi in bounds]
    scores = [hi - lo + 10 * max(0, lo - r['actual']) + 10 * max(0, r['actual'] - hi)
              for r, (lo, hi) in zip(rows, bounds)]
    lower = sum(r['actual'] < lo for r, (lo, hi) in zip(rows, bounds))
    upper = sum(r['actual'] > hi for r, (lo, hi) in zip(rows, bounds))
    return {'n': len(rows), 'coverage': (len(rows) - lower - upper) / len(rows),
            'mean_width': float(np.mean(widths)), 'lower_misses': lower, 'upper_misses': upper,
            'interval_score': float(np.mean(scores))}


def _historical_split(rows, report):
    train_ids = report.get('train_matches')
    holdout_ids = [case['id'] for case in report['holdout_cases']]
    by_id = {row['id']: row for row in rows}
    if train_ids is None:
        first = by_id[report['train_first']]['time']
        last = by_id[report['train_last']]['time']
        train_ids = [row['id'] for row in rows if first <= row['time'] <= last]
    train = [by_id[stamp] for stamp in train_ids]
    holdout = [by_id[stamp] for stamp in holdout_ids]
    if (len(train) != report['train_n'] or len(holdout) != report['holdout_n']
            or train[-1]['time'] >= holdout[0]['time']):
        raise ValueError('historical cohort no longer matches the reference report')
    seen = set(train_ids) | set(holdout_ids)
    later = [row for row in rows if row['id'] not in seen and row['time'] > holdout[-1]['time']]
    return train, holdout, later


def evaluate(rows, holdout_fraction=.25, *, historical_report=None):
    if historical_report is None:
        train, holdout = chronological_split(rows, holdout_fraction)
        later = []
    else:
        train, holdout, later = _historical_split(rows, historical_report)
    model = fit(train)
    # Fix the high-value threshold using training labels, before inspecting holdout.
    threshold = float(np.quantile([r['actual'] for r in train], .75))
    groups = {'all': holdout, 'low_coverage_lt_40_cells': [r for r in holdout if r['cells'] < 40],
              'high_value_at_least_train_q75': [r for r in holdout if r['actual'] >= threshold]}
    results = {name: {method: metrics(group, model, method) for method in ('baseline', 'uniform', 'linear')}
               for name, group in groups.items()}
    all_results = results['all']
    linear = all_results['linear']
    gate = all(linear['interval_score'] < all_results[m]['interval_score'] and
               abs(linear['coverage'] - .8) < abs(all_results[m]['coverage'] - .8)
               for m in ('baseline', 'uniform'))
    return {'train_n': len(train), 'holdout_n': len(holdout), 'train_first': train[0]['id'],
            'train_last': train[-1]['id'], 'holdout_first': holdout[0]['id'], 'holdout_last': holdout[-1]['id'],
            'train_matches': [r['id'] for r in train],
            'train_exact': sum(r['known_total'] for r in train),
            'holdout_exact': sum(r['known_total'] for r in holdout), 'high_value_threshold': threshold,
            'offsets': {'lower': model['low_offset'], 'upper': model['high_offset']},
            'results': results, 'numeric_gate_passed': gate,
            'forward_evaluation': {m: metrics(later, model, m) for m in ('baseline', 'uniform', 'linear')},
            'forward_matches': [r['id'] for r in later],
            'holdout_cases': [{'id': r['id'], 'actual': r['actual'], 'cells': r['cells'],
                               'known_total': r['known_total'],
                               'intervals': {m: predict(r, model, m) for m in ('baseline', 'uniform', 'linear')}}
                              for r in holdout]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--holdout-fraction', type=float, default=.25)
    parser.add_argument('--historical-report', type=Path, help='Reuse the prior fit and holdout cohorts')
    args = parser.parse_args()
    rows, audit = load_rows(args.data_dir)
    historical_report = (json.loads(args.historical_report.read_text(encoding='utf-8-sig'))
                         if args.historical_report is not None else None)
    print(json.dumps({'audit': audit, **evaluate(rows, args.holdout_fraction, historical_report=historical_report)},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
