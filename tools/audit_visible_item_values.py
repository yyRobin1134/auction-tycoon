"""Offline terminal-board attribution, with conservative geometry matching.

The allocation is one jointly sampled P10 supported scenario, not an itemwise
P10, a posterior expectation, or a historical record of individual prices.
No model or source data are modified.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auction_tycoon.item_priors import count_items
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.valuation import (load_catalog, outline_candidates, simulate_board_scenarios,
                                     summarize_distribution, weighted_percentile)
from tools.data_paths import default_data_dir
from tools.evaluate_item_priors import count_inputs, folds


def footprint(item):
    """Only complete, rectangular footprints with explicitly known geometry."""
    row, col = item.get('row'), item.get('col')
    width, height = item.get('width'), item.get('height')
    if any(type(x) is not int for x in (row, col, width, height)) or width <= 0 or height <= 0:
        return None
    cells = {(r, c) for r in range(row, row + height) for c in range(col, col + width)}
    if item.get('outline_confirmed') is False:
        return None
    if item.get('cells') is not None and item['cells'] != len(cells):
        return None
    if 'visible_cells' in item and set(map(tuple, item['visible_cells'])) != cells:
        return None
    return cells


def align(board, settled):
    """One-to-one exact position and footprint, rejecting overlapping ambiguity."""
    bf, sf = [footprint(x) for x in board], [footprint(x) for x in settled]
    matches = {}
    for i, cells in enumerate(bf):
        if not cells:
            continue
        exact = [j for j, other in enumerate(sf) if cells == other]
        if len(exact) != 1:
            continue
        j = exact[0]
        # A partial outline still blocks a confident match if its observed cells
        # overlap this footprint; it must not silently disappear from the test.
        if any(k != i and cells & (other or set(map(tuple, board[k].get('visible_cells', []))))
               for k, other in enumerate(bf)):
            continue
        if sum(bool(other and cells & other) for other in sf) != 1:
            continue
        matches[i] = j
    return matches


def observed_cells(item):
    return footprint(item) or set(map(tuple, item.get('visible_cells', [])))


def quantile_index(values, weights, quantile):
    order = np.argsort(values, kind='stable')
    return int(order[np.searchsorted(np.cumsum(weights[order]), quantile * weights.sum())])


def audit(stamp, replay, settlement, catalog):
    frame = replay['final_snapshots'][-1]
    board, truth = frame.get('board', []), settlement['items']
    parsed = _parse_board(board)
    dist = simulate_board_scenarios(parsed, _parse_facts(frame.get('facts', [])), catalog)
    if dist.whole_value is not None or not len(dist.sampled) or float(dist.weights.sum()) <= 0:
        return None
    index = quantile_index(dist.supported, dist.weights, .1)
    ties = np.flatnonzero((dist.supported == dist.supported[index]) & (dist.weights > 0))
    pairs = align(board, truth)
    by_identity = {id(item): index for index, item in enumerate(parsed)}
    estimates = {by_identity[id(item)]: float(dist.corrected[index, j])
                 for j, item in enumerate(dist.sampled)}
    ranges = {by_identity[id(item)]: [float(dist.corrected[ties, j].min()),
                                      float(dist.corrected[ties, j].max())]
              for j, item in enumerate(dist.sampled)}
    occupied = {tuple(c) for item in board if item.get('outline_confirmed') for c in item.get('visible_cells', [])}
    rows = []
    for i, item in enumerate(board):
        options = outline_candidates(parsed[i], catalog, occupied, max_cells=dist.max_cells)
        j = pairs.get(i)
        target = truth[j] if j is not None else None
        value = estimates.get(i)
        known_price = target.get('price') if target else None
        disagreement = [key for key in ('grade', 'category')
                        if target and item.get(key) is not None and target.get(key) is not None
                        and item[key] != target[key]]
        rows.append({'board_index': i, 'row': item['row'], 'col': item['col'],
                     'width': item.get('width'), 'height': item.get('height'),
                     'outline_confirmed': item.get('outline_confirmed'),
                     'grade': item.get('grade'), 'category': item.get('category'),
                     'exact_price': item.get('exact_price'),
                     'catalog_candidate_count': len(options),
                     'catalog_min': min((x.price for x in options), default=None),
                     'catalog_max': max((x.price for x in options), default=None),
                     'allocated_p10_scenario': value,
                     'allocation_range_across_equal_total_scenarios': ranges.get(i),
                     'settlement_index': j, 'settlement': target,
                     'overlapping_settlement_indices': [k for k, other in enumerate(truth)
                                                        if observed_cells(item) & observed_cells(other)],
                     'alignment_status': 'exact_unique' if j is not None else 'unaligned_or_incomplete',
                     'known_attribute_disagreements': disagreement,
                     'signed_error': value - known_price if value is not None and type(known_price) in (int, float) else None})
    matched_truth = set(pairs.values())
    unmatched_truth = [{'settlement_index': j, **item,
                        'overlapping_board_indices': [i for i, other in enumerate(board)
                                                      if observed_cells(item) & observed_cells(other)]}
                       for j, item in enumerate(truth) if j not in matched_truth]
    matched = [r for r in rows if r['signed_error'] is not None]
    matched_estimate = sum(r['allocated_p10_scenario'] for r in matched)
    matched_actual = sum(r['settlement']['price'] for r in matched)
    other_estimate = sum(estimates.values()) - matched_estimate
    supported = float(dist.supported[index])
    other_supported = supported - sum(estimates.values())
    actual_total = settlement['blind_box_value']
    item_sum = sum(item.get('price') or 0 for item in truth)
    summary = summarize_distribution(dist)
    return {'stamp': stamp, 'snapshot_sequence': frame.get('sequence'), 'snapshot_at': frame.get('at'),
            'recorded_valuation': frame.get('valuation'), 'recomputed_low': summary.low,
            'recomputed_prediction': summary.prediction,
            'recorded_low_matches_recomputed': summary.low == (frame.get('valuation') or {}).get('low'),
            'scenario_index': index, 'equal_supported_scenario_count': len(ties),
            'scenario_supported': supported, 'actual_total': actual_total,
            'matched_count': len(matched), 'board_count': len(board), 'settlement_count': len(truth),
            'matched_allocated': matched_estimate, 'matched_actual': matched_actual,
            'matched_signed_error': matched_estimate - matched_actual,
            'other_board_allocated': other_estimate, 'supported_non_item_residual': other_supported,
            'unmatched_settlement_amount': sum(x.get('price') or 0 for x in unmatched_truth),
            'settlement_item_sum': item_sum, 'settlement_total_residual': actual_total - item_sum,
            'scenario_total_signed_error': supported - actual_total,
            'unmatched_board_count': len(board) - len(pairs),
            'unknown_price_matched_count': len(pairs) - len(matched),
            'rows': rows, 'unmatched_settlement': unmatched_truth}


def _weighting_case(result, frame, catalog, prior):
    board, facts = _parse_board(frame['board']), _parse_facts(frame['facts'])
    plain = simulate_board_scenarios(board, facts, catalog)
    weighted = simulate_board_scenarios(board, facts, catalog, item_priors=prior)
    eligible = {id(board[row['board_index']]): row for row in result['rows']
                if row['grade'] and row['category'] is None and row['exact_price'] is None
                and row['settlement'] and not row['settlement'].get('ambiguous')
                and not row['known_attribute_disagreements'] and type(row['settlement']['price']) is int
                and row['settlement']['price'] > 0}

    def item_medians(dist):
        return {id(item): weighted_percentile(dist.corrected[:, pos], dist.weights, .5)
                for pos, item in enumerate(dist.sampled) if id(item) in eligible}

    current, alternative = item_medians(plain), item_medians(weighted)
    paired = []
    for key in current.keys() & alternative.keys():
        row = eligible[key]
        paired.append({'row': row['row'], 'col': row['col'], 'price': row['settlement']['price'],
                       'uniform': current[key], 'empirical': alternative[key]})
    baseline, empirical = (summarize_distribution(dist) for dist in (plain, weighted))
    return {'match': result['stamp'], 'actual': result['actual_total'], 'uniform': baseline.prediction,
            'empirical': empirical.prediction, 'aligned_unknown_category': sorted(paired, key=lambda r: (r['row'], r['col']))}


def _paired_summary(rows):
    whole = [(abs(row['uniform'] - row['actual']), abs(row['empirical'] - row['actual'])) for row in rows]
    scored = [item for row in rows for item in row['aligned_unknown_category']]
    per_item = [(row['uniform'] - row['price'], row['empirical'] - row['price']) for row in scored]
    group_totals = [tuple(sum(item[key] - item['price'] for item in row['aligned_unknown_category'])
                          for key in ('uniform', 'empirical')) for row in rows if row['aligned_unknown_category']]
    summed = [tuple(abs(error) for error in pair) for pair in group_totals]
    return {
        'matches': len(rows), 'aligned_unknown_category_items': len(scored),
        'paired_subset_matches': len(summed),
        'uniform_full_box_mae': mean(a for a, _ in whole) if whole else None,
        'empirical_full_box_mae': mean(b for _, b in whole) if whole else None,
        'whole_empirical_improved': sum(b < a for a, b in whole),
        'whole_empirical_worsened': sum(b > a for a, b in whole),
        'uniform_item_mae': mean(abs(a) for a, _ in per_item) if per_item else None,
        'empirical_item_mae': mean(abs(b) for _, b in per_item) if per_item else None,
        'uniform_item_signed_error': mean(a for a, _ in per_item) if per_item else None,
        'empirical_item_signed_error': mean(b for _, b in per_item) if per_item else None,
        'uniform_subset_sum_mae': mean(a for a, _ in summed) if summed else None,
        'empirical_subset_sum_mae': mean(b for _, b in summed) if summed else None,
    }


def _weighting_replay(data_dir, results, terminal, catalog, cutoff, settlements):
    historical = tuple(row for row in results if row['stamp'] <= cutoff)
    forward = [row for row in results if row['stamp'] > cutoff]
    reviews = {key: label for key, label in load_reviewed_crop_labels(data_dir).items() if key[0] <= cutoff}
    count_rows, _ = count_inputs({stamp: row for stamp, row in settlements.items() if stamp <= cutoff}, [], reviews)
    history = []
    for fold in folds(historical):
        names = {row['stamp'] for row in fold}
        prior = count_items(row for stamp, row in count_rows.items() if stamp not in names)
        history.extend(_weighting_case(row, terminal[row['stamp']], catalog, prior) for row in fold)
    prior = count_items(count_rows.values())
    later = [_weighting_case(row, terminal[row['stamp']], catalog, prior) for row in forward]
    return {
        'cutoff': cutoff,
        'description': 'Five match-held-out folds before the cutoff. Forward estimates use only pre-cutoff local counts. '
                       'The empirical simulation changes priors throughout the board. The aligned subset identifies the '
                       'effect on items with known grade and unknown category.',
        'history': _paired_summary(history),
        'ordinary_history': _paired_summary([row for row in history if row['actual'] < 10_000_000]),
        'high_history': _paired_summary([row for row in history if row['actual'] >= 10_000_000]),
        'forward': _paired_summary(later), 'history_cases': history, 'forward_cases': later,
    }


def generate(data_dir, target, cutoff='20261210_094830'):
    latest = {}
    path = data_dir / 'settlements' / 'dataset.jsonl'
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            stamp = row.get('stamp') or Path(row.get('match_file') or '').stem
            if stamp:
                latest[stamp] = row
    catalog = load_catalog()
    results, exclusions, terminal, trusted_counts = [], [], {}, {}
    for stamp, settlement in sorted(latest.items()):
        path = data_dir / 'matches' / f'{stamp}.json'
        if not (path.is_file() and settlement.get('items') and settlement.get('reconciled')
                and settlement.get('residual') == 0 and settlement.get('blind_box_value') is not None):
            exclusions.append({'stamp': stamp, 'reason': 'missing_match_or_reconciled_items'})
            continue
        try:
            replay = json.loads(path.read_text(encoding='utf-8'))
            if not replay.get('final_snapshots'):
                raise ValueError('missing_final_snapshot')
            result = audit(stamp, replay, settlement, catalog)
            if result is None:
                raise ValueError('no_item_scenario')
            results.append(result)
            terminal[stamp] = replay['final_snapshots'][-1]
            if (replay.get('settlement') or {}).get('blind_box_value') == settlement['blind_box_value'] == sum(
                    item.get('price') or 0 for item in settlement['items']):
                trusted_counts[stamp] = settlement
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
            exclusions.append({'stamp': stamp, 'reason': str(exc)})
    return {'method': {'alignment': 'unique exact rectangular position and orientation; overlapping or incomplete outlines stay unmatched',
                       'estimate': 'one joint P10 supported scenario, no item priors, stable tie selection; corrected contributions, not marginal P10 or recorded individual values',
                       'catalog_range': 'outline-compatible catalog before scenario restrictions and constraints, not necessarily the sampled support',
                       'settlement': 'latest zero-residual reconciled OCR labels; exact geometry and OCR attributes remain unverified, retain ambiguity flags',
                       'signed_error': 'allocated scenario price minus recorded settlement item price',
                       'prior_weighting': 'Separate match-held-out point comparison. The P10 scenario attribution above is descriptive.'},
            'target': target, 'cases': len(results), 'target_found': any(r['stamp'] == target for r in results),
            'exclusions': exclusions, 'matches': results,
            'weighting_replay': _weighting_replay(data_dir, [row for row in results if row['stamp'] in trusted_counts],
                                                 terminal, catalog, cutoff, trusted_counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--target', default='20261211_212837')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = generate(args.data_dir, args.target)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'cases': report['cases'], 'target_found': report['target_found'],
                      'excluded': len(report['exclusions']), 'output': str(args.output)}, ensure_ascii=False))
    if not report['target_found']:
        raise SystemExit('Target not audited')


if __name__ == '__main__':
    main()
