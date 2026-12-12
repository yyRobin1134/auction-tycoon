"""Check displayed average constraints against local catalog-price intervals."""

import argparse
import csv
from fractions import Fraction
import json
from math import gcd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.fact_precision import AveragePrecision, average_precision, subtotal_options
from auction_tycoon.strategy import BOARD_CAPACITY
from auction_tycoon.valuation import load_catalog, matches
from tools.data_paths import default_data_dir

AUDITED = {
    '20261206_150104': ('category', '日用服饰', 14188),
    '20261209_181559': ('category', '日用服饰', 29456),
    '20261210_034345': ('category', '日用服饰', 12682),
    '20261206_171607': ('category', '日用服饰', 20891),
    '20261207_081547': ('category', '日用服饰', 104807),
    '20261210_034652': ('category', '收藏纪念', 406833),
    '20261206_232404': ('category', '音像文件', 427512),
    '20261210_032211': ('category', '工业物资', 30881),
    '20261210_081256': ('category', '音像文件', 179417),
    '20261206_111003': ('size', '2', 181843),
    '20261211_224213': ('size', '4', 50008),
    '20261205_220508': ('category', '音像文件', 889),
}


def _observed_precision(record, frame, scope, group, metric, value):
    # Historical match-wide tokens do not establish that the token was available by this frame.
    cutoff = frame.get('screen_sequence')
    key = '|'.join((scope, group, metric))
    tokens = (record.get('fact_display_precision') or {}).get(key, {}).get(str(value), ())
    available = [(row, average_precision(row['raw_token'])) for row in tokens if cutoff is not None
                 and row.get('first_screen_sequence') is not None and row['first_screen_sequence'] <= cutoff]
    evidence = [{key: row[key] for key in ('raw_token', 'source_text', 'first_screen_sequence')} for row, _ in available]
    spans = {(p.center, p.quantum): p for _, p in available if p is not None and not p.ambiguous_separator}
    if len(spans) == 1 and all(p is not None and not p.ambiguous_separator for _, p in available):
        return next(iter(spans.values())), 'captured_token', evidence
    if available:
        return None, 'ambiguous_captured_token', evidence
    return average_precision(str(value)), 'historical_integer_assumption', []


def _portion(item, scope, group):
    if scope == 'all':
        return True
    if scope == 'size':
        return item['outline_confirmed'] and item['cells'] == int(group)
    return item[scope] == group


def reachable_counts(options, prices, confirmed=()):
    """Exact price sums with repetition, ignoring layout and individual item domains."""
    if not options or not prices:
        return []
    base = min(prices)
    step = gcd(*(p - base for p in prices)) or 1
    targets = {}
    paid = sum(confirmed)
    for count, (low, high) in options.items():
        remaining = count - len(confirmed)
        offset = paid + remaining * base
        left = max(0, (low - offset + step - 1) // step)
        right = min(high - offset, remaining * (max(prices) - base)) // step
        if remaining >= 0 and left <= right:
            targets[remaining] = left, right
    if not targets:
        return []
    limit = max(high for _, high in targets.values())
    mask = (1 << (limit + 1)) - 1
    shifts = {delta for p in prices if (delta := (p - base) // step) <= limit}
    bits = 1
    result = []
    for n in range(max(targets) + 1):
        if n:
            previous, bits = bits, 0
            for shift in shifts:
                bits |= (previous << shift) & mask
        if n in targets:
            left, right = targets[n]
            if (bits >> left) & ((1 << (right - left + 1)) - 1):
                result.append(n + len(confirmed))
    return result


def inspect_average(record, scope, group, metric, value, catalog):
    frame = record['final_snapshots'][-1]
    precision, source, tokens = _observed_precision(record, frame, scope, group, metric, value)
    scope_fields = {fact['metric']: fact['value'] for fact in frame['facts']
                    if (fact['scope'], fact['group']) == (scope, group)}
    if scope_fields.get(metric) != value:
        raise ValueError('Expected reviewed average is absent from the captured frame')
    pool = tuple(row for row in catalog if matches(row, scope, group))
    if not pool:
        raise ValueError('Average scope has no catalog item')
    fixed = [item for item in frame['board'] if _portion(item, scope, group)]
    prices = tuple(row.price for row in pool)
    minimum_cells = min(row.cells for row in pool)
    max_cells = next((f['value'] for f in frame['facts'] if f['scope'] == 'all' and f['metric'] == 'cells'),
                     BOARD_CAPACITY)
    total_count = next((f['value'] for f in frame['facts'] if f['scope'] == 'all' and f['metric'] == 'count'),
                       BOARD_CAPACITY)
    if metric == 'per_item':
        minimum = len(fixed)
        maximum = min(max_cells // minimum_cells, total_count)
        known_quantity = scope_fields.get('count')
    else:
        minimum = sum(item['cells'] or len(item['visible_cells']) for item in fixed)
        maximum = max_cells
        known_quantity = scope_fields.get('cells')
    quantities = ((known_quantity,) if known_quantity is not None
                  else tuple(range(max(1, minimum), maximum + 1)))
    confirmed = tuple(item['exact_price'] for item in fixed if item['exact_price'])
    floor = sum(confirmed)
    total = scope_fields.get('total')
    reference = AveragePrecision(Fraction(value), Fraction(0), 0, '', '')
    exact = subtotal_options(reference, quantities, prices, known_subtotal=total, fixed_floor=floor)
    interval = (subtotal_options(precision, quantities, prices, known_subtotal=total, fixed_floor=floor)
                if precision is not None else None)
    return {'scope': scope, 'group': group, 'metric': metric, 'recorded_value': value,
            'precision_source': source, 'precision': precision.as_record() if precision else None, 'tokens': tokens,
            'known_denominator': known_quantity, 'visible_confirmed_price_floor': floor, 'known_subtotal': total,
            'exact_options': exact, 'interval_options': interval,
            'reachable_item_counts': reachable_counts(
                {n: band for n, band in interval.items() if minimum <= n <= maximum}, prices, confirmed
            ) if metric == 'per_item' and interval is not None else None,
            'below_catalog_minimum': bool(metric == 'per_item' and precision is not None
                                          and precision.center + precision.quantum / 2 < min(prices))}


def evaluate(data_dir, reference):
    catalog = load_catalog()
    with reference.open(encoding='utf-8-sig', newline='') as stream:
        cohort = {row['match']: row for row in csv.DictReader(stream)}
    conflicts = {stamp for stamp, row in cohort.items() if int(row['conflicts_before'])}
    if conflicts != AUDITED.keys():
        raise ValueError('The 12 documented conflicts and reference CSV disagree')
    reports = []
    for stamp, (scope, group, value) in sorted(AUDITED.items()):
        case = json.loads((data_dir / 'matches' / f'{stamp}.json').read_bytes())
        row = inspect_average(case, scope, group, 'per_item', value, catalog)
        reference_row = cohort[stamp]
        reports.append({'match': stamp, **row, 'archived_external_conflict_after_interval_retry':
                        bool(int(reference_row['conflicts_after'])),
                        'archived_external_estimate_after_retry': float(reference_row['interval_retry_value'])
                        if reference_row['interval_retry_value'] else None})
    return {'cohort_matches': len(cohort), 'cases': reports, 'notes': [
        'No archived settlement amount was used to choose, repair or relax any clue.',
        'The price lattice supplies a necessary check, not proof that the complete item configuration is feasible.',
        'Reachable counts reserve confirmed prices and allow repeated catalog prices without layout checks.',
        'External solver flags and estimates are read from the supplied reference CSV.',
        'A thousands discrepancy stays a review flag. No multiplied token is inserted.',
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.reference)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(len(report['cases']), 'conflict rows checked')


if __name__ == '__main__':
    main()
