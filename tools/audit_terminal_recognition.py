"""Check archived recognition agreement and inventory local blind-review crops."""

import argparse
import base64
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_visible_item_values import footprint
from tools.data_paths import default_data_dir, reconciled_settlements

SCORED_METRICS = {'count', 'cells', 'total', 'per_cell', 'per_item', 'known_item', 'max_price', 'max_cells', 'highest_grade'}


def _cells(item):
    return item['width'] * item['height']


def _value(fact, truth):
    metric, scope, group = (fact[k] for k in ('metric', 'scope', 'group'))
    if metric == 'known_item':
        return fact['value'] if any(item['price'] == fact['value'] for item in truth) else None
    if metric == 'highest_grade':
        return int(max('CBASZ'.index(item['grade']) for item in truth) == 'CBASZ'.index(group))
    if metric == 'max_cells':
        return max(map(_cells, truth))
    if metric == 'max_price':
        return max(item['price'] for item in truth)
    if scope == 'grade' or scope == 'category':
        pool = [item for item in truth if item[scope] == group]
    elif scope == 'size':
        pool = [item for item in truth if _cells(item) == int(group)]
    else:
        pool = truth
    count, cells, price = len(pool), sum(map(_cells, pool)), sum(item['price'] for item in pool)
    amounts = {'count': count, 'cells': cells, 'total': price}
    if metric in amounts:
        return amounts[metric]
    return Fraction(price, (count if metric == 'per_item' else cells) or 1)


def _audit_case(stamp, record, index):
    truth = index['items']
    frame = record['final_snapshots'][-1]
    truth_geometry = Counter(frozenset(cells) for item in truth if (cells := footprint(item)))
    settled_by_shape = {frozenset(cells): item for item in truth if (cells := footprint(item))}
    counts = Counter({'settled_items': len(truth), 'ambiguous_items': sum(bool(item.get('ambiguous')) for item in truth)})
    mismatches = []
    for item in frame['board']:
        shape = footprint(item)
        if not shape:
            counts['partial_outlines'] += 1
            continue
        counts['outline_read'] += 1
        if truth_geometry[frozenset(shape)] != 1:
            mismatches.append({'field': 'outline', 'row': item['row'], 'col': item['col']})
            continue
        counts['outline_correct'] += 1
        actual = settled_by_shape[frozenset(shape)]
        if actual.get('ambiguous'):
            counts['aligned_ambiguous'] += 1
            continue
        for field, label in (('grade', 'grade'), ('category', 'category'), ('direct_price', 'price')):
            value = item.get('exact_price' if field == 'direct_price' else field)
            if value is None:
                counts[f'{field}_unread'] += 1
                continue
            if actual.get(label) is None:
                counts[f'{field}_no_truth'] += 1
                continue
            counts[f'{field}_read'] += 1
            if value == actual[label]:
                counts[f'{field}_correct'] += 1
            else:
                mismatches.append({'field': field, 'row': item['row'], 'col': item['col'],
                                   'observed': value, 'settlement': actual[label]})
    for fact in frame['facts']:
        if fact['metric'] not in SCORED_METRICS:
            continue
        amounts = _value(fact, truth)
        counts['numeric_read'] += 1
        tolerance = Fraction(1, 2) if fact['metric'] in ('per_cell', 'per_item') else 0
        if amounts is not None and abs(fact['value'] - amounts) <= tolerance:
            counts['numeric_correct'] += 1
        else:
            mismatches.append({'field': 'numeric', **fact, 'settlement_recomputed': str(amounts)})
    counts['all_reported_outlines_match'] = int(counts['outline_read'] == counts['outline_correct'])
    counts['visible_cells'] = len({tuple(cell) for item in frame['board'] for cell in item['visible_cells']})
    return {'match': stamp, 'plugin_version': record.get('plugin_version'), 'counts': dict(counts),
            'mismatches': mismatches}


def _blind_crops(paths, output):
    images = []
    for path in paths:
        record = json.loads(path.read_bytes())
        for crop in record.get('terminal_board_images') or []:
            source = crop['board_source_sequence']
            token = sha256(f'{path.stem}/{source}'.encode()).hexdigest()[:20]
            if output:
                image = base64.b64decode(crop['png'], validate=True)
                if not image.startswith(b'\x89PNG\r\n\x1a\n'):
                    raise ValueError(f'Invalid local terminal crop for {path.stem}')
                (output / f'{token}.png').write_bytes(image)
            images.append({'blind_id': token, 'match': path.stem, 'board_source_sequence': source})
    return images


def evaluate(data_dir, reference, blind_output=None):
    with reference.open(encoding='utf-8-sig', newline='') as stream:
        expected = {row['match']: row['set'] for row in csv.DictReader(stream)}
    index, _ = reconciled_settlements(data_dir, include_low_value=True)
    rows = []
    matches = data_dir / 'matches'
    for stamp, group in expected.items():
        record = json.loads((matches / f'{stamp}.json').read_bytes())
        row = index[stamp]
        if sum(item['price'] for item in row['items']) != row['blind_box_value']:
            raise ValueError(f'Settlement does not reconcile for {stamp}')
        rows.append({**_audit_case(stamp, record, row), 'set': group})
    summaries = {}
    for group in ('all', *sorted(set(expected.values()))):
        totals = Counter()
        for row in rows:
            if group in ('all', row['set']):
                totals.update(row['counts'])
        summaries[group] = dict(totals)
    if blind_output:
        blind_output.mkdir(parents=True, exist_ok=True)
    blind_index = _blind_crops(sorted(matches.glob('*.json')), blind_output)
    return {'matches': len(rows), 'summaries': summaries, 'cases': rows, 'blind_index': blind_index,
            'notes': ['The archived settlement is a machine-derived reference.',
                      'Unknown and partial items are separate from incorrect fields.',
                      'The blind output directory contains image files only; identifiers map back in this report.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--blind-dir', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.reference, args.blind_dir)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(report['matches'], 'matches checked;', len(report['blind_index']), 'local crop images')


if __name__ == '__main__':
    main()
