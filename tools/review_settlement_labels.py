"""Export local settlement evidence for manual review; never edits source data or trains a model."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact, validate_fact
from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.settlement import SettlementSummary, reconcile_settlement, segment_settlement_items
from auction_tycoon.valuation import load_catalog
from tools.data_paths import default_data_dir

# Documented independent visual checks, reserved solely for regression.
REGRESSION_GOLD = {
    ('20261206_152249', 1, 0): {'grade': 'S', 'category': '日用服饰', 'price': 105000},
    ('20261206_152249', 6, 11): {'grade': 'S', 'category': '音像文件', 'price': 460000},
}
FIELDS = ('grade', 'category', 'price')


def latest_rows(path):
    rows = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get('stamp'):
                rows[row['stamp']] = row
    return rows


def validated_facts(row, catalog):
    path = Path(row.get('match_file') or '')
    if not path.is_file():
        return ()
    match = json.loads(path.read_text(encoding='utf-8'))
    raw = []
    for snap in match.get('final_snapshots') or []:
        raw = snap.get('facts') or raw
    board = tuple(BoardItem(i['row'], i['col'], i['width'], i['height'], i['width'] * i['height'],
                            i['grade'], i.get('category'), (), True, True, i.get('price'))
                  for i in row.get('items', []))
    facts = (Fact(f['scope'], f['group'], f['metric'], int(f['value'])) for f in raw)
    return tuple(f for f in facts if validate_fact(f, catalog, board) is None)


def compare_row(stamp, old_items, current_items, diagnostics):
    old = {(i['row'], i['col']): i for i in old_items}
    current = {(i.row, i.col): asdict(i) for i in current_items}
    evidence = {(i['row'], i['col']): i for i in diagnostics}
    result = []
    for pos in sorted(old.keys() | current.keys()):
        before, after = old.get(pos), current.get(pos)
        changed = before is None or after is None or any(before.get(k) != after.get(k) for k in FIELDS)
        status_suspect = bool(after and (after.get('ambiguous') or after.get('price') is None))
        gold = REGRESSION_GOLD.get((stamp, *pos))
        result.append({'stamp': stamp, 'row': pos[0], 'col': pos[1], 'original': before,
                       'current': after, 'changed': changed, 'status_suspect': status_suspect,
                       'review_priority': changed or status_suspect,
                       'diagnostics': evidence.get(pos),
                       'independent_gold': gold,
                       'gold_role': 'regression_only' if gold else None})
    return result


def export(data_dir, output, limit=None):
    entries = latest_rows(data_dir / 'settlements' / 'dataset.jsonl')
    catalog = load_catalog()
    embedder = LocalAiBundle.load(None).embedder
    report = {'images_attempted': 0, 'images_read': 0, 'missing_or_invalid_images': [],
              'items': 0, 'changed': 0, 'status_suspect': 0, 'review_priority': 0,
              'r1_available': embedder is not None, 'regression_gold_items': 0,
              'aa7': {'enabled': False, 'reason': 'Use the confidence evaluator with independently inspected labels. '
                                                'The two documented cells are reserved for regression.'}}
    with output.open('w', encoding='utf-8', newline='\n') as out:
        for stamp, row in sorted(entries.items()):
            if limit is not None and report['images_attempted'] >= limit:
                break
            report['images_attempted'] += 1
            image_path = data_dir / 'settlements' / f'{stamp}.png'
            if not image_path.is_file():
                report['missing_or_invalid_images'].append(stamp)
                continue
            bgr = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (1080, 1920, 3):
                report['missing_or_invalid_images'].append(stamp)
                continue
            diagnostics = []
            cells, items = segment_settlement_items(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), embedder=embedder,
                                                    diagnostics=diagnostics)
            summary = SettlementSummary(row.get('outcome'), row.get('blind_box_value'), row.get('winner_spend'),
                                        row.get('winner_profit'), row.get('own_pnl'), tuple(row.get('rival_pnls') or ()),
                                        items, cells, (), bool(row.get('blind_box_value') is not None and items))
            reconciled = reconcile_settlement(summary, catalog, validated_facts(row, catalog))
            # Match the historical resegmentation procedure: a failed reconciliation retains the pre-reconciliation read.
            chosen = reconciled.items if reconciled.reconciled else items
            records = compare_row(stamp, row.get('items') or [], chosen, diagnostics)
            report['images_read'] += 1
            for record in records:
                record['reconciled'] = reconciled.reconciled
                record['residual'] = reconciled.residual
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
                report['items'] += 1
                for name in ('changed', 'status_suspect', 'review_priority'):
                    report[name] += int(record[name])
                report['regression_gold_items'] += int(record['independent_gold'] is not None)
            print(f"{stamp}: {len(records)} items", flush=True)
    return report


def write_blind_review(output, blind_output, data_dir):
    """Hide both machine answers and selection reason from an independent reviewer."""
    rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines() if line.strip()]
    pending = [r for r in rows if r['review_priority'] and r['independent_gold'] is None]
    controls = [r for r in rows if not r['review_priority'] and r['current'] is not None
                and (r['current'].get('price') or 0) >= 500000]
    def key(r):
        return hashlib.sha256(f"{r['stamp']}:{r['row']}:{r['col']}".encode()).hexdigest()
    selected = sorted(pending + sorted(controls, key=key)[:40], key=key)
    with blind_output.open('w', encoding='utf-8', newline='\n') as out:
        for r in selected:
            item = r['current'] or r['original']
            entry = {'stamp': r['stamp'], 'row': r['row'], 'col': r['col'],
                     'width': item.get('width'), 'height': item.get('height'),
                     'image': str(data_dir / 'settlements' / f"{r['stamp']}.png"),
                     'human_grade': None, 'human_category': None, 'human_price': None,
                     'evidence': None}
            out.write(json.dumps(entry, ensure_ascii=False) + '\n')
    return {'blind_review_items': len(selected), 'unresolved_priority_items': len(pending),
            'high_value_controls': min(40, len(controls))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--output', type=Path, required=True, help='New local JSONL file for review')
    parser.add_argument('--blind-output', type=Path, help='New blind JSONL for independent manual review')
    parser.add_argument('--limit', type=int, help='Maximum number of images for a small probe')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    if args.blind_output is not None and (args.blind_output.exists() or args.blind_output.resolve() == args.output.resolve()):
        parser.error('blind output must be a different new path')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    report = export(args.data_dir, args.output, args.limit)
    if args.blind_output is not None:
        report.update(write_blind_review(args.output, args.blind_output, args.data_dir))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
