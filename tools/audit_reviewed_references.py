"""Audit the local crop labels shared by the incremental atlas and R1 training."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.revealed_matcher import (_atlas_matches, _build_incremental_atlas, _extra_atlas_matches,
                                             collect_reconciled_crops, load_incremental_atlas)
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.settlement import segment_settlement_items
from tools.data_paths import default_data_dir
from tools.train_local_ai import load_r1_settlement_samples


def _index(data_dir, entries):
    return {path.relative_to(data_dir).as_posix(): tuple(label) for path, *label in entries}


def _atlas_index(atlas):
    if atlas is None:
        return {}
    return {f'crops/{path}': (str(grade), str(category), int(w), int(h), int(price))
            for path, grade, category, (w, h, _), price in zip(
                atlas.source_paths, atlas.grades, atlas.categories, atlas.dimensions, atlas.prices,
            )}


def audit(data_dir, conflict_rows):
    baseline = collect_reconciled_crops(data_dir, apply_reviews=False)
    reviewed = collect_reconciled_crops(data_dir)
    old = _index(data_dir, baseline)
    effective = _index(data_dir, reviewed)
    samples = _index(data_dir, (row for row, _ in load_r1_settlement_samples(data_dir)))
    atlas = load_incremental_atlas(data_dir)
    live_atlas = _atlas_index(atlas)
    conflicts = []
    for row in conflict_rows:
        path = row['crop']
        label = effective.get(path)
        trained = samples.get(path)
        indexed = live_atlas.get(path)
        expected = row['expected_category'], row['expected_price']
        resolved = bool(atlas is not None and label and (label[1], label[4]) == expected and trained == label
                        and (indexed is None or indexed == label))
        conflicts.append({'crop': path, 'original': old.get(path), 'effective': label, 'r1': trained,
                          'incremental_atlas': indexed, 'resolved': resolved})
    report = {
        'archived_crop_paths': len(old), 'effective_crop_paths': len(effective), 'r1_readable_crops': len(samples),
        'incremental_templates': len(live_atlas),
        'conflicts_in_atlas': sum(row['incremental_atlas'] is not None for row in conflicts),
        'unchanged_labels': sum(old.get(key) == label for key, label in effective.items()),
        'excluded_archival_paths': sorted(old.keys() - effective.keys()),
        'incorrect_labels_remaining': sum(not row['resolved'] for row in conflicts),
        'conflicts': conflicts,
    }
    return report, baseline, reviewed


def _settlement_read(image, row, col, atlas=None):
    def candidates(crop, grade, width, height, min_features, min_matches):
        yield from _atlas_matches(crop, grade, width, height, min_features, min_matches)
        yield from _extra_atlas_matches(crop, grade, width, height, min_features, min_matches, atlas)

    diagnostics = []
    with patch('auction_tycoon.settlement._atlas_matches', side_effect=candidates):
        segment_settlement_items(image, diagnostics=diagnostics)
    slot = next((item for item in diagnostics if (item['row'], item['col']) == (row, col)), None)
    if slot is None:
        return {'status': 'missing_cell'}
    strongest = {}
    for hit in slot['sift_candidates']:
        key = hit['category'], hit['price']
        score = hit['support'], hit['total']
        strongest[key] = max(score, strongest.get(key, (0, 0)))
    ranked = sorted(strongest, key=strongest.__getitem__, reverse=True)[:3]
    return {'read': slot['pre_reconciliation'],
            'top_candidates': [{'category': key[0], 'price': key[1], 'support': strongest[key][0],
                                'matches': strongest[key][1]} for key in ranked]}


def replay(data_dir, baseline, reviewed, errors):
    labels = load_reviewed_crop_labels(data_dir)
    results = []
    for error in errors:
        stamp, row, col = error['cell']
        label = labels.get((stamp, row, col))
        if label is None or max(error['reference_price'], error['read_price']) < 500_000:
            continue
        grade, category, w, h, price = label
        image_path = data_dir / 'settlements' / f'{stamp}.png'
        bgr = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        case = {'cell': error['cell'], 'known_category': category, 'known_price': price,
                'bundled_only': _settlement_read(image, row, col)}
        for name, references in (('archival_reference_labels', baseline), ('reviewed_reference_labels', reviewed)):
            eligible = [record for record in references
                        if not record[0].name.startswith(f'{stamp}_') and record[1] == grade
                        and record[3:5] in ((w, h), (h, w))]
            case[name] = _settlement_read(image, row, col, _build_incremental_atlas(eligible))
        results.append(case)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--conflicts', type=Path, required=True, help='Existing audit of mislabeled crop paths')
    parser.add_argument('--known-errors', type=Path, help='Optional recognition audit for held-out case replay')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    conflict_rows = json.loads(args.conflicts.read_text(encoding='utf-8-sig'))['mismatched_labeled_crop_paths']
    report, baseline, reviewed = audit(args.data_dir, conflict_rows)
    if args.known_errors is not None:
        raw = json.loads(args.known_errors.read_text(encoding='utf-8-sig'))
        report['replay_scope'] = ('Offline settlement SIFT before reconciliation. Each query match is excluded '
                                  'from the local atlas. The bundled atlas is shared and R1 is omitted.')
        report['held_match_sift_replay'] = replay(args.data_dir, baseline, reviewed,
                                                 raw['label_audit']['current']['price_errors'])
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output is not None:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    return bool(report['incorrect_labels_remaining'])


if __name__ == '__main__':
    sys.exit(main())
