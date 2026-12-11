"""Replay known high-value settlement labels through the production parser and reconciliation."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.local_ai import LocalAiBundle
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.screen import Text
from auction_tycoon.settlement import parse_settlement_summary, reconcile_settlement
from auction_tycoon.valuation import load_catalog
from tools.data_paths import default_data_dir, reconciled_settlements
from tools.review_settlement_labels import validated_facts

TARGET = ('20261206_155825', 4, 1)
CONTROLS = (('20261206_085729', 4, 8), ('20261206_150521', 6, 5))
FOCUS = (TARGET, *CONTROLS)


def _load_ocr(auto_dir):
    sys.path.insert(0, str(auto_dir / 'src'))
    previous = Path.cwd()
    try:
        os.chdir(auto_dir)
        from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam

        reader = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False))
        if not reader.init_model():
            raise RuntimeError('Could not load OneDragon OCR for the settlement replay')
        return reader
    finally:
        os.chdir(previous)


def _catalog_gallery(encoder, cache_path):
    """Use the deployed encoder with a reference gallery containing only the original catalog cards."""
    with np.load(cache_path, allow_pickle=False) as data:
        variants = data['has_alt']
        images = np.concatenate((data['icons'], data['alt_icons'][variants]), axis=0)
        gallery = copy(encoder)
        for field in ('grades', 'categories', 'prices'):
            setattr(gallery, field, np.concatenate((data[field], data[field][variants])))
        dims = np.concatenate((data['dimensions'], data['dimensions'][variants]), axis=0)
    gallery.dimensions = np.column_stack((dims, dims[:, 0] * dims[:, 1]))
    gallery.embeddings = np.concatenate([encoder.embed_batch(list(images[i:i + 64]))
                                         for i in range(0, len(images), 64)])
    return gallery


def _read(words, image, embedder, indexed, facts, catalog):
    cv2.setRNGSeed(573)
    diagnostics = []
    visual = parse_settlement_summary(words, image, embedder=embedder, diagnostics=diagnostics)
    archived_total = indexed['blind_box_value']
    sourced_by_ocr = visual.ready and visual.blind_box_value == archived_total
    # A missing title/total must not obscure the recognition comparison.
    source = visual if sourced_by_ocr else replace(visual, blind_box_value=archived_total, ready=True)
    checked = reconcile_settlement(source, catalog, facts)
    return {
        'entry': {'ocr_ready': visual.ready, 'ocr_total': visual.blind_box_value, 'trusted_total': archived_total,
                  'total_source': 'ocr' if sourced_by_ocr else 'verified_archive',
                  'reconciled': checked.reconciled, 'residual': checked.residual},
        'diagnostics': {(row['row'], row['col']): row for row in diagnostics},
        'items': {(item.row, item.col): asdict(item) for item in checked.items},
    }


def _case(read, cell, keep_candidates):
    coords = cell[1:]
    diagnostic = read['diagnostics'].get(coords, {})
    keys = ['r1_attempted', 'r1_used', 'r1', 'sift_price_conflict', 'pre_reconciliation',
            'catalog_geometry_attempted', 'catalog_geometry']
    if keep_candidates:
        keys.append('sift_candidates')
    return {**{key: diagnostic.get(key) for key in keys}, 'final': read['items'].get(coords)}


def _state(case, price):
    final = case['final']
    if final is None:
        return 'missing'
    if final['ambiguous'] or final['price'] is None:
        return 'ambiguous'
    return 'correct_confirmation' if final['price'] == price else 'wrong_confirmation'


def _metrics(rows):
    counts = {'before': Counter(), 'after': Counter()}
    added_errors = []
    for case in rows:
        for variant in counts:
            counts[variant][_state(case[variant], case['verified_price'])] += 1
        if _state(case['after'], case['verified_price']) == 'wrong_confirmation':
            if (_state(case['before'], case['verified_price']) != 'wrong_confirmation'
                    or case['before']['final']['price'] != case['after']['final']['price']):
                added_errors.append(case['cell'])
    return {'counts': {variant: dict(count) for variant, count in counts.items()},
            'new_wrong_confirmations': added_errors}


def audit(data_dir, auto_dir, *, catalog_verification=False):
    labels = load_reviewed_crop_labels(data_dir)
    cohort = defaultdict(list)
    for (stamp, r, c), label in sorted(labels.items()):
        if label is not None and label[-1] >= 500_000:
            cohort[stamp].append(((stamp, r, c), label[-1]))
    indexed, _ = reconciled_settlements(data_dir)
    catalog = load_catalog()
    ocr = _load_ocr(auto_dir)
    bundle = LocalAiBundle.load(data_dir)
    if bundle.embedder is None:
        raise RuntimeError('Could not load the local R1 embedder for the settlement replay')
    gallery = _catalog_gallery(bundle.embedder, data_dir / 'ml' / 'catalog_cards_cache.npz')
    modes = {'deployed_r1': bundle.embedder, 'catalog_only_r1_gallery': gallery, 'sift_only': None}
    output = {mode: {'matches': {}, 'cases': []} for mode in modes}
    for stamp, cells in cohort.items():
        entry = indexed[stamp]
        bgr = cv2.imdecode(np.frombuffer((data_dir / 'settlements' / f'{stamp}.png').read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Could not read archived image {stamp}')
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        words = [Text(text, match.center.x, match.center.y)
                 for text, matches in ocr.run_ocr(image, threshold=.67).items() for match in matches.arr]
        facts = validated_facts(entry, catalog)
        for mode, embedder in modes.items():
            selected = [row for row in cells if mode != 'sift_only' or row[0] in FOCUS]
            if not selected:
                continue
            baseline_override = 'verify_catalog_geometry' if catalog_verification else '_disputed_exact_price'
            with patch(f'auction_tycoon.settlement.{baseline_override}',
                       return_value=None if catalog_verification else False):
                baseline = _read(words, image, embedder, entry, facts, catalog)
            with (nullcontext() if catalog_verification
                  else patch('auction_tycoon.settlement.verify_catalog_geometry', return_value=None)):
                updated = _read(words, image, embedder, entry, facts, catalog)
            output[mode]['matches'][stamp] = {name: value['entry'] for name, value in
                                              (('before', baseline), ('after', updated))}
            output[mode]['cases'].extend(
                {'cell': cell, 'verified_price': price, 'before': _case(baseline, cell, cell in FOCUS),
                 'after': _case(updated, cell, cell in FOCUS)} for cell, price in selected
            )
    for mode, data in output.items():
        data.update(_metrics(data['cases']))
        target = next(case for case in data['cases'] if case['cell'] == TARGET)
        expected = ('correct_confirmation',) if catalog_verification else ('correct_confirmation', 'ambiguous')
        data['target_accepted'] = _state(target['after'], target['verified_price']) in expected
        if catalog_verification and mode != 'sift_only':
            data['controls_unchanged_and_correct'] = set(CONTROLS) == {
                case['cell'] for case in data['cases'] if case['cell'] in CONTROLS
                and _state(case['before'], case['verified_price']) == 'correct_confirmation'
                and _state(case['after'], case['verified_price']) == 'correct_confirmation'
            }
    return {
        'cohort_matches': len(cohort), 'cohort_prices': sum(map(len, cohort.values())), 'catalog_references': len(gallery.prices),
        'comparison': 'catalog_geometry_verification' if catalog_verification else 'cross_orientation_price_guard',
        'asset_revisions': bundle.asset_revisions,
        'reference_scope': {
            'deployed_r1': 'Historical sources in the deployed R1 weights and gallery cannot be excluded.',
            'catalog_only_r1_gallery': 'All match crops are excluded from SIFT and R1 references. R1 weights are reused.',
            'sift_only': 'Built-in game catalog templates only. Neither historical crops nor R1 weights are used.',
        },
        'modes': output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--auto-dir', type=Path, default=ROOT.parent / 'auto')
    parser.add_argument('--catalog-verification', action='store_true', help='Compare the geometric verification step')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.data_dir.resolve(), args.auto_dir.resolve(), catalog_verification=args.catalog_verification)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    report_keys = ('counts', 'new_wrong_confirmations', 'target_accepted', 'controls_unchanged_and_correct')
    summaries = {mode: {key: data[key] for key in report_keys if key in data}
                 for mode, data in report['modes'].items()}
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return any(not data['target_accepted'] or data['new_wrong_confirmations']
               or data.get('controls_unchanged_and_correct') is False
               or any(count.get('missing') for count in data['counts'].values()) for data in summaries.values())


if __name__ == '__main__':
    sys.exit(main())
