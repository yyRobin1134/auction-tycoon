"""Export item counts and evaluate them with match-level held-out folds."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auction_tycoon.item_priors import ItemPriors, count_items, counted_item_key
from auction_tycoon.clue_policy import qualifies_for_final_bid_buffer
from auction_tycoon.local_ai import LocalAiBundle, calibrated_display_prediction
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.simulator import load_recorded_matches
from auction_tycoon.strategy import Evidence
from auction_tycoon.valuation import (load_catalog, rival_display_estimate, simulate_board_scenarios,
                                     summarize_distribution, weighted_percentile)
from tools.data_paths import default_data_dir, match_value_exclusions, reconciled_settlements


def load_settlements(data_dir: Path) -> dict[str, dict]:
    records, _ = reconciled_settlements(data_dir)
    return {stamp: row for stamp, row in (records or {}).items()
            if row.get('items') and sum(item.get('price') or 0 for item in row['items']) == row['blind_box_value']}


def archive_settlements() -> list[dict]:
    rows = json.loads((ROOT / 'tests' / 'fixtures' / 'matches_corpus.json').read_text(encoding='utf-8'))
    return [row for row in rows if row.get('items')
            and all(item.get('price') and item.get('category') and not item.get('ambiguous') for item in row['items'])
            and sum(item['price'] for item in row['items']) == row.get('blind_box_value')]


def count_inputs(settlements: dict, archive: list[dict], reviews: dict) -> tuple[dict, list[dict]]:
    """Prepare count-only items keyed by match so folds can exclude entire matches."""
    combined = dict(settlements)
    for index, row in enumerate(archive):
        stamp = row.get('stamp') or row.get('match_id') or row.get('name') or f'archive:{index}'
        combined.setdefault(stamp, row)
    inputs, changes = {}, []
    for stamp, row in combined.items():
        items = []
        for item in row['items']:
            cell = stamp, item.get('row'), item.get('col')
            if cell not in reviews:
                items.append(item)
                continue
            prior = counted_item_key(item)
            reviewed = reviews[cell]
            if reviewed is None:
                current, reason = None, 'unresolved_review'
            elif reviewed[2:4] != (item.get('width'), item.get('height')):
                current, reason = None, 'footprint_mismatch'
            else:
                current, reason = reviewed, 'reviewed'
                grade, category, width, height, price = current
                items.append({'grade': grade, 'category': category, 'width': width, 'height': height, 'price': price})
            if prior != current or current is None:
                changes.append({'cell': cell, 'before': prior, 'after': current, 'reason': reason})
        inputs[stamp] = {'items': items}
    return inputs, changes


def export_priors(settlements, archive, reviews, counts_report):
    inputs, changes = count_inputs(settlements, archive, reviews)
    counts = count_items(inputs.values()).counts
    return {'reconciled_live': len(settlements), 'reconciled_archive': len(inputs) - len(settlements),
            'exclusions': counts_report,
            'reviewed_labels': {'replaced': sum(r['before'] is not None and r['after'] is not None for r in changes),
                                'newly_verified': sum(r['before'] is None and r['after'] is not None for r in changes),
                                'excluded_from_previous_counts': sum(r['before'] is not None and r['after'] is None
                                                                    for r in changes)},
            'counts': [[*key, count] for key, count in sorted(counts.items())]}


def folds(matches: tuple, n_folds: int = 5):
    for idx in range(n_folds):
        yield matches[idx::n_folds]


def estimate(case, catalog, priors: ItemPriors | None, settlement: dict,
             calibrator: LocalAiBundle | None = None, *, observed_rival: int | None = None) -> dict:
    dist = simulate_board_scenarios(case.board, case.facts, catalog, item_priors=priors)
    board = summarize_distribution(dist)
    estimated_cells = np.maximum(dist.used_cells, dist.cells) + dist.accounted_cells + dist.non_z_missing + dist.unseen_z_cells
    prediction = board.prediction or board.low
    result = {'name': case.name, 'actual': case.actual, 'actual_cells': settlement['total_cells'],
              'prediction': prediction, 'visible_cells': dist.cells,
              'seen_z': sum(item.grade == 'Z' for item in case.board),
              'predicted_cells': dist.whole.get('cells') or weighted_percentile(estimated_cells, dist.weights, .50),
              'non_z_density': round(dist.non_z_density),
              'unseen_z_mean': round(float(np.average(dist.unseen_z_price, weights=dist.weights)))}
    if calibrator is not None:
        def evidence_from(value):
            return Evidence(display_range=case.display_range, board_low=value.low, board_prediction=value.prediction,
                            board_bid_value=value.bid_value, board_supported_prediction=value.supported_prediction,
                            whole_total=value.whole_total, board_cells=value.cells,
                            final_bid_buffer_allowed=qualifies_for_final_bid_buffer(value))

        evidence = evidence_from(board)
        risk_evidence = evidence_from(summarize_distribution(simulate_board_scenarios(case.board, case.facts, catalog)))
        raw_display, _ = calibrated_display_prediction(evidence, board, dist, case.facts, None, risk_evidence=risk_evidence)
        calibrated, used = calibrated_display_prediction(evidence, board, dist, case.facts, calibrator,
                                                          risk_evidence=risk_evidence)
        result.update(raw_display=prediction if raw_display is None else raw_display,
                      calibrated_display=prediction if calibrated is None else calibrated, r2_used=used)
        fusion = rival_display_estimate(dist, board, calibrated, observed_rival, early_final=case.early_final,
                                        has_large_jump=case.has_large_jump) if calibrated and observed_rival else None
        result.update(final_display=fusion[0] if fusion else result['calibrated_display'], rival_used=fusion is not None)
    return result


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {'cases': 0, 'mape': None, 'bias': None, 'cohorts': {'under_40': {'cases': 0, 'mape': None, 'bias': None}}}
    ratio = np.array([(row['prediction'] - row['actual']) / row['actual'] for row in rows])
    high = np.array([row['predicted_cells'] - row['actual_cells'] for row in rows if row['visible_cells'] >= 65])
    groups = {
        'low_coverage': [i for i, row in enumerate(rows) if row['visible_cells'] < 40],
        'under_40': [i for i, row in enumerate(rows) if row['visible_cells'] < 40],
        'mid_coverage': [i for i, row in enumerate(rows) if 60 <= row['visible_cells'] <= 79],
        'one_seen_z': [i for i, row in enumerate(rows) if row['seen_z'] == 1],
        'value_at_least_10m': [i for i, row in enumerate(rows) if row['actual'] >= 10_000_000],
    }
    absolute = np.array([abs(row['prediction'] - row['actual']) for row in rows])
    return {'cases': len(rows), 'mape': float(np.abs(ratio).mean()), 'bias': float(ratio.mean()), 'mae': float(absolute.mean()),
            'density_gt_90000': sum(row['non_z_density'] > 90_000 for row in rows),
            'density_gt_65000': sum(row['non_z_density'] > 65_000 for row in rows),
            'high_coverage_cases': len(high), 'high_coverage_cell_bias': float(high.mean()) if len(high) else None,
            'high_coverage_cell_mae': float(np.abs(high).mean()) if len(high) else None,
            'cohorts': {
                name: {'cases': len(indices), 'mape': float(np.abs(ratio[indices]).mean()),
                       'bias': float(ratio[indices].mean()),
                       'mae': float(absolute[indices].mean()),
                       'max_density': max(rows[i]['non_z_density'] for i in indices)}
                for name, indices in groups.items() if indices
            } | ({'under_40': {'cases': 0, 'mape': None, 'bias': None}} if not groups['under_40'] else {})}


def evaluate(data_dir: Path, *, calibrate: bool = False, compare_reviewed: bool = False) -> dict:
    settlements = load_settlements(data_dir)
    archive = archive_settlements()
    prior_rows, changes = count_inputs(settlements, archive, load_reviewed_crop_labels(data_dir))
    baseline_rows, _ = count_inputs(settlements, archive, {}) if compare_reviewed else ({}, [])
    _, exclusions = reconciled_settlements(data_dir)
    exclusions = {**exclusions, **match_value_exclusions(data_dir),
                  'excluded_invalid_items': exclusions['rich_tier'] - len(settlements)}
    matches = tuple(case for case in load_recorded_matches(data_dir / 'matches') if case.name in settlements)
    quotes = {}
    if calibrate:
        for case in matches:
            replay = json.loads((data_dir / 'matches' / f'{case.name}.json').read_text(encoding='utf-8'))
            quotes[case.name] = replay['final_snapshots'][-1].get('rival_highest_seen')
    catalog = load_catalog()
    plain, held_out, fold_outcomes, baseline = [], [], [], []
    uniform = count_items(())
    for fold_index, fold in enumerate(folds(matches), 1):
        if not fold:
            continue
        start = len(held_out)
        held = frozenset(case.name for case in fold)
        training = {stamp: row for stamp, row in prior_rows.items() if stamp not in held}
        priors = count_items(training.values())
        plain.extend(estimate(case, catalog, uniform, settlements[case.name]) for case in fold)
        if calibrate:
            from tools.train_local_ai import _build_tabular_datasets, train_r2_calibrator

            with TemporaryDirectory() as temp:
                directory = Path(temp)
                model_dir = directory / 'ml'
                model_dir.mkdir()
                datasets, _ = _build_tabular_datasets(data_dir, item_priors=priors, excluded_matches=held)
                train_r2_calibrator(datasets, model_dir)
                bundle = LocalAiBundle.load(directory, allow_bundled=False)
                held_out.extend(estimate(case, catalog, priors, settlements[case.name], bundle,
                                         observed_rival=quotes[case.name]) for case in fold)
        else:
            held_out.extend(estimate(case, catalog, priors, settlements[case.name]) for case in fold)
        fold_rows = held_out[start:]
        outcome = {'fold': fold_index, 'oof': metrics(fold_rows)}
        if compare_reviewed:
            # Isolate the prior on the same board, before R2 or rival signals.
            old_priors = count_items(row for stamp, row in baseline_rows.items() if stamp not in held)
            old = [estimate(case, catalog, old_priors, settlements[case.name]) for case in fold]
            baseline.extend(old)
            outcome.update(training_matches=sorted(training), holdout_matches=sorted(held),
                           holdout_count_contribution=sum(count_items(training[stamp] for stamp in held & training.keys())
                                                          .counts.values()),
                           count_total=sum(priors.counts.values()), before_review=metrics(old))
        if calibrate:
            for key in ('raw_display', 'calibrated_display', 'final_display'):
                outcome[key] = metrics([{**row, 'prediction': row[key]} for row in fold_rows])
        fold_outcomes.append(outcome)
    report = {'uniform': metrics(plain), 'oof': metrics(held_out), 'predictions': held_out,
              'exclusions': exclusions, 'fold_outcomes': fold_outcomes}
    if compare_reviewed:
        shifts = [{'match': old['name'], 'actual': old['actual'], 'before': old['prediction'], 'after': new['prediction']}
                  for old, new in zip(baseline, held_out, strict=True)]
        report['review_comparison'] = {'before': metrics(baseline), 'after': metrics(held_out),
                                       'predictions': shifts, 'changes': changes}
    if calibrate:
        for key in ('raw_display', 'calibrated_display', 'final_display'):
            report[key] = metrics([{**row, 'prediction': row[key]} for row in held_out])
        report['calibrated_cases'] = sum(row['r2_used'] for row in held_out)
        report['rival_cases'] = sum(row['rival_used'] for row in held_out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir(),
                        help='数据目录，默认读取 AUCTION_TYCOON_DATA_DIR 或相邻一条龙目录')
    parser.add_argument('--write-priors', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--calibrate', action='store_true', help='Retrain R2 for each held-out fold')
    parser.add_argument('--compare-reviewed', action='store_true', help='Compare the prior before and after local label review')
    args = parser.parse_args()
    settlements = load_settlements(args.data_dir)
    archive = archive_settlements()
    if args.write_priors:
        _, counts_report = reconciled_settlements(args.data_dir)
        exclusions = {**counts_report, **match_value_exclusions(args.data_dir),
                      'excluded_invalid_items': counts_report['rich_tier'] - len(settlements)}
        out = export_priors(settlements, archive, load_reviewed_crop_labels(args.data_dir), exclusions)
        args.write_priors.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    report = evaluate(args.data_dir, calibrate=args.calibrate, compare_reviewed=args.compare_reviewed)
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('predictions', 'review_comparison')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
