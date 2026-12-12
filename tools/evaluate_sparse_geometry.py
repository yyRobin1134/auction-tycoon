"""Pair the fixed AA43 replay with AA44 geometry variants and explain sparse cases."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.simulator import _parse_board, _parse_facts, ev_optimal_bid_cap, load_recorded_matches
from auction_tycoon.valuation import (candidates, load_catalog, simulate_board_scenarios,
                                      summarize_distribution)
from tools.data_paths import default_data_dir, reconciled_settlements
from tools.evaluate_hidden_value import fit_terminal_models, observed_quote, terminal_variants
from tools.evaluate_item_priors import archive_settlements, count_inputs, load_settlements
from tools.replay_display_candidates import _game_range, display_candidates, frozen_terminal_models
from tools.review_terminal_outlines import replay_geometry


def _read_json(path):
    return json.loads(path.read_bytes())


def _historical_models(data_dir, history, requested_folds, catalog):
    if not requested_folds:
        return {}
    cutoff = history['development_cutoff']
    settlements = {stamp: row for stamp, row in load_settlements(data_dir).items() if stamp <= cutoff}
    cases = tuple(case for case in load_recorded_matches(data_dir / 'matches')
                  if case.name in settlements and case.actual == settlements[case.name]['blind_box_value'])
    expected = {row['match'] for row in history['history_cases']}
    if {case.name for case in cases} != expected:
        raise ValueError('AA22 historical training identities changed')
    archived = {case.name: _read_json(data_dir / 'matches' / f'{case.name}.json') for case in cases}
    reviews = {key: label for key, label in load_reviewed_crop_labels(data_dir).items() if key[0] <= cutoff}
    by_match = defaultdict(dict)
    for (stamp, row, col), item in reviews.items():
        by_match[stamp][row, col] = item
    counts, _ = count_inputs(settlements, archive_settlements(), reviews)
    output = {}
    for fold in history['folds']:
        if fold['name'] not in requested_folds:
            continue
        held = set(fold['held_out'])
        fit = fit_terminal_models(data_dir, tuple(case for case in cases if case.name not in held), settlements,
                                  archived, {stamp: row for stamp, row in counts.items() if stamp not in held},
                                  catalog, by_match)
        output[fold['name']] = fit[:3]
    return output


def _case(stamp, frame, board=None):
    return SimpleNamespace(name=stamp, board=_parse_board(frame['board'] if board is None else board),
                           facts=_parse_facts(frame['facts']), display_range=_game_range(frame))


def _has_dashed_z(case):
    return any(item.grade == 'Z' and not item.outline_confirmed for item in case.board)


def _risk(case, frames, limits, catalog):
    dist = simulate_board_scenarios(case.board, case.facts, catalog)
    quote, early, jump = observed_quote(frames)
    value = summarize_distribution(dist, rival_highest=quote, early_final=early, has_large_jump=jump)
    frame = frames[-1]
    cap = None
    if type(frame.get('spend')) is int and type(frame.get('balance')) is int:
        cap = ev_optimal_bid_cap(dist, frame['spend'], frame['balance'], rival_highest=quote,
                                 profit_floor=limits.get('profit', 500_000), estimate_ceiling=value.prediction,
                                 early_final=early, has_large_jump=jump)
        if limits.get('bid_limit') and cap is not None:
            cap = min(cap, limits['bid_limit'])
    return {'board_prediction': value.prediction, 'bid_value': value.bid_value, 'simulated_ev_cap': cap}


def _changed_case(row, record, board, models, catalog):
    frames = record['final_snapshots']
    frame = frames[-1]
    prior, r2, hidden = models
    source_case, candidate = _case(row['match'], frame), _case(row['match'], frame, board)
    before, _, before_quote, old_variants = terminal_variants(source_case, frames, catalog, prior, r2, hidden)
    after, _, after_quote, variants = terminal_variants(candidate, frames, catalog, prior, r2, hidden)
    upper = source_case.display_range[1] if source_case.display_range else None
    snapshot_estimate = (frame.get('valuation') or {}).get('prediction')
    unchanged, _ = display_candidates(old_variants, before.cells, before_quote[0], upper, snapshot_estimate,
                                      dashed_z=_has_dashed_z(source_case))
    if any(unchanged[name] != row['predictions'][name] for name in ('aa30', 'aa39', 'aa43')):
        raise ValueError(f'AA43 baseline differs on {row["match"]}')
    risk_before, risk_after = (_risk(c, frames, record.get('limits') or {}, catalog)
                               for c in (source_case, candidate))
    # Reconstruct only the effect of geometry on the recorded snapshot estimate.
    delta = (risk_after['board_prediction'] or 0) - (risk_before['board_prediction'] or 0)
    adjusted = (snapshot_estimate + delta if snapshot_estimate is not None and snapshot_estimate + delta > 0
                else None)
    combined, _ = display_candidates(variants, after.cells, after_quote[0], upper, adjusted,
                                      dashed_z=_has_dashed_z(candidate))
    return {'aa43_with_geometry': combined['aa43'], 'snapshot_estimate_before': snapshot_estimate,
            'snapshot_estimate_after': adjusted, 'risk_before': risk_before, 'risk_after': risk_after,
            'actual_recorded_cap': frame.get('cap'), 'visible_cells_before': before.cells,
            'visible_cells_after': after.cells}


def _sparse_breakdown(stamp, record, row, settlement, external, models, catalog):
    frames = record['final_snapshots']
    case = _case(stamp, frames[-1])
    dist, _, _, variants = terminal_variants(case, frames, catalog, *models)
    weights = dist.weights
    dashed_z = [i for i, item in enumerate(dist.sampled) if item.grade == 'Z' and not item.outline_confirmed]
    s_counts = (dist.qualities == 'S').sum(axis=1)
    positive = weights > 0
    occupied = dist.visible_footprint
    def item_cells(item):
        return {(r, c) for r in range(item['row'], item['row'] + item['height'])
                for c in range(item['col'], item['col'] + item['width'])}

    confirmed = [item for item in settlement['items'] if not occupied & item_cells(item)]
    dashed_cells = {cell for i in dashed_z for cell in dist.sampled[i].visible_cells}
    dashed_truth = [item for item in settlement['items'] if dashed_cells & item_cells(item)]
    industrial = []
    for j, item in enumerate(dist.sampled):
        if item.grade != 'A' or item.category != '工业物资':
            continue
        options = candidates(item, catalog)
        industrial.append({'row': item.row, 'col': item.col, 'cells': item.cells, 'exact_price': item.exact_price,
                           'catalog_prices': sorted({option.price for option in options}),
                           'allocated_mean': float(np.average(dist.corrected[:, j], weights=weights))})
    base = variants['baseline']
    s_average = next((fact.value for fact in case.facts
                      if (fact.scope, fact.group, fact.metric) == ('grade', 'S', 'per_item')), None)
    without_s_average = None
    if s_average is not None:
        facts = tuple(fact for fact in case.facts if (fact.scope, fact.group, fact.metric) != ('grade', 'S', 'per_item'))
        altered = SimpleNamespace(name=stamp, board=case.board, facts=facts, display_range=case.display_range)
        _, _, _, altered_variants = terminal_variants(altered, frames, catalog, *models)
        without_s_average = altered_variants['baseline']
    return {'match': stamp, 'baseline_stages': base,
            'rival_display_lift': base['rival'] - base['r2'],
            'recorded_scenario_summary': frames[-1].get('scenario_summary'),
            'remove_only_s_average_counterfactual': without_s_average,
            'candidates': {k: row['predictions'][k] for k in ('aa30', 'aa39', 'aa43')},
            'external_reference': {key: external[key] for key in ('rule1207', 'exact_calc', 'exact_status')},
            'dashed_z_observed': len(dashed_z),
            'dashed_z_allocation_mean': float(np.average(dist.corrected[:, dashed_z].sum(axis=1), weights=weights)),
            'completely_unseen_z_mean': float(np.average(dist.unseen_z_price, weights=weights)),
            'completely_unseen_non_z_cells_mean': float(np.average(dist.non_z_missing, weights=weights)),
            's_count_hint': next((fact.value for fact in case.facts
                                 if (fact.scope, fact.group, fact.metric) == ('grade', 'S', 'count')), None),
            's_average_hint': s_average,
            'sampled_s_count_distribution': {int(n): float(weights[s_counts == n].sum() / weights.sum())
                                             for n in np.unique(s_counts[positive])},
            'visible_a_industrial_candidates': industrial,
            'scoring': {'actual': settlement['blind_box_value'],
                        'completely_unseen_total': sum(item['price'] for item in confirmed),
                        'completely_unseen_z_total': sum(item['price'] for item in confirmed if item['grade'] == 'Z'),
                        'dashed_overlap_z_total': sum(item['price'] for item in dashed_truth if item['grade'] == 'Z'),
                        'settled_s_count': sum(item['grade'] == 'S' for item in settlement['items']),
                        'a_industrial_actual_prices': sorted(item['price'] for item in settlement['items']
                                                             if item['grade'] == 'A' and item['category'] == '工业物资')}}


def evaluate(data_dir, report, aa22, fit, external):
    catalog = load_catalog()
    catalog_rows = _read_json(ROOT / 'auction_tycoon' / 'catalog.json')
    frozen = frozen_terminal_models(fit)
    groups = ('history', 'forward', 'post_aa43_selection')
    inputs = [row for group in groups[:2] for row in report[group]['cases']]
    records = {row['match']: _read_json(data_dir / 'matches' / f'{row["match"]}.json') for row in inputs}
    replacements = {}
    folds = set()
    for row in inputs:
        stamp = row['match']
        record = records[stamp]
        modes = ('raw', 'board_source') if stamp <= report['post_aa43_selection']['cutoff'] else ('board_source',)
        for mode in modes:
            board, decisions = replay_geometry(record['final_snapshots'], catalog_rows, mode=mode)
            if any(decision['status'] == 'replaced' for decision in decisions):
                replacements[stamp, mode] = (board, decisions)
                if 'fold' in row:
                    folds.add(row['fold'])
    oof = _historical_models(data_dir, aa22, folds, catalog)
    results, scored = [], {}
    for row in inputs:
        stamp = row['match']
        for mode in ('raw', 'board_source'):
            base = row['predictions']['aa43']
            context = replacements.get((stamp, mode))
            result = {'match': stamp, 'mode': mode, 'aa43': base, 'aa43_with_geometry': base,
                      'actual': row['actual']}
            if context:
                board, decisions = context
                models = oof[row['fold']] if 'fold' in row else frozen
                result.update(_changed_case(row, records[stamp], board, models, catalog), decisions=decisions)
            if mode == 'raw' and stamp > report['post_aa43_selection']['cutoff']:
                continue
            results.append(result)
            scored[stamp, mode] = result

    def summarize(items):
        errors = [(abs(item['aa43'] - item['actual']), abs(item['aa43_with_geometry'] - item['actual']))
                  for item in items]
        return {'matches': len(errors), 'aa43_mae': mean(a for a, _ in errors) if errors else None,
                'geometry_mae': mean(b for _, b in errors) if errors else None,
                'better': sum(b < a for a, b in errors), 'worse': sum(b > a for a, b in errors)}

    summaries = {}
    for group in groups:
        for mode in ('raw', 'board_source'):
            items = [item for row in report[group]['cases'] if (item := scored.get((row['match'], mode))) is not None
                     and item['actual'] is not None]
            summaries[f'{group}_{mode}'] = summarize(items) | {
                'under_10m': summarize([item for item in items if item['actual'] < 10_000_000]),
                'at_least_10m': summarize([item for item in items if item['actual'] >= 10_000_000]),
            }
    index, _ = reconciled_settlements(data_dir, include_low_value=True)
    by_match = {row['match']: row for row in inputs}
    sparse = [_sparse_breakdown(stamp, records[stamp], by_match[stamp], index[stamp], external[stamp], frozen, catalog)
              for stamp in ('20261211_213920', '20261211_220120')]
    return {'summaries': summaries, 'cases': results, 'sparse_cases': sparse, 'notes': [
        'Raw geometry counts are retrospective and can include repeat observations of cached inputs.',
        'The independent board-source branch skips missing provenance. The HUD-origin proxy is not used for prediction.',
        'The geometry variant keeps the locked fold models and reconstructs only the geometry-related delta in the snapshot estimate.',
        'Sparse allocations are weighted scenario diagnostics. Their means do not sum to the display estimate.',
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    for arg in ('aa22', 'fit', 'display', 'external', 'report'):
        parser.add_argument(f'--{arg}', required=True, type=Path)
    args = parser.parse_args()
    with args.external.open(encoding='utf-8-sig', newline='') as stream:
        external = {row['match']: row for row in csv.DictReader(stream)}
    report = evaluate(args.data_dir, _read_json(args.display), _read_json(args.aa22), _read_json(args.fit), external)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['summaries']))


if __name__ == '__main__':
    main()
