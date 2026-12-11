"""Report historical and current local forecasts, and test calibration on later matches."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.data_paths import default_data_dir, reconciled_settlements


def _round_numbers(rows):
    return {row['round_no'] for row in rows if type(row.get('round_no')) is int and row['round_no'] > 0}


def _trusted_total(match, index):
    terminal = match.get('settlement') or {}
    value = index.get('blind_box_value')
    items = index.get('items')
    valid_items = (items and all(type(item.get('price')) is int and item['price'] > 0 for item in items)
                   and sum(item['price'] for item in items) == value)
    # Some historical match JSON files predate a successful rerun of reconciliation.
    return value if type(value) is int and value > 0 and terminal.get('blind_box_value') == value and valid_items else None


def _positive_prediction(value):
    return type(value) in (int, float) and value > 0 and math.isfinite(value)


def _input_gap(row, origins, require_origin):
    board, facts, hud = row.get('board'), row.get('facts'), row.get('hud') or {}
    if not board or not isinstance(facts, list):
        return 'missing_board_or_facts'
    prediction = hud.get('prediction')
    if hud.get('source') != 'hud' or not _positive_prediction(prediction) or row.get('hud_reused'):
        return 'missing_fresh_hud_prediction'
    if require_origin:
        origin = origins.get(row.get('hud_origin_sequence')) or {}
        if any(origin.get(key) != row.get(key) for key in (
                'phase', 'round_no', 'hud', 'facts', 'highest', 'own_offer', 'leader_is_self', 'rival_highest_seen',
                'clue_actions_before', 'clue_action_states', 'clue_settlements_before', 'snipe_events_before',
                'own_clicks_before',
        )):
            return 'missing_matching_hud_origin'
        board_input = [{key: value for key, value in item.items() if key != 'scenario_candidate_prices'}
                       for item in board]
        if origin.get('board') != board_input or origin.get('display_range') != row.get('display_range'):
            return 'missing_matching_hud_origin'
    if row['phase'] == 'final' and row.get('before_own_final_bid') is not True:
        return 'unverified_prebid_context'
    return None


def _decision_sequence(row):
    return row.get('decision_sequence') or row['sequence']


def _legacy_display(match, actual):
    first = {}
    positive = 0
    if actual is not None and (match.get('match_format_version') or 0) < 2:
        for row in match.get('valuation_history') or []:
            prediction, round_no = row.get('display_prediction'), row.get('round_no')
            if (row.get('phase') not in ('buy', 'public', 'clue') or type(round_no) is not int or round_no < 1
                    or type(prediction) is not int or prediction <= 0):
                continue
            positive += 1
            first.setdefault(round_no, {'round_no': round_no, 'prediction': prediction,
                                        'phase': row['phase'], 'at': row.get('at'), 'actual': actual})
    return positive, list(first.values())


def load_round_samples(
    data_dir: Path, review_evidence: Path | None = None, review_annotations: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    indexed, _ = reconciled_settlements(data_dir)
    indexed = indexed or {}
    reviewed: dict[str, set] = {}
    if review_evidence is not None:
        with review_evidence.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row.get('independent_gold'):
                        reviewed.setdefault(row['stamp'], set()).add((row['row'], row['col']))
        if review_annotations is not None:
            from tools.evaluate_recognition_confidence import index_rows, join_reviews
            annotations, _ = join_reviews(index_rows(review_evidence), index_rows(review_annotations))
            for review in annotations:
                stamp, row, col = review.cell
                reviewed.setdefault(stamp, set()).add((row, col))
    samples, matches = [], []
    for file in sorted((data_dir / 'matches').glob('*.json')):
        stamp = file.stem
        match = json.loads(file.read_text(encoding='utf-8'))
        index = indexed.get(stamp, {})
        actual = _trusted_total(match, index)
        snapshots = match.get('round_snapshots') or []
        reached = {n for n in match.get('rounds_reached', ()) if type(n) is int and n > 0}
        for key in ('valuation_history', 'clue_events', 'final_snapshots', 'round_snapshots'):
            reached |= _round_numbers(match.get(key) or [])
        by_round, by_sequence, decisions = {}, {}, {}
        match_samples = []
        missing = {}
        trusted_targets = 0
        legacy_count, legacy_rows = _legacy_display(match, actual)
        format_version = match.get('match_format_version') or 0
        require_origin = format_version >= 3
        origins = {row['sequence']: row for row in match.get('hud_origins') or []}
        gaps_by_sequence = {}
        for row in sorted(snapshots, key=lambda row: row['sequence']):
            if type(row.get('round_no')) is not int:
                continue
            by_round.setdefault(row['round_no'], []).append(row)
            by_sequence[row['sequence']] = row
            sequence = _decision_sequence(row)
            gap = _input_gap(row, origins, require_origin)
            gaps_by_sequence[row['sequence']] = gap
            decision = decisions.setdefault(sequence, {
                'decision_sequence': sequence, 'round_no': row['round_no'], 'phase': row['phase'],
                'first_observation_sequence': row['sequence'], 'usable_observation_sequence': None,
                'first_observation_gap': gap,
            })
            if gap is None and decision['usable_observation_sequence'] is None:
                decision['usable_observation_sequence'] = row['sequence']
        for round_no in sorted(reached):
            options = by_round.get(round_no)
            if not options:
                missing[round_no] = 'missing_stable_snapshot' if 'round_snapshots' in match else 'legacy_missing_snapshot'
                continue
            first = options[0]
            # A later decision can include purchased clues, a newly disclosed total, or a new quote.
            selected = decisions[_decision_sequence(first)]['usable_observation_sequence']
            row = by_sequence.get(selected, first)
            reason = gaps_by_sequence[row['sequence']]
            known_total = any(f.get('scope') == 'all' and f.get('metric') == 'total' for f in row.get('facts') or ())
            if actual is None:
                reason = 'unverified_settlement_total'
            else:
                trusted_targets += 1
            if reason is None and known_total:
                reason = 'known_total_exact_check'
            if reason is not None:
                missing[round_no] = reason
            match_samples.append({
                'key': f'{stamp}:R{round_no}', 'match_id': stamp, 'kind': 'round', 'source': 'recorded_hud',
                'input': row, 'first_observation': first, 'actual': actual, 'exclusion': reason,
                'first_observation_gap': gaps_by_sequence[first['sequence']],
            })
        terminal = [row for rows in by_round.values() for row in rows if row['phase'] == 'final']
        terminal.sort(key=lambda row: row['sequence'])
        archived_terminal = [{**row, 'phase': 'final'} for row in match.get('final_snapshots') or []
                             if (row.get('hud') or {}).get('source') == 'hud']
        if terminal or archived_terminal:
            first = (terminal or archived_terminal)[0]
            first_gap = 'unverified_prebid_context'
            best = None
            if terminal:
                selected = decisions[_decision_sequence(first)]['usable_observation_sequence']
                best = by_sequence.get(selected)
                first_gap = gaps_by_sequence[first['sequence']]
            row = best if best is not None else (archived_terminal or terminal)[-1]
            reason = None if best is not None else first_gap
            if actual is None:
                reason = 'unverified_settlement_total'
            if reason is None and any(f.get('scope') == 'all' and f.get('metric') == 'total'
                                      for f in row.get('facts') or ()):
                reason = 'known_total_exact_check'
            match_samples.append({
                'key': f'{stamp}:final', 'match_id': stamp, 'kind': 'terminal', 'source': 'recorded_hud',
                'input': row, 'first_observation': first, 'actual': actual, 'exclusion': reason,
                'first_observation_gap': first_gap,
                'terminal_context': 'before_own_bid' if best is not None else 'last_observed_offline_only',
            })
        aliases = {(r['row'], r['col']) for r in match.get('verified_item_labels', ()) if r.get('verified_fields')}
        aliases |= reviewed.get(stamp, set())
        matches.append({
            'match_id': stamp, 'rounds_reached': sorted(reached), 'primary_snapshots': len(by_round),
            'trusted_targets': trusted_targets,
            'training_samples': len({_sample_id(row) for row in match_samples if row['exclusion'] is None}),
            'verified_item_labels': len(aliases),
            'settlement_image': index.get('image'),
            'settlement_image_available': (data_dir / 'settlements' / f'{stamp}.png').is_file(),
            'trusted_total': actual,
            'legacy_final_snapshot': actual is not None and format_version < 2 and bool(match.get('final_snapshots')),
            'coverage_gaps': missing, 'decision_points': list(decisions.values()),
            'legacy_display_positive_rows': legacy_count, 'legacy_display_rounds': legacy_rows,
        })
        samples.extend(match_samples)
    return samples, matches


def _coverage(board):
    return len({tuple(square) for item in board for square in item.get('visible_cells', ())})


def _features(row: dict, include_phase: bool) -> list[float]:
    snap = row['input']
    board = snap['board']
    value = snap['hud']['prediction']
    coverage = _coverage(board) / 120
    fixed = sum(item.get('exact_price') or 0 for item in board) / value
    known_high_grades = sum(f.get('scope') == 'grade' and f.get('group') in ('S', 'Z') for f in snap['facts'])
    features = [coverage, fixed, min(10, known_high_grades) / 10]
    if include_phase:
        features.extend(float(snap['phase'] == phase) for phase in ('buy', 'public', 'clue'))
    return features


def _fit(train: list[dict], test: list[dict], *, include_phase: bool) -> np.ndarray:
    matrices = [np.array([_features(row, include_phase) for row in rows]) for rows in (train, test)]
    train_x, test_x = [np.column_stack((np.ones(len(x)), x)) for x in matrices]
    counts = Counter(row['match_id'] for row in train)
    weights = np.array([1 / counts[row['match_id']] for row in train])
    ratio = np.array([np.log(row['actual'] / row['input']['hud']['prediction']) for row in train])
    penalty = np.diag([.1, *([2.] * (train_x.shape[1] - 1))])
    weighted_x = train_x.T * weights
    beta = np.linalg.solve(weighted_x @ train_x + penalty, weighted_x @ ratio)
    correction = test_x @ beta
    support = {phase: {row['match_id'] for row in train if row['input']['phase'] == phase}
               for phase in ('buy', 'public', 'clue', 'final')}
    if include_phase:
        correction = np.where([len(support[row['input']['phase']]) >= 4 for row in test], correction, 0)
    baseline = np.array([row['input']['hud']['prediction'] for row in test])
    return baseline * np.exp(np.clip(correction, -.25, .25))


def _metrics(rows: list[dict], estimates: np.ndarray) -> dict:
    actual = np.array([row['actual'] for row in rows])
    err = estimates - actual
    group_counts = Counter(row['match_id'] for row in rows)
    weights = np.array([1 / group_counts[row['match_id']] for row in rows])
    return {
        'samples': len(rows), 'matches': len(group_counts),
        'mae': float(np.average(abs(err), weights=weights)),
        'mape': float(np.average(abs(err) / actual, weights=weights)),
        'bias': float(np.average(err, weights=weights)),
    }


def _recorded_metrics(rows, prediction):
    pairs = [(row, prediction(row)) for row in rows if row['actual'] is not None]
    pairs = [(row, value) for row, value in pairs if _positive_prediction(value)]
    if not pairs:
        return None
    return _metrics([row for row, _ in pairs], np.array([value for _, value in pairs]))


def _sample_id(row):
    snap = row['input']
    return row['match_id'], snap.get('sequence', (snap['round_no'], snap['phase']))


def _current_prediction(row):
    return (row['input'].get('hud') or {}).get('prediction')


def _round_report(n, round_rows, matches):
    rows = [row for row in round_rows if row['input']['round_no'] == n]
    usable = [row for row in rows if row['exclusion'] is None]
    return {
        'reached': sum(n in row['rounds_reached'] for row in matches),
        'snapshots': len(rows),
        'first_with_prediction': sum(_positive_prediction((row.get('first_observation', row['input']).get('hud') or {})
                                                          .get('prediction')) for row in rows),
        'trusted_actual': sum(row['actual'] is not None for row in rows),
        'usable': len(usable),
        'gaps': dict(Counter(row['coverage_gaps'][n] for row in matches if n in row['coverage_gaps'])),
        'first_observation_gaps': dict(Counter(row['first_observation_gap'] for row in rows
                                                if row.get('first_observation_gap') is not None)),
        'errors': _recorded_metrics(usable, _current_prediction),
    }


def evaluate_rounds(samples: list[dict], matches: list[dict], offline_rows: tuple | list = ()) -> dict:
    eligible_by_id = {}
    for row in samples:
        if row['exclusion'] is None:
            eligible_by_id.setdefault(_sample_id(row), row)
    eligible = list(eligible_by_id.values())
    stamps = sorted({row['match_id'] for row in eligible})
    round_rows = [row for row in samples if row.get('kind', 'round') == 'round']
    terminal = [row for row in samples if row.get('kind') == 'terminal']
    final_prebid = [row for row in terminal if row['terminal_context'] == 'before_own_bid']
    final_offline = [row for row in terminal if row['terminal_context'] == 'last_observed_offline_only']
    legacy = [{**row, 'match_id': match['match_id']} for match in matches
              for row in match.get('legacy_display_rounds', ())]
    offline = [{**row, 'match_id': row['id']} for row in offline_rows]
    by_round = sorted({i for r in matches for i in r['rounds_reached']})
    eligible_round_ids = {_sample_id(row) for row in round_rows if row['exclusion'] is None}
    has_terminal = {row['match_id'] for row in terminal}
    final_eligible_ids = {_sample_id(row) for row in final_prebid if row['exclusion'] is None}
    final_eligible_ids.update(_sample_id(row) for row in eligible
                              if row['input']['phase'] == 'final' and row['match_id'] not in has_terminal)
    report = {
        'recorded_matches': len(matches), 'trusted_settlements': sum(r['trusted_total'] is not None for r in matches),
        'rounds_reached': sum(len(r['rounds_reached']) for r in matches),
        'actual_primary_snapshots': len(round_rows), 'usable_samples': len(eligible),
        'legacy_final_matches': sum(r['legacy_final_snapshot'] for r in matches),
        'verified_item_labels': sum(r['verified_item_labels'] for r in matches),
        'missing_original_images': sum(not r['settlement_image_available'] for r in matches if r['trusted_total'] is not None),
        'by_round': {n: _round_report(n, round_rows, matches) for n in by_round},
        'gaps': dict(Counter(reason for r in matches for reason in r['coverage_gaps'].values())),
        'sources': {
            'legacy_display_history': {
                'matches_with_positive_history': len({row['match_id'] for row in legacy}),
                'positive_rows': sum(r.get('legacy_display_positive_rows', 0) for r in matches),
                'first_positive_per_round': len(legacy),
                'by_round': {n: _recorded_metrics([row for row in legacy if row['round_no'] == n],
                                                lambda row: row['prediction']) for n in by_round},
            },
            'offline_recomputed': {
                'context': 'last_observed_final_board_and_facts',
                'definition': 'unconditional_scenario_p50',
                'errors': _recorded_metrics(offline, lambda row: row['p50']),
            },
            'recorded_hud': {
                'terminal': {'observed': len(terminal), 'prebid': len(final_prebid),
                             'trusted_actual': sum(row['actual'] is not None for row in terminal),
                             'usable': sum(row['exclusion'] is None for row in terminal),
                             'exclusions': dict(Counter(s['exclusion'] for s in terminal if s['exclusion'] is not None)),
                             'prebid_errors': _recorded_metrics(
                                 [s for s in final_prebid if s['exclusion'] is None], _current_prediction),
                             'last_observed_offline_errors': _recorded_metrics(final_offline, _current_prediction)},
            },
        },
        'phase_gate': 'awaiting_real_rounds',
    }
    split = int(len(stamps) * .75)
    if split < 10 or len(stamps) - split < 5:
        return report
    held = set(stamps[split:])
    train = [row for row in eligible if row['match_id'] not in held]
    test = [row for row in eligible if row['match_id'] in held]
    report['fit_matches'], report['holdout_matches'] = stamps[:split], stamps[split:]
    base = np.array([row['input']['hud']['prediction'] for row in test])
    estimates = {'current_hud': base}
    errors = [row['actual'] - row['input']['hud']['prediction'] for row in train]
    offsets = {}
    for lower in (0, 40, 80):
        inds = [i for i, row in enumerate(train) if min(80, (_coverage(row['input']['board']) // 40) * 40) == lower]
        if len({train[i]['match_id'] for i in inds}) >= 4:
            counts = Counter(train[i]['match_id'] for i in inds)
            offsets[lower] = float(np.average([errors[i] for i in inds],
                                              weights=[1 / counts[train[i]['match_id']] for i in inds]))
    estimates['coverage_offset'] = np.maximum(1, base + [
        offsets.get(min(80, (_coverage(row['input']['board']) // 40) * 40), 0) for row in test
    ])
    for name, with_phase in (('residual', False), ('residual_with_phase', True)):
        estimates[name] = _fit(train, test, include_phase=with_phase)
    groups = {
        'all': list(range(len(test))),
        'early': [i for i, row in enumerate(test) if row['input']['phase'] != 'final'],
        'final': [i for i, row in enumerate(test) if _sample_id(row) in final_eligible_ids],
        'high_value': [i for i, row in enumerate(test) if row['actual'] >= 10_000_000],
    }
    groups.update({f'R{n}': [i for i, row in enumerate(test) if row['input']['round_no'] == n
                             and _sample_id(row) in eligible_round_ids] for n in by_round})
    report['metrics'] = {name: {group: _metrics([test[i] for i in inds], values[inds])
                                for group, inds in groups.items() if inds}
                         for name, values in estimates.items()}
    intervals = [(r['input']['hud'].get('low'), r['input']['hud'].get('upper'), r['actual']) for r in test]
    valid = [(lo, hi, v) for lo, hi, v in intervals if lo is not None and hi is not None and lo <= hi]
    report['hud_intervals'] = ({'samples': len(valid), 'covered': sum(lo <= v <= hi for lo, hi, v in valid),
                               'mean_width': float(np.mean([hi - lo for lo, hi, _ in valid]))} if valid else None)
    report['phase_gate'] = 'offline_comparison_only'
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--export', type=Path, help='Local JSON with first observations, selected samples and report')
    parser.add_argument('--review-evidence', type=Path, help='Optional local per-item review JSONL')
    parser.add_argument('--review-annotations', type=Path, help='Independently inspected blind labels JSONL')
    parser.add_argument('--skip-offline-recompute', action='store_true', help='Skip replaying archived terminal boards')
    args = parser.parse_args()
    if args.review_annotations is not None and args.review_evidence is None:
        parser.error('--review-annotations requires --review-evidence')
    samples, matches = load_round_samples(args.data_dir, args.review_evidence, args.review_annotations)
    offline = []
    settlement_index = args.data_dir / 'settlements' / 'dataset.jsonl'
    if not args.skip_offline_recompute and settlement_index.is_file():
        from tools.calibrate_value_intervals import load_rows
        trusted = {r['match_id']: r['trusted_total'] for r in matches if r['trusted_total'] is not None}
        rows, _ = load_rows(args.data_dir)
        offline = [row for row in rows if trusted.get(row['id']) == row['actual']]
    report = evaluate_rounds(samples, matches, offline)
    report['sources']['offline_recomputed']['run'] = not args.skip_offline_recompute and settlement_index.is_file()
    if args.export is not None:
        args.export.write_text(json.dumps({'samples': samples, 'matches': matches, 'report': report},
                                          ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
