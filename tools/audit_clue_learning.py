"""Reproduce AA46's local cohort, candidate links and opening-Z experiment.

All targets and comparisons in this report are offline; no inferred board change or
pulse is a reveal label. Run with the sibling auto environment's Python.
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from auction_tycoon.facts import clue_title_key
from tools.audit_clue_and_terminal import _review_windows
from tools.data_paths import default_data_dir


def link_candidate(events, action):
    """Return event index, provenance and number of eligible inferred matches."""
    def consistent(e):
        return (e.get('at', '') <= action['at'] and e.get('phase') == action['phase']
                and e.get('round_no') == action['round_no'] and e.get('selected_slot') == action['slot']
                and any(c.get('slot') == action['slot'] and c.get('price') == action['offer']
                        and clue_title_key(c.get('text', '')) == clue_title_key(action['title'])
                        for c in e.get('cards', [])))
    seq = action.get('candidate_event_sequence')
    if seq is not None:
        matches = [(i, e) for i, e in enumerate(events) if e.get('sequence') == seq]
        if len(matches) != 1 or not consistent(matches[0][1]):
            return None, 'broken_explicit', len(matches)
        return matches[0][0], 'explicit_sequence', 1
    matches = [(i, e) for i, e in enumerate(events) if consistent(e)]
    return (matches[-1][0], 'inferred_latest', len(matches)) if matches else (None, 'unmatched', 0)


def model_fit(x, y):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    def objective(w):
        logits = z @ w[:-1] + w[-1]
        return np.logaddexp(0, logits).sum() - y @ logits + (w[:-1] @ w[:-1]) / 2
    def jac(w):
        delta = expit(z @ w[:-1] + w[-1]) - y
        return np.r_[z.T @ delta + w[:-1], delta.sum()]
    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=jac, method='L-BFGS-B',
                      options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8})
    if not result.success:
        raise RuntimeError(f'logistic optimization failed: {result.message}')
    return lambda xx: expit(((xx - center) / scale) @ result.x[:-1] + result.x[-1])


def model_report(openings):
    history = [r for r in openings if r['set'] == 'history' and r['eligible']]
    forward = [r for r in openings if r['set'] == 'new' and r['eligible']]
    def matrix(rows):
        return np.array([r['features'] for r in rows], dtype=float), np.array([r['target_has_z'] for r in rows], dtype=float)
    def metrics(rows, predictions, baseline):
        _, y = matrix(rows)
        return {'n': len(rows), 'model_brier': float(np.mean((predictions - y) ** 2)),
                'frequency_brier': float(np.mean((baseline - y) ** 2)),
                'model_correct_at_0_5': int(np.sum((predictions >= .5) == y)),
                'frequency_correct_at_0_5': int(np.sum((baseline >= .5) == y))}
    predictions, baseline = np.zeros(len(history)), np.zeros(len(history))
    for fold in sorted({r['fold'] for r in history}):
        train = [r for r in history if r['fold'] != fold]
        test_indices = [i for i, r in enumerate(history) if r['fold'] == fold]
        x, y = matrix(train); xx, _ = matrix([history[i] for i in test_indices])
        predictions[test_indices] = model_fit(x, y)(xx)
        baseline[test_indices] = y.mean()
    x, y = matrix(history); xx, _ = matrix(forward)
    future_predictions = model_fit(x, y)(xx); future_baseline = np.full(len(forward), y.mean())
    for row, pred, base in zip(history + forward, list(predictions) + list(future_predictions),
                               list(baseline) + list(future_baseline)):
        row['model_probability'], row['frequency_probability'] = float(pred), float(base)
    return {'features': ['items', 'cells', 'A_cells', 'B_cells', 'C_cells', 'S_cells', 'Z_cells'],
            'algorithm': 'L2 logistic regression, C=1, unpenalized intercept, training-fold population standardization',
            'history': metrics(history, predictions, baseline),
            'new': metrics(forward, future_predictions, future_baseline),
            'caveat': 'Exploratory reuse of historical folds and 7 forward cases; settlement labels are retrospective; no evidence of card-choice profit.'}


def evaluate(data_dir, cohort_file):
    with cohort_file.open(encoding='utf-8-sig', newline='') as f:
        cohort = list(csv.DictReader(f))
    if len({r['match'] for r in cohort}) != len(cohort):
        raise ValueError('Duplicate cohort match')
    counts = Counter(); actions = []; windows = []; openings = []; charges = []
    for row in cohort:
        match_id, group = row['match'], row['set']
        if group not in ('history', 'new'):
            raise ValueError(f'Unknown cohort set: {group}')
        match = json.loads((data_dir / 'matches' / (match_id + '.json')).read_text(encoding='utf-8'))
        events = match.get('clue_events', []); acts = match.get('clue_actions', [])
        settlements = match.get('clue_settlements', [])
        counts[group + '_matches'] += 1; counts[group + '_events'] += len(events)
        counts[group + '_events_with_decision_state'] += sum(bool(e.get('decision_state')) for e in events)
        counts[group + '_actions'] += len(acts); counts[group + '_settlements'] += len(settlements)
        v = events[0]['valuation'] if events else None
        grade = (v.get('grade_cells') or {}) if v else {}
        target = (match.get('settlement') or {}).get('grade_counts')
        if target is None:
            raise ValueError(f'{match_id}: missing settlement grade counts')
        openings.append({'match': match_id, 'set': group, 'fold': row['fold'],
                         'event_at': events[0]['at'] if events else None, 'features': ([v['items'], v['cells']] + [grade.get(g, 0) for g in 'ABCSZ']) if v else None,
                         'target_has_z': int(target.get('Z', 0) > 0),
                         'eligible': bool(v) and not bool(grade.get('Z', 0)),
                         'exclusion': 'missing_opening_event' if not v else ('already_saw_z' if grade.get('Z', 0) else None)})
        by_action = {}
        for i, s in enumerate(settlements, 1):
            aid = s.get('action_id')
            if aid:
                by_action.setdefault(aid, []).append((i, s))
            charges.append({'match': match_id, 'settlement_index': i, 'action_id': aid,
                            'charged': s.get('charged'), 'outcome': s.get('outcome')})
        if len({a['id'] for a in acts}) != len(acts):
            raise ValueError(f'{match_id}: duplicate action IDs')
        if any(len(linked) > 1 for linked in by_action.values()):
            raise ValueError(f'{match_id}: multiple settlements for one action; resolve before charging')
        if group == 'new' and (any(not s.get('action_id') for s in settlements) or
                               any(aid not in {a['id'] for a in acts} for aid in by_action)):
            raise ValueError(f'{match_id}: settlement references missing action')
        for a in acts:
            index, provenance, candidates = link_candidate(events, a)
            event = events[index] if index is not None else None
            linked = by_action.get(a['id'], [])
            if linked and a.get('charged') != linked[0][1].get('charged'):
                raise ValueError(f"{match_id}: action and settlement charges differ for {a['id']}")
            counts['action_' + a['status']] += 1; counts['link_' + provenance] += 1
            if len(linked) > 1:
                counts['actions_with_multiple_settlements'] += 1
            actions.append({'match': match_id, 'action_id': a['id'], 'status': a['status'],
                            'at': a['at'], 'phase': a['phase'], 'round_no': a['round_no'],
                            'slot': a['slot'], 'title': a['title'], 'offer': a['offer'],
                            'candidate_link': provenance, 'candidate_event_index_1based': index + 1 if index is not None else None,
                            'candidate_event_sequence': event.get('sequence') if event else None,
                            'candidate_event_at': event.get('at') if event else None,
                            'inferred_matching_events': candidates if provenance == 'inferred_latest' else None,
                            'has_predecision_board': bool(event and event.get('decision_state')),
                            'settlement_indices': [i for i, _ in linked],
                            'actual_charge': sum(s.get('charged') or 0 for _, s in linked) if linked else None,
                            'reveal_target': None, 'reveal_target_reason': 'no confirmed attribution or manual target',
                            'unselected_candidate_realized_gain': None})
        if match.get('clue_frame_windows'):
            for w in _review_windows(match, {}):
                counts['windows'] += 1; counts['frames'] += w['sampled_frames']
                counts['window_kind_' + w['kind']] += 1
                counts['comparable_windows'] += w['pulse_cells'] is not None
                counts['pulse_candidate_windows'] += bool(w['pulse_cells'])
                counts['stable_footprint_candidate_windows'] += bool(w['candidate_footprints'])
                windows.append({'match': match_id, **w})
    counts['settlement_charge_total_new'] = sum(c['charged'] or 0 for c in charges if c['match'] in {r['match'] for r in cohort if r['set'] == 'new'})
    counts['actions_with_predecision_board'] = sum(a['has_predecision_board'] for a in actions)
    counts['new_settlements_linked_to_action'] = sum(c['action_id'] is not None for c in charges if c['match'] in {r['match'] for r in cohort if r['set'] == 'new'})
    counts['opening_eligible_history'] = sum(r['eligible'] for r in openings if r['set'] == 'history')
    counts['opening_eligible_new'] = sum(r['eligible'] for r in openings if r['set'] == 'new')
    model = model_report(openings)
    return {'cohort_file': str(cohort_file), 'counts': dict(counts),
            'opening_z': model, 'opening_examples': openings, 'actions': actions,
            'settlement_charge_records': charges, 'flash_windows': windows,
            'eligibility': {'selection_context': 'Decision-state board present; inference links retain provenance.',
                            'random_reveal_supervision': 'Unknown unless a separately confirmed target attribution is supplied. Pulse candidates and stable-board differences are not labels.',
                            'deterministic_simulation': 'Settlement can supply simulated answers only after card-specific parsing and label reconciliation; this audit does not produce these labels.',
                            'actual_profit_or_counterfactual': 'Unpurchased card gains and card-attributed valuation changes are unknown; actual clue charges counted from settlement records only.',
                            'flash': 'Window detections are candidates; no manual target labels were supplied.'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--cohort', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    cohort = args.cohort or args.data_dir / 'review' / 'aa38_engine_comparison_20261212.csv'
    report = evaluate(args.data_dir, cohort)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'counts': report['counts'], 'opening_z': report['opening_z']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
