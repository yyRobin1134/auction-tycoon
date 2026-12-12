"""Review recent local clue events, board clips and terminal HUD changes."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.clue_policy import expected_opening_unknowns, select_clue_plan
from auction_tycoon.facts import Fact, clue_title_key
from auction_tycoon.item_priors import load_item_priors
from auction_tycoon.local_ai import LocalAiBundle, calibrated_display_prediction
from auction_tycoon.record_version import asset_revision
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Clue
from auction_tycoon.valuation import load_catalog, rival_display_estimate, simulate_board_scenarios, summarize_distribution
from auction_tycoon.voi import _max_cells_value_answers
from tools.data_paths import default_data_dir, reconciled_settlements
from tools.audit_visible_item_values import footprint
from tools.evaluate_hidden_value import _evidence, observed_quote
from tools.evaluate_round_forecasts import _trusted_total

FOCUS = ('20261211_212837', '20261211_213311')
_ATTRIBUTES = ('grade', 'category', 'exact_price')


def _shape(item):
    return tuple(sorted(tuple(cell) for cell in item['visible_cells']))


def _board_diff(before, after):
    a = {_shape(item): item for item in before if item['outline_confirmed']}
    b = {_shape(item): item for item in after if item['outline_confirmed']}
    old_visible = set(cell for item in before for cell in map(tuple, item['visible_cells']))
    new_visible = set(cell for item in after for cell in map(tuple, item['visible_cells']))
    learned = [{'footprint': cells, 'field': key, 'value': b[cells][key]}
               for cells in sorted(a.keys() & b.keys()) for key in _ATTRIBUTES
               if a[cells].get(key) is None and b[cells].get(key) is not None]
    return {'added_outlines': sorted(b.keys() - a.keys()), 'removed_outlines': sorted(a.keys() - b.keys()),
            'new_attributes_on_aligned_items': learned, 'visible_cells_delta': len(new_visible) - len(old_visible),
            'known_grade_cells_delta': (sum(len(cells) for cells, item in b.items() if item['grade'])
                                        - sum(len(cells) for cells, item in a.items() if item['grade']))}


def _candidate_event(events, action):
    expected = action.get('candidate_event_sequence')
    if expected is not None:
        return next((event for event in events if event.get('sequence') == expected), None)
    return next((event for event in reversed(events)
                 if event['at'] <= action['at'] and event['phase'] == action['phase']
                 and event['round_no'] == action['round_no'] and event['selected_slot'] == action['slot']
                 and any(card['slot'] == action['slot'] and card['price'] == action['offer']
                         and clue_title_key(card['text']) == clue_title_key(action['title'])
                         for card in event['cards'])), None)


def _clue_ledger(match):
    events, actions = match['clue_events'], {row['id']: row for row in match['clue_actions']}
    rows = []
    for index, settlement in enumerate(match['clue_settlements'], 1):
        action_id = settlement.get('action_id')
        action = actions.get(action_id)
        event = _candidate_event(events, action) if action else None
        after = next((row for row in match['round_snapshots']
                      if row['at'] >= settlement['at'] and row['clue_settlements_before'] >= index), None)
        context = event.get('decision_state') if event else None
        observed = _board_diff(context['board'], after['board']) if context and after else None
        # The first recorded stable board can include free information and other effects.
        rows.append({
            'settlement_index': index, 'purchase_type': settlement['kind'], 'paid': settlement['charged'],
            'outcome': settlement.get('outcome'), 'title': settlement['title'], 'action': action,
            'candidates': event, 'first_stable_snapshot': after['sequence'] if after else None,
            'first_stable_phase': after['phase'] if after else None, 'observed_board_change': observed,
            'effect': 'unknown',
        })
    return rows


def _price_summary(dist):
    value = summarize_distribution(dist)
    return {'p10_supported': value.low, 'prediction': value.prediction, 'bid_value': value.bid_value,
            'p80': value.upper, 'visible_cells': value.cells}


def _replay_cards(event, catalog, limits, settlement):
    state = event['decision_state']
    board, facts = _parse_board(state['board']), _parse_facts(state['facts'])
    dist = simulate_board_scenarios(board, facts, catalog)
    cards = tuple(Clue(row['slot'], row['text'], row['price'], (0, 0), row['highest']) for row in event['cards']
                  if row['price'] is not None)
    plan = select_clue_plan(
        cards, tuple(card for card in cards if card.slot in state['eligible_slots']), dist.cells, board, facts,
        summarize_distribution(dist), dist, catalog, state['remaining'], limits['clue_budget'],
        state['tracked_slot'], state['reserved'], decision_cost=state['decision_cost'], round_no=event['round_no'],
        phase=event['phase'], revealed_hv_fields=frozenset(state['revealed_hv_fields']),
        profit_floor=limits['profit'], bid_ceiling=state['bid_ceiling'], bid_balance=state['bid_balance'],
    )
    scored = []
    for card in cards:
        result = plan.voi_evals.get(card.slot)
        row = {'slot': card.slot, 'title': card.text, 'price': card.price, 'score': result.voi if result else None,
               'score_branch': result.kind if result else None, 'price_limit': plan.price_limits.get(card.text),
               'reason': plan.assessments[card.text][1]}
        if event['round_no'] == 1:
            row['expected_targets_with_unknown_attribute'] = expected_opening_unknowns(card.text, board, dist)
        if result and result.kind == 'max_cells_value':
            answers = _max_cells_value_answers(dist)
            row['max_cells_value'] = {'scenarios_with_ties': sum(len(choices) > 1 for choices in answers),
                                      'scenarios_without_price': sum(choices == (None,) for choices in answers),
                                      'possible_prices': sorted({price for choices in answers for price in choices
                                                                 if price is not None})}
        if result and result.kind == 'grade_C_total' and settlement:
            answer = sum(item['price'] for item in settlement['items'] if item['grade'] == 'C')
            informed = simulate_board_scenarios(board, (*facts, Fact('grade', 'C', 'total', answer)), catalog)
            row['settlement_oracle'] = {'recorded_c_subtotal': answer, 'pre_purchase': _price_summary(dist),
                                        'with_recorded_subtotal': _price_summary(informed),
                                        'ambiguous_items': sum(bool(item.get('ambiguous')) for item in settlement['items'])}
        scored.append(row)
    return {'recorded': event, 'replayed': scored, 'replayed_selected_slot': plan.chosen.slot if plan.chosen else None}


def _tile_brightness(frame):
    encoded = np.frombuffer(base64.b64decode(frame['board_jpeg'], validate=True), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (340, 408):
        raise ValueError('Invalid local board thumbnail')
    tiles = image.reshape(10, 34, 12, 34).transpose(0, 2, 1, 3)
    edges = np.concatenate([tiles[:, :, :3].reshape(10, 12, -1), tiles[:, :, -3:].reshape(10, 12, -1),
                            tiles[:, :, 3:-3, :3].reshape(10, 12, -1),
                            tiles[:, :, 3:-3, -3:].reshape(10, 12, -1)], axis=2)
    return np.stack([np.percentile(tiles[:, :, 3:-3, 3:-3], 85, axis=(2, 3)),
                     np.percentile(edges, 85, axis=2)], axis=2)


def _pulse_candidates(frames, values=None):
    if len(frames) < 3:
        return None
    if values is None:
        values = [_tile_brightness(frame) for frame in frames]
    hits = set()
    usable = False
    for i in range(1, len(frames) - 1):
        prev, middle, after = frames[i - 1:i + 2]
        if after['sequence'] - prev['sequence'] != 2 or after['elapsed_ms'] - prev['elapsed_ms'] > 1_500:
            continue
        usable = True
        a, b, c = values[i - 1:i + 2]
        rise, fall = b - a, b - c
        if np.count_nonzero((rise >= 18).any(axis=2)) > 30 or np.count_nonzero((fall >= 18).any(axis=2)) > 30:
            continue
        mask = ((rise >= 18) & (fall >= 18) & (np.abs(a - c) <= 10)).any(axis=2)
        hits.update((int(r), int(col)) for r, col in zip(*np.where(mask)))
    return sorted(hits) if usable else None


def _review_windows(match, annotations):
    rows = []
    for number, window in enumerate(match.get('clue_frame_windows', ()), 1):
        frames = window['frames']
        brightness = [_tile_brightness(frame) for frame in frames]
        hits = _pulse_candidates(frames, brightness)
        stable = next((frame for frame in reversed(frames)
                       if frame['outline_stable'] and frame['sequence'] > window['anchor_frame']), None)
        footprints = {tuple(sorted(map(tuple, shape))) for shape in (stable['stable_outlines'] if stable else ())
                      if hits and set(map(tuple, shape)).intersection(hits)}
        label = annotations.get((match['match_id'], number))
        score = None
        if label and label['effect'] in ('new_attribute', 'already_known', 'no_reveal') and hits is not None and stable:
            targets = {tuple(sorted(map(tuple, shape))) for shape in label['footprints']}
            score = {'matched': len(targets & footprints), 'missed': len(targets - footprints),
                     'misbound': len(footprints - targets)}
        rows.append({key: value for key, value in window.items() if key != 'frames'} | {
            'window': number, 'sampled_frames': len(frames), 'pulse_cells': hits,
            'candidate_footprints': sorted(footprints), 'stable_board_frame': stable['sequence'] if stable else None,
            'frame_sequence': [frame['sequence'] for frame in frames],
            'frame_elapsed_ms': [frame['elapsed_ms'] for frame in frames],
            'brightness_bands': [value.round().astype(int).tolist() for value in brightness],
            'manual_label': label, 'target_comparison': score,
        })
    return rows


def _display_replay(frame, prefix, catalog, bundle, unstable):
    case = SimpleNamespace(board=_parse_board(frame['board']), facts=_parse_facts(frame['facts']),
                           display_range=frame.get('display_range'))
    risk = _evidence(case, summarize_distribution(simulate_board_scenarios(case.board, case.facts, catalog)))
    dist = simulate_board_scenarios(case.board, case.facts, catalog, item_priors=load_item_priors())
    board = summarize_distribution(dist)
    evidence = _evidence(case, board)
    hud = frame['hud']
    raw_forecast = evidence.estimate()
    if not raw_forecast or raw_forecast[1] != hud['raw_prediction']:
        return None
    r2, r2_used = calibrated_display_prediction(evidence, board, dist, case.facts, bundle, risk_evidence=risk)
    if r2 is None or r2_used != hud['r2_used']:
        return None
    floor = hud.get('low') or 0
    quote, early, jump = observed_quote(prefix)

    def fuse(prediction):
        fusion = (rival_display_estimate(dist, board, prediction, quote, early_final=early, has_large_jump=jump,
                                        display_floor=floor) if quote and hud['rival_signal_used'] else None)
        return max(floor, fusion[0] if fusion else prediction)

    if fuse(r2) != hud['prediction']:
        return None
    reduced = (raw_forecast[1] + r2 + 1) // 2 if unstable and r2_used else r2
    return {'r2_only': r2, 'rival_lift': hud['prediction'] - max(floor, r2),
            'half_r2_then_same_rival_fusion': fuse(reduced)}


def _terminal_changes(match, actual, settlement, catalog, bundle, comparable_assets):
    scans = []
    previous = None
    frames = match['final_snapshots']
    settled_outlines = {tuple(sorted(cells)) for item in (settlement.get('items') or [])
                        if (cells := footprint(item))}
    for i, frame in enumerate(frames):
        origin = frame.get('hud_origin_sequence')
        if previous is not None and origin == previous.get('hud_origin_sequence') and origin is not None:
            continue
        hud, valuation = frame.get('hud') or {}, frame.get('valuation') or {}
        raw, current = hud.get('raw_prediction'), hud.get('prediction')
        if raw is None or current is None:
            continue
        changed = _board_diff(previous['board'], frame['board']) if previous else None
        same_context = previous and previous['facts'] == frame['facts'] and all(
            previous.get(key) == frame.get(key) for key in ('display_range', 'rival_highest_seen'))
        unstable = bool(same_context and changed['visible_cells_delta'] == 0 and changed['removed_outlines']
                        and not changed['new_attributes_on_aligned_items'])
        # Consecutive final snapshots can reuse one HUD origin. Wait only for an independently observed input.
        hold_candidate = previous['hud']['prediction'] if unstable else current
        estimates = {'raw_hud': raw, 'recorded_hud': current, 'wait_for_independent_origin': hold_candidate}
        model_replay = _display_replay(frame, frames[:i + 1], catalog, bundle, unstable) if comparable_assets else None
        if model_replay:
            estimates['r2_half_on_outline_loss'] = model_replay['half_r2_then_same_rival_fusion']
        settled_changes = None
        if changed and settled_outlines:
            settled_changes = {key: [cells for cells in changed[key] if cells in settled_outlines]
                               for key in ('added_outlines', 'removed_outlines')}
        scans.append({
            'at': frame['at'], 'sequence': frame.get('sequence'), 'seconds': frame.get('seconds'),
            'hud_origin': origin, 'board_change': changed, 'valuation': valuation,
            'display_range': frame.get('display_range'), 'rival_highest_seen': frame.get('rival_highest_seen'),
            'actual_cap': frame.get('cap'), 'r2_used': hud['r2_used'], 'rival_used': hud['rival_signal_used'],
            'same_visible_cells_outline_loss': unstable, 'estimates': estimates, 'verified_valuation_replay': model_replay,
            'outline_changes_seen_in_settlement': settled_changes,
            'absolute_error': {key: abs(amount - actual) for key, amount in estimates.items()} if actual else None,
        })
        previous = frame
    return scans


def _terminal_summary(rows):
    groups = {
        'low_value': [row for row in rows if 0 < (row['actual'] or 0) < 1_000_000],
        'ordinary': [row for row in rows if 1_000_000 <= (row['actual'] or 0) < 10_000_000],
        'high': [row for row in rows if (row['actual'] or 0) >= 10_000_000],
    }
    output = {}
    for group, cases in groups.items():
        pairs = {}
        for variant in ('raw_hud', 'wait_for_independent_origin', 'r2_half_on_outline_loss'):
            errors = [row['terminal_changes'][-1]['absolute_error'] for row in cases if row['terminal_changes']]
            errors = [(error['recorded_hud'], error[variant]) for error in errors if variant in error]
            pairs[variant] = {'matches': len(errors), 'baseline_mae': mean(a for a, _ in errors) if errors else None,
                              'candidate_mae': mean(b for _, b in errors) if errors else None,
                              'better': sum(b < a for a, b in errors), 'worse': sum(b > a for a, b in errors)}
        output[group] = pairs
    return output


def evaluate(data_dir, cutoff, annotations=()):
    index, _ = reconciled_settlements(data_dir, include_low_value=True)
    catalog = load_catalog()
    bundle = LocalAiBundle.load(data_dir)
    packaged = ROOT / 'auction_tycoon'
    revisions = {name: asset_revision(packaged / name) for name in ('catalog.json', 'item_priors.json')}
    revisions.update(bundle.asset_revisions or {})
    display_assets = ('catalog.json', 'item_priors.json', 'residual_calibrator.onnx', 'residual_calibrator_meta.json')
    labels = {(row['match'], row['window']): row for row in annotations}
    rows = []
    for path in sorted((data_dir / 'matches').glob('*.json')):
        if path.stem <= cutoff:
            continue
        match = json.loads(path.read_text(encoding='utf-8'))
        settlement = (index or {}).get(path.stem) or {}
        actual = _trusted_total(match, settlement)
        probes = {}
        for event in match['clue_events']:
            if not event.get('decision_state') or not (event.get('extra_rankings') or {}).get('voi'):
                continue
            if path.stem == FOCUS[0] and event['at'].startswith('21:30:45'):
                probes.setdefault('low_box_stop', event)
            if path.stem == FOCUS[1] and event['at'].startswith('21:35:51') and event['selected_slot'] is not None:
                probes.setdefault('largest_item_tie', event)
            if path.stem == FOCUS[1] and event['round_no'] == 1 and event['phase'] == 'buy' and event['selected_slot'] is not None:
                probes.setdefault('opening_floor', event)
        ledger = _clue_ledger(match)
        comparable = all(revisions.get(name) and revisions[name] == (match.get('asset_revisions') or {}).get(name)
                         for name in display_assets)
        rows.append({'match': path.stem, 'actual': actual, 'recorded_outcome': (match.get('settlement') or {}).get('outcome'),
                     'paid_clues': sum(row['paid'] or 0 for row in ledger),
                     'clue_ledger': ledger, 'direct_replays': {key: _replay_cards(event, catalog, match['limits'],
                                                                                 settlement if actual else None)
                                                              for key, event in probes.items()},
                     'flash_windows': _review_windows(match, labels),
                     'terminal_changes': _terminal_changes(match, actual, settlement if actual else {},
                                                            catalog, bundle, comparable)})
    flash_windows = [window for row in rows for window in row['flash_windows']]
    flash_scores = [window['target_comparison'] for window in flash_windows if window['target_comparison'] is not None]
    totals = Counter()
    for score in flash_scores:
        totals.update(score)
    return {'cutoff': cutoff, 'cases': rows, 'terminal_summary': _terminal_summary(rows),
            'flash_totals': {'windows': len(flash_windows), 'scored': len(flash_scores), **totals}, 'notes': [
        'A change on the first stable board can contain free reveals. The ledger leaves its attribution unknown.',
        'A post-settlement price oracle is a counterfactual. It does not enter the original decision.',
        'Pulse locations require manual labels before scoring. Missing clips and incomplete windows are unlabelled.',
        'Brightness bands are per frame, row and column. The two values are the interior and edge 85th percentiles.',
        'Terminal half-strength calibration is a display-only offline candidate.',
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--cutoff', default='20261210_094830')
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--flash-labels', type=Path, help='Optional JSON array of local manual window annotations')
    args = parser.parse_args()
    labels = json.loads(args.flash_labels.read_text(encoding='utf-8')) if args.flash_labels else ()
    report = evaluate(args.data_dir, args.cutoff, labels)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for row in report['cases']:
        print(row['match'], len(row['clue_ledger']), 'settlements;', len(row['flash_windows']), 'board clips')


if __name__ == '__main__':
    main()
