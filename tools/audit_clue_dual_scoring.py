"""Replay numerical clue candidates on local purchase-time boards and reconciliation totals."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.facts import COMPLEMENT, Fact, clue_scope, clue_title_key, match_highest_item_cells, question_metric
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import Clue, clue_rejection
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.data_paths import default_data_dir, reconciled_settlements
from tools.evaluate_round_forecasts import _trusted_total


def _settlement_answer(items, scope, metric):
    axis, group = scope
    if axis == 'grade':
        items = [item for item in items if item['grade'] == group]
    elif axis == 'category':
        items = [item for item in items if item['category'] == group]
    elif axis == 'size':
        items = [item for item in items if item['width'] * item['height'] == int(group)]
    if metric == 'count':
        return len(items)
    cells = sum(item['width'] * item['height'] for item in items)
    if metric == 'cells':
        return cells
    total = sum(item['price'] for item in items)
    if metric == 'total':
        return total
    denominator = len(items) if metric == 'per_item' else cells
    return round(total / denominator) if denominator else None


def _summarize(rows):
    scored = [row for row in rows if row['valuation_error_reduction'] is not None]
    return {
        'candidates': len(rows),
        'settlement_oracle_improved': sum(row['realized_oracle_gain'] > 0 for row in rows),
        'settlement_oracle_tied': sum(row['realized_oracle_gain'] == 0 for row in rows),
        'settlement_oracle_worsened': sum(row['realized_oracle_gain'] < 0 for row in rows),
        'scored': len(scored),
        'mean_predicted_gain': round(mean(row['valuation_error_reduction'] for row in scored)) if scored else None,
        'mean_oracle_gain_on_scored': round(mean(row['realized_oracle_gain'] for row in scored)) if scored else None,
        'mean_absolute_gain_error': round(mean(abs(row['valuation_error_reduction'] - row['realized_oracle_gain'])
                                               for row in scored)) if scored else None,
        'scored_predicted_improvement': sum(row['valuation_error_reduction'] > 0 for row in scored),
        'scored_predicted_improvement_correct': sum(row['valuation_error_reduction'] > 0
                                                   and row['realized_oracle_gain'] > 0 for row in scored),
    }


def _ranking_comparison(rows):
    events = defaultdict(list)
    for row in rows:
        if row['valuation_error_reduction'] is not None and row['net_value'] is not None:
            events[row['match'], row['event']].append(row)
    counts = Counter(comparable_pairs=0, pairs_both_executable=0)
    scores = ('net_value', 'valuation_error_reduction')
    for score in scores:
        counts.update({f'{score}_{outcome}': 0 for outcome in ('correct', 'tie', 'wrong')})
    for candidates in events.values():
        for left, right in combinations(candidates, 2):
            actual = left['realized_oracle_gain'] - right['realized_oracle_gain']
            if not actual:
                continue
            counts['comparable_pairs'] += 1
            if left['can_buy_now'] and right['can_buy_now']:
                counts['pairs_both_executable'] += 1
            for score in scores:
                delta = left[score] - right[score]
                counts[f'{score}_correct' if delta * actual > 0 else
                       f'{score}_tie' if not delta else f'{score}_wrong'] += 1
    return dict(counts)


def evaluate(data_dir, cutoff, through):
    settlements, counts = reconciled_settlements(data_dir)
    if settlements is None:
        raise ValueError('Local reconciled settlement index is missing')
    catalog = load_catalog()
    rows, limit_replays, matches = [], [], []
    skipped = Counter()
    for stamp, settlement in sorted(settlements.items()):
        if not cutoff < stamp <= through:
            continue
        path = data_dir / 'matches' / f'{stamp}.json'
        if not path.is_file():
            skipped['missing_match_file'] += 1
            continue
        match = json.loads(path.read_text(encoding='utf-8'))
        if (actual := _trusted_total(match, settlement)) is None:
            skipped['untrusted_match_total'] += 1
            continue
        matches.append(stamp)
        limits = match['limits']
        seen = set()
        for event_index, event in enumerate(match['clue_events'], 1):
            if not (state := event.get('decision_state')):
                skipped['event_missing_purchase_state'] += 1
                continue
            event_number = event.get('sequence', event_index)
            board, facts = _parse_board(state['board']), _parse_facts(state['facts'])
            facts_by_scope = {(fact.scope, fact.group, fact.metric) for fact in facts}
            cards = tuple(Clue(raw['slot'], raw['text'], raw['price'], (0, 0), raw['highest'])
                          for raw in event['cards'] if raw['price'] is not None)
            eligible = tuple(card for card in cards if card.slot in state['eligible_slots'])
            probes, execution_check = [], []
            for card in eligible:
                line = clue_title_key(card.text)
                if stamp == '20261211_220120' and event['selected_slot'] == card.slot and match_highest_item_cells(line):
                    execution_check.append(card)
                if '随机' in line or not (scope := clue_scope(line)) or not (metric := question_metric(line)):
                    continue
                key = event['round_no'], event['phase'], *scope, metric
                if key in seen or (*scope, metric) in facts_by_scope:
                    continue
                seen.add(key)
                answer = _settlement_answer(settlement['items'], scope, metric)
                if answer is None:
                    skipped['empty_scope_average'] += 1
                    continue
                probes.append((card, scope, metric, answer))
            if not probes and not execution_check:
                continue
            dist = simulate_board_scenarios(board, facts, catalog)
            before = summarize_distribution(dist)
            plan = select_clue_plan(cards, eligible, dist.cells, board, facts, before, dist, catalog,
                                    state['remaining'], limits['clue_budget'], state['tracked_slot'], state['reserved'],
                                    state['decision_cost'], round_no=event['round_no'], phase=event['phase'],
                                    revealed_hv_fields=frozenset(state['revealed_hv_fields']), profit_floor=limits['profit'],
                                    bid_ceiling=state['bid_ceiling'], bid_balance=state['bid_balance'])
            pricing = {row['slot']: row for row in plan.legacy_ranking}
            for card in execution_check:
                paid = [row['charged'] for row in match['clue_settlements']
                        if row['title'] == card.text and row['round_no'] == event['round_no']
                        and row.get('outcome') in ('won', 'bought')]
                limit_replays.append({'match': stamp, 'event': event_number, 'charged': paid,
                                      'replay_selected': plan.chosen == card, 'pricing': pricing[card.slot],
                                      'replay_reason': plan.assessments[card.text][1]})
            for card, scope, metric, answer in probes:
                if pricing[card.slot]['priority'] == 0:
                    skipped['redundant_from_visible_board'] += 1
                    continue
                informed = simulate_board_scenarios(board, (*facts, Fact(*scope, metric, answer)), catalog)
                after = summarize_distribution(informed)
                if before.prediction is None or after.prediction is None:
                    skipped['value_unavailable'] += 1
                    continue
                result = plan.voi_evals.get(card.slot)
                can_buy = (card.price <= pricing[card.slot]['execution_limit'] and clue_rejection(
                    card, plan.priorities[card.text], plan.price_limits.get(card.text), state['remaining'],
                    limits['clue_budget'], state['tracked_slot'], state['reserved'],
                ) is None)
                rows.append({
                    'match': stamp, 'event': event_number, 'round': event['round_no'], 'phase': event['phase'],
                    'slot': card.slot, 'title': card.text, 'price': card.price, 'scope': scope, 'metric': metric,
                    'answer_source': 'settlement_oracle', 'answer': answer,
                    'explicit_denominator': (*scope, COMPLEMENT.get(metric)) in facts_by_scope,
                    'valuation_error_reduction': result.valuation_error_reduction if result else None,
                    'voi': result.voi if result else None, 'net_value': result.net_value if result else None,
                    'actual': actual, 'before': before.prediction, 'after': after.prediction,
                    'realized_oracle_gain': abs(before.prediction - actual) - abs(after.prediction - actual),
                    'can_buy_now': can_buy,
                })
    by_metric = {metric: _summarize([row for row in rows if row['metric'] == metric])
                 for metric in sorted({row['metric'] for row in rows})}
    averages = [row for row in rows if row['metric'] in ('per_item', 'per_cell')]
    return {
        'cutoff_exclusive': cutoff, 'through_inclusive': through, 'matches': matches, 'settlement_index': counts,
        'overall': _summarize(rows), 'by_metric': by_metric,
        'average_with_explicit_denominator': _summarize([row for row in averages if row['explicit_denominator']]),
        'average_without_explicit_denominator': _summarize([row for row in averages if not row['explicit_denominator']]),
        'within_event_ranking': _ranking_comparison(rows), 'skipped': dict(skipped),
        'execution_ceiling_replay': limit_replays, 'candidates': rows,
        'notes': [
            'Candidate scores use recorded predecision boards and facts. The first eligible deterministic candidate is kept per match, round, phase, scope and metric.',
            'Settlement-derived answers are simulated facts. Error changes measure the estimator after injecting one answer and cannot establish an unpurchased card’s causal effect or profit.',
            'The shadow ranking comparison is among same-event numerical candidates with both scores and distinct realized oracle gains.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--cutoff', default='20261210_094830')
    parser.add_argument('--through', default='20261211_225131')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.cutoff, args.through)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'matches': len(report['matches']), **report['overall'], **report['within_event_ranking']}))


if __name__ == '__main__':
    main()
