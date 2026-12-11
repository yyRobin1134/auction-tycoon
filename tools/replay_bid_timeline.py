"""Replay observed final-auction snapshots without using settlement to choose bids.

The market tape, recorded caps, balance, and timer are held fixed. A rival
quote only takes the lead if it exceeds a simulated bid already in place.
Rivals can react differently to changed bids, and the archive may omit frames.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auction_tycoon.strategy import ENTRY_FEE, STARTING_BID, final_bid_window, next_bid_price
from tools.data_paths import default_data_dir, reconciled_settlements

Policy = Literal['immediate', 'wait', 'stop']
POLICIES: tuple[Policy, ...] = ('immediate', 'wait', 'stop')


def nonnegative(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class Observation:
    sequence: int
    at: str | None
    seconds: int | None
    highest: int | None
    leader_is_self: bool | None
    own_offer: int | None
    remaining: int | None
    own_clicks_before: int | None
    rival_highest_seen: int | None
    starting: int | None
    uses_default_starting: bool
    cap: int | None
    spend: int | None
    balance: int | None
    confirmation_window: bool | None
    readiness: dict[int, bool]
    recorded_reason: str | None
    board_cells: int | None
    board_p10: int | None

    @property
    def quote_readable(self) -> bool:
        return self.highest == 0 or (self.highest is not None and type(self.leader_is_self) is bool)


@dataclass(frozen=True)
class Decision:
    sequence: int
    at: str | None
    seconds: int | None
    observed_remaining: int | None
    remaining: int | None
    rival_quote: int | None
    next_quote: int | None
    cap: int | None
    action: str
    reason: str
    confirmation_window: bool | None
    confirmation_readiness: bool | None
    recorded_reason: str | None
    uses_default_starting: bool
    board_cells: int | None
    board_p10: int | None


@dataclass(frozen=True)
class Replay:
    decisions: tuple[Decision, ...]
    bids: tuple[int, ...]
    rival_quote: int | None
    cost: int | None
    evidence_gaps: tuple[str, ...]
    terminal_observation: Observation | None
    terminal_window_observed: bool
    bid_limit: int


def read_observations(data: dict) -> tuple[Observation, ...]:
    """Preserve recorder append order, including matches that cross midnight."""
    events: dict[int, list[dict]] = {}
    for event in data.get('final_decisions') or []:
        sequence = nonnegative(event.get('snapshot_sequence'))
        if sequence is not None:
            events.setdefault(sequence, []).append(event)
    observations = []
    for index, row in enumerate(data.get('final_snapshots') or (), 1):
        sequence = nonnegative(row.get('sequence'))
        linked = events.get(sequence, []) if sequence is not None else []
        readiness: dict[int, bool] = {}
        for event in linked:
            target = nonnegative(event.get('target'))
            ready = event.get('can_confirm')
            if target is not None and type(ready) is bool:
                readiness[target] = readiness.get(target, False) or ready
        remaining = nonnegative(row.get('remaining'))
        seconds = nonnegative(row.get('seconds'))
        window = row.get('confirmation_window')
        if 'confirmation_window' not in row and seconds is not None:
            window = 1 <= seconds <= final_bid_window(remaining if remaining is not None else 1)
        reason = next((event['reason'] for event in reversed(linked) if event.get('reason')), None)
        observations.append(Observation(
            sequence if sequence is not None else index, row.get('at'), seconds,
            nonnegative(row.get('highest')), row.get('leader_is_self'), nonnegative(row.get('own_offer')),
            remaining, nonnegative(row.get('own_clicks_before')), nonnegative(row.get('rival_highest_seen')),
            nonnegative(row.get('starting', STARTING_BID)), 'starting' not in row,
            nonnegative(row.get('cap')), nonnegative(row.get('spend')), nonnegative(row.get('balance')),
            window if type(window) is bool else None, readiness, reason,
            nonnegative((row.get('valuation') or {}).get('cells')),
            nonnegative((row.get('scenario_summary') or {}).get('p10')),
        ))
    return tuple(observations)


def decide(policy: Policy, row: Observation, price: int | None, cap: int | None,
           remaining: int | None, own_leads: bool, readiness: bool | None) -> tuple[str, str]:
    if policy == 'stop':
        return 'exit', 'stop_policy'
    if row.seconds == 0:
        return 'wait', 'auction_expired'
    if not row.quote_readable:
        return 'wait', 'quote_unreadable'
    if own_leads:
        return 'wait', 'own_bid_leads'
    if price is None:
        return 'wait', 'quote_unreadable'
    if remaining == 0:
        return 'exit', 'no_bids_remaining'
    if cap is not None and price > cap:
        return 'wait', 'next_quote_above_cap'
    if row.balance is not None and price > row.balance:
        return 'wait', 'next_quote_above_balance'
    if cap is None or row.balance is None or remaining is None or row.seconds is None:
        return 'wait', 'missing_decision_input'
    if policy == 'wait' and row.confirmation_window is not True:
        reason = 'confirmation_window_unreadable' if row.confirmation_window is None else 'before_confirmation_window'
        return 'wait', reason
    if readiness is False:
        return 'wait', 'confirmation_unavailable'
    return 'bid', 'within_cap'


def replay(observations: tuple[Observation, ...], policy: Policy, *, bid_limit: int = 0) -> Replay:
    """Keep the counterfactual bid and remaining count separate from recorded own bids."""
    decisions, bids = [], []
    gaps = set()
    terminal = None
    terminal_window = False
    rival = None
    remaining = None
    latest_rival_unresolved = False
    observed_costs = set()
    cost = None
    prior_own_bid = False
    for row in observations:
        seen = row.rival_highest_seen
        if row.highest == 0:
            seen = seen or 0
        elif row.leader_is_self is False and row.highest is not None:
            seen = max(seen or 0, row.highest)
        if seen is not None and (rival is None or seen > rival):
            rival, terminal, terminal_window = seen, None, False
        if row.highest is not None:
            latest_rival_unresolved = row.highest > (rival or 0) and row.leader_is_self is not True
        if row.seconds and row.spend is not None:
            cost = max(ENTRY_FEE, row.spend)
            observed_costs.add(cost)
        if row.seconds and row.quote_readable and rival is not None:
            terminal = row
            terminal_window |= row.confirmation_window is True
        prior_own_bid |= bool(row.own_offer or row.own_clicks_before or (row.highest and row.leader_is_self))
        if remaining is None and not prior_own_bid and row.remaining is not None:
            remaining = row.remaining
        own = bids[-1] if bids else None
        own_leads = own is not None and rival is not None and own >= rival
        price = next_bid_price(rival, row.starting) if row.quote_readable and not own_leads else None
        # The actual policy won't test the button outside its window. A recorded
        # refusal there cannot answer whether the immediate policy could submit.
        ready = row.readiness.get(price) if row.confirmation_window is True else None
        action, reason = decide(policy, row, price, row.cap, remaining, own_leads, ready)
        decisions.append(Decision(
            sequence=row.sequence, at=row.at, seconds=row.seconds, observed_remaining=row.remaining,
            remaining=remaining, rival_quote=rival, next_quote=price, cap=row.cap, action=action, reason=reason,
            confirmation_window=row.confirmation_window, confirmation_readiness=ready, recorded_reason=row.recorded_reason,
            uses_default_starting=row.uses_default_starting and rival == 0,
            board_cells=row.board_cells, board_p10=row.board_p10,
        ))
        if action == 'bid':
            bids.append(price)
            remaining -= 1
            if ready is None:
                gaps.add('confirmation_readiness_unverified')
    if not observations:
        gaps.add('missing_final_snapshots')
    if rival is None or latest_rival_unresolved:
        gaps.add('missing_terminal_market_quote')
    if cost is None:
        gaps.add('missing_active_spend')
    elif len(observed_costs) != 1:
        gaps.add('ambiguous_active_spend')
    if policy != 'stop' and (terminal is None or not terminal.at):
        gaps.add('missing_timed_terminal_quote')
    if policy != 'stop' and not terminal_window:
        gaps.add('missing_terminal_confirmation_window')
    if policy != 'stop' and terminal is not None:
        final = next(decision for decision in reversed(decisions) if decision.sequence == terminal.sequence)
        if final.reason in (
            'quote_unreadable', 'missing_decision_input', 'confirmation_window_unreadable', 'confirmation_unavailable',
        ):
            gaps.add('missing_terminal_decision_input')
    if any(decision.reason == 'missing_decision_input' for decision in decisions):
        gaps.add('missing_observed_decision_input')
    return Replay(tuple(decisions), tuple(bids), rival, cost, tuple(sorted(gaps)), terminal, terminal_window, bid_limit)


def terminal_quote(result: Replay) -> dict | None:
    row = result.terminal_observation
    if row is None:
        return None
    price = next_bid_price(result.rival_quote, row.starting)
    above_cap = price is not None and row.cap is not None and price > row.cap
    return {
        'at': row.at, 'seconds': row.seconds, 'rival_quote': result.rival_quote,
        'next_quote': price, 'recorded_cap': row.cap,
        'reason': 'next_quote_above_cap' if above_cap else None,
        'terminal_confirmation_window_observed': result.terminal_window_observed,
    }


def score(result: Replay, actual: int) -> dict | None:
    """Score the outcome conditional on the recorded rival tape ending where it did."""
    if any(gap in result.evidence_gaps for gap in (
        'missing_terminal_market_quote', 'missing_active_spend', 'ambiguous_active_spend',
    )):
        return None
    rival, cost, bids = result.rival_quote, result.cost, result.bids
    won = bool(bids and bids[-1] >= rival)
    compensation = max(0, (rival + ENTRY_FEE - actual) // 4) if rival else 0
    net = actual - bids[-1] - cost if won else compensation - cost
    row = result.terminal_observation
    price = next_bid_price(rival, row.starting) if row else None
    profit_space = actual - cost - price if price is not None else None
    profitable = profit_space is not None and profit_space > 0
    feasible = bool(profitable and row.remaining and row.balance is not None and price <= row.balance
                    and (result.bid_limit == 0 or price <= result.bid_limit))
    return {
        'net': net, 'won': won, 'losing_win': won and net < 0,
        'above_break_even': any(bid > actual - cost for bid in bids),
        'terminal_next_quote_profit_space': profit_space,
        'missed_profitable_quote': not won and profitable,
        'missed_profitable_quote_with_observed_count_and_balance': not won and feasible,
        'missed_profitable_quote_with_observed_window': not won and feasible and result.terminal_window_observed,
    }


def accumulate(rows: list[dict]) -> dict:
    metrics = ('net', 'won', 'losing_win', 'above_break_even', 'missed_profitable_quote',
               'missed_profitable_quote_with_observed_count_and_balance',
               'missed_profitable_quote_with_observed_window')
    return {'scored': len(rows), **{key: sum(row[key] for row in rows) if rows else None for key in metrics}}


def evaluate(data_dir: Path, match_id: str | None = None, *, details: bool = False) -> dict:
    settlements, counts = reconciled_settlements(data_dir)
    if settlements is None:
        raise FileNotFoundError(data_dir / 'settlements' / 'dataset.jsonl')
    if match_id is not None and match_id not in settlements:
        raise ValueError(f'No reconciled rich-tier settlement found for {match_id}')
    ids = (match_id,) if match_id else tuple(sorted(settlements))
    cases = {}
    actual_results = {}
    skipped: Counter[str] = Counter()
    for stamp in ids:
        path = data_dir / 'matches' / f'{stamp}.json'
        if not path.is_file():
            skipped['missing_match_file'] += 1
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        actual = settlements[stamp]['blind_box_value']
        settlement = data.get('settlement') or {}
        if settlement.get('blind_box_value') != actual or not settlement.get('ready'):
            skipped['settlement_mismatch_or_not_ready'] += 1
            continue
        observations = read_observations(data)
        bid_limit = nonnegative((data.get('limits') or {}).get('bid_limit')) or 0
        cases[stamp] = {policy: replay(observations, policy, bid_limit=bid_limit) for policy in POLICIES}
        if type(settlement.get('own_pnl')) is int:
            actual_results[stamp] = {'net': settlement['own_pnl'], 'won': settlement.get('outcome') == 'won'}
    scored = {stamp: {policy: score(result, settlements[stamp]['blind_box_value'])
                      for policy, result in policies.items()} for stamp, policies in cases.items()}
    common_scored = [stamp for stamp, scores in scored.items() if all(value is not None for value in scores.values())]
    summary = {
        'assumptions': {
            'policies': 'Immediate and wait use the same contemporaneous recorded caps and current next-quote rule. '
                        'Caps are reused from contemporaneous board estimates. Wait bids inside an observed '
                        'confirmation window. Stop makes no bids.',
            'starting_price': 'When a legacy snapshot omits starting price, the replay uses the standard 600,000.',
            'replay': 'Opponent quotes and timers are held fixed through the last recorded quote. A rival must '
                      'exceed a prior simulated bid to lead. Rivals may react differently in an actual auction.',
            'quote_tape_only': 'Sensitivity calculation uses captured states only and assumes selected bids '
                               'succeed, including when confirmation controls were unobserved. '
                               'Missing windows are never filled in.',
            'evidence_supported': 'Excludes matches with unresolved input, timing or confirmation evidence. '
                                  'Even supported scores depend on the fixed rival tape.',
            'fees': 'Score uses observed active-phase spend (at least the entry fee) and estimates loss '
                    'compensation from the last observed rival bid plus entry fee.',
            'missed_quote': 'A real settlement value above fees plus the next quote after the recorded rival '
                            'price gives hindsight profit space. That does not prove execution or a rival stop.',
        },
        'settlements': counts, 'selected': len(ids), 'matches_loaded': len(cases), 'skipped': dict(skipped),
        'matches_with_any_observed_confirmation_window': sum(
            any(decision.confirmation_window is True for decision in policies['stop'].decisions)
            for policies in cases.values()
        ),
        'matches_with_terminal_observed_confirmation_window': sum(
            policies['stop'].terminal_window_observed for policies in cases.values()
        ),
        'all_policy_quote_tape_sample': len(common_scored), 'policies': {},
    }
    for policy in POLICIES:
        support = [stamp for stamp in common_scored if not cases[stamp][policy].evidence_gaps]
        gaps = Counter(gap for policies in cases.values() for gap in policies[policy].evidence_gaps)
        summary['policies'][policy] = {
            'evidence_supported': accumulate([scored[stamp][policy] for stamp in support]),
            'undetermined_matches_loaded': len(cases) - len(support),
            'quote_tape_only': accumulate([scored[stamp][policy] for stamp in common_scored]),
            'evidence_gaps': dict(sorted(gaps.items())),
        }
    actual_common = [stamp for stamp in common_scored if stamp in actual_results]
    summary['actual_on_quote_tape_sample'] = {
        'scored': len(actual_common),
        'net': sum(actual_results[stamp]['net'] for stamp in actual_common) if actual_common else None,
        'won': sum(actual_results[stamp]['won'] for stamp in actual_common) if actual_common else None,
        'losing_win': sum(actual_results[stamp]['won'] and actual_results[stamp]['net'] < 0
                          for stamp in actual_common) if actual_common else None,
        'missed_profitable_quote': sum(not actual_results[stamp]['won'] and
                                       scored[stamp]['stop']['missed_profitable_quote']
                                       for stamp in actual_common) if actual_common else None,
    }
    if details or match_id:
        summary['matches'] = {
            stamp: {
                'actual_value_for_scoring': settlements[stamp]['blind_box_value'],
                'actual_result': actual_results.get(stamp),
                'terminal_quote': terminal_quote(policies['stop']),
                'policies': {
                    policy: {
                        'evidence_gaps': result.evidence_gaps, 'bids': result.bids,
                        'conditional_score': scored[stamp][policy],
                        'decisions': [asdict(row) for row in result.decisions],
                    }
                    for policy, result in policies.items()
                },
            }
            for stamp, policies in cases.items()
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--match', help='Run only the specified reconciled local match ID.')
    parser.add_argument('--details', action='store_true', help='Include each match and decision.')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_dir, args.match, details=args.details), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
