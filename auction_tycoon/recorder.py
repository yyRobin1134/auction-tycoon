from dataclasses import asdict
from datetime import datetime
import base64
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .board import BoardItem
from .clue_model import annotate
from .clue_frames import ClueFrameTrace, board_crop
from .fact_precision import average_precision
from .facts import Fact
from .hud import HudSnapshot
from .terminal_shadow import shadow_prediction
from .synthetic_shadow import shadow as synthetic_shadow
from .spatial_price import packed_trial, shadow as spatial_shadow
from .early_shadow import record_trial
from .hidden_tail import trial as hidden_tail_trial
from .tier_completion import final_trial
from .board_balance import offered_z
from .record_version import version_fields
from .screen import ClueCard, View
from .settlement import SettlementSummary
from .strategy import MAX_FINAL_BIDS, Limits, final_bid_window
from .valuation import BoardValue, ScenarioDistribution, summarize_scenario_distribution


def last_active_trial(history, entry):
    if (entry.get('seconds') or 0) > 0:
        return entry if (entry.get('terminal_shadow') or {}).get('aa63') else None
    return next((old for old in reversed(history)
                 if (old.get('seconds') or 0) > 0
                 and (old.get('terminal_shadow') or {}).get('aa63')), None)


class MatchRecorder:
    """自动记录单局拍卖的线索选择、扣费退款、盘面估价、终拍报价与结算结果。"""

    def __init__(self, limits: Limits, *, asset_revisions: dict | None = None) -> None:
        self.began_at = datetime.now()
        self.stamp = self.began_at.strftime('%Y%m%d_%H%M%S')
        self.limits = asdict(limits)
        self.asset_revisions = dict(asset_revisions or {})
        self.rounds_reached: set[int] = set()
        self.round_snapshots: list[dict] = []
        self._primary_rounds: set[int] = set()
        self._decision_context: tuple | None = None
        self._decision_sequence = 0
        self.hud_origins: list[dict] = []
        self._hud_input: tuple | None = None
        self._round_input = None
        self._round_facts: tuple[Fact, ...] = ()
        self._last_action_states: dict = {}
        self.clue_events: list[dict] = []
        self.clue_settlements: list[dict] = []
        self.clue_actions: list[dict] = []
        self.clue_frames = ClueFrameTrace()
        self.final_snapshots: list[dict] = []
        self._terminal_tiles: dict[int, np.ndarray] = {}
        self.final_decisions: list[dict] = []
        self._own_final_clicks = 0
        self.our_bids: list[dict] = []
        self.rival_bids: list[dict] = []
        self.early_final = False
        self.fact_anomalies: list[dict] = []
        self.fact_raw_tokens: dict[str, dict[str, list[str]]] = {}
        self.fact_display_precision: dict[str, dict[str, list[dict]]] = {}
        self.valuation_history: list[dict] = []
        self.highest_bindings: list[dict] = []
        self.snipe_events: list[dict] = []
        self.snipe_checks: list[dict] = []
        self.settlement: dict | None = None
        self._last_clue_signature: tuple | None = None
        self._last_final_signature: tuple | None = None
        self._scenario_source: ScenarioDistribution | None = None
        self._scenario_rival: int | None = None
        self._scenario_summary: dict | None = None
        self._last_rival_highest: int | None = None
        self._last_val_sig: tuple | None = None
        self._seen_anomaly_keys: set[tuple] = set()
        self._written = False

    def record_fact_raw(self, group: tuple[str, str, str], value: int, raw_token: str, grouped: bool,
                        *, source_text: str = '', screen_sequence: int | None = None) -> None:
        key = '|'.join(group)
        bucket = self.fact_raw_tokens.setdefault(key, {})
        label = f'{raw_token}({"grouped" if grouped else "bare"})' if raw_token else str(value)
        tokens = bucket.setdefault(str(value), [])
        if label not in tokens and len(tokens) < 6:
            tokens.append(label)
        if group[2] not in ('per_item', 'per_cell') or not raw_token:
            return
        metadata = self.fact_display_precision.setdefault(key, {}).setdefault(str(value), [])
        prior = next((row for row in metadata if (row['raw_token'], row['source_text']) == (raw_token, source_text)), None)
        if prior is not None:
            if screen_sequence != prior['last_screen_sequence']:
                prior['last_screen_sequence'] = screen_sequence
                prior['observations'] += 1
        elif len(metadata) < 6 and (precision := average_precision(raw_token)) is not None:
            metadata.append({'raw_token': raw_token, 'source_text': source_text, **precision.as_record(),
                             'first_screen_sequence': screen_sequence, 'last_screen_sequence': screen_sequence,
                             'observations': 1})

    def record_fact_anomaly(self, kind: str, fact: Fact, raw_text: str, detail: str) -> None:
        sig = (kind, fact.scope, fact.group, fact.metric, fact.value, raw_text, detail)
        if sig in self._seen_anomaly_keys:
            return
        self._seen_anomaly_keys.add(sig)
        self.fact_anomalies.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'kind': kind,
            'scope': fact.scope,
            'group': fact.group,
            'metric': fact.metric,
            'value': fact.value,
            'raw': raw_text,
            'detail': detail,
        })

    def record_highest_binding(
        self, kind: str, row: int, col: int, width: int | None, height: int | None,
        cells: int | None, qualities: str, ceiling: int | None,
    ) -> None:
        self.highest_bindings.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'kind': kind,
            'row': row,
            'col': col,
            'width': width,
            'height': height,
            'cells': cells,
            'qualities': qualities,
            'ceiling': ceiling,
        })

    def record_valuation_snapshot(
        self, phase: str, round_no: int | None, board_value: BoardValue | None, known_facts: tuple[Fact, ...],
        trigger: str = '', *, exact_priced: int | None = None, display_prediction: int | None = None,
        hud: HudSnapshot | None = None, rival_signal_used: bool = False,
    ) -> None:
        if board_value is None:
            return
        shown = _shown_valuation(hud, display_prediction, rival_signal_used)
        sig = (
            phase, round_no, board_value.items, board_value.cells, board_value.priced,
            exact_priced, board_value.prediction, shown, board_value.bid_value, len(known_facts),
        )
        if sig == self._last_val_sig:
            return
        self._last_val_sig = sig
        summary = _valuation_summary(board_value, known_facts, exact_priced=exact_priced,
                                     display_prediction=shown['prediction']) or {}
        self.valuation_history.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'phase': phase,
            'round_no': round_no,
            'trigger': trigger,
            'hud_origin_sequence': len(self.hud_origins) or None,
            'hud': shown,
            **summary,
        })

    def record_hud_origin(
        self, view: View, board: tuple[BoardItem, ...], facts: tuple[Fact, ...], hud: HudSnapshot, *,
        rival_signal_used: bool, rival_highest: int | None,
    ) -> None:
        shown = _shown_valuation(hud, None, rival_signal_used)
        quote = (view.highest, view.own_offer, view.leader_is_self, rival_highest)
        actions = {row['id']: row['status'] for row in self.clue_actions}
        events = (len(self.clue_actions), len(self.clue_settlements), len(self.snipe_events),
                  self._own_final_clicks)
        state = (view.round_no, view.phase, board, facts, view.evidence.display_range,
                 quote, events, actions, shown)
        if state == self._hud_input:
            return
        self._hud_input = state
        self.hud_origins.append({
            'sequence': len(self.hud_origins) + 1,
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'phase': view.phase, 'round_no': view.round_no, 'hud': shown,
            'board': [asdict(item) for item in board], 'facts': [asdict(fact) for fact in facts],
            'display_range': view.evidence.display_range,
            'highest': view.highest, 'own_offer': view.own_offer, 'leader_is_self': view.leader_is_self,
            'rival_highest_seen': rival_highest, 'clue_actions_before': events[0],
            'clue_settlements_before': events[1], 'snipe_events_before': events[2], 'own_clicks_before': events[3],
            'clue_action_states': actions,
        })

    def record_round_state(
        self, view: View, board: tuple[BoardItem, ...], facts: tuple[Fact, ...], hud: HudSnapshot, *,
        stable: bool, rival_signal_used: bool = False, scenario_dist: ScenarioDistribution | None = None,
        reuse_hud: bool = False, rival_highest: int | None = None,
    ) -> None:
        round_no = view.round_no
        if round_no is None or round_no < 1 or view.phase not in ('buy', 'public', 'clue', 'final'):
            return
        self.rounds_reached.add(round_no)
        if not stable:
            return
        shown = _shown_valuation(hud, None, rival_signal_used)
        actions = {row['id']: row['status'] for row in self.clue_actions}
        rival_highest = max(rival_highest or 0, self.rival_max_bid() or 0,
                            (view.highest or 0) if view.leader_is_self is False else 0) or None
        origin = len(self.hud_origins) or None
        round_quote = (view.highest, view.own_offer, view.leader_is_self, rival_highest)
        exact_prices = frozenset((item.row, item.col, item.exact_price)
                                 for item in board if item.exact_price is not None)
        # A later action, a disclosed fact, or a different final quote starts another decision.
        context = (round_no, view.phase, frozenset(facts), exact_prices, view.evidence.display_range, actions,
                   len(self.clue_settlements), len(self.snipe_events), self._own_final_clicks,
                   round_quote if view.phase == 'final' else None)
        if context != self._decision_context:
            self._decision_context = context
            self._decision_sequence += 1
        state = (round_no, view.phase, board, facts, view.evidence.display_range,
                 round_quote, view.spend, view.balance, view.remaining, shown, reuse_hud, origin,
                 self._decision_sequence, view.snipe_button is not None, view.snipe_cost)
        if state == self._round_input:
            return
        self._round_input = state
        primary = round_no not in self._primary_rounds
        self._primary_rounds.add(round_no)
        before_bid = (
            self._own_final_clicks == 0 and view.remaining == MAX_FINAL_BIDS
            and view.highest is not None and (view.highest == 0 or view.leader_is_self is False)
            and view.leader_is_self is not True and not (view.own_offer or 0)
        )
        sampled_prices = {}
        if scenario_dist is not None:
            for index, item in enumerate(scenario_dist.sampled):
                sampled_prices[item.row, item.col] = sorted({int(p) for p in scenario_dist.raw_prices[:, index]})
        self.round_snapshots.append({
            'match_id': self.stamp, 'sequence': len(self.round_snapshots) + 1,
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3], 'primary': primary,
            'decision_sequence': self._decision_sequence, 'hud_origin_sequence': origin,
            'before_own_final_bid': before_bid if view.phase == 'final' else None,
            'own_clicks_before': self._own_final_clicks, 'clue_actions_before': len(actions),
            'clue_action_states': actions, 'clue_settlements_before': len(self.clue_settlements),
            'snipe_events_before': len(self.snipe_events),
            'round_no': round_no, 'phase': view.phase, 'seconds': view.seconds,
            'snipe_available': view.snipe_button is not None, 'snipe_cost': view.snipe_cost,
            'highest': view.highest, 'starting': view.starting, 'remaining': view.remaining,
            'own_offer': view.own_offer, 'leader_is_self': view.leader_is_self,
            'rival_highest_seen': rival_highest,
            'spend': view.spend, 'balance': view.balance,
            'display_range': view.evidence.display_range, 'hud': shown, 'hud_reused': reuse_hud,
            'board': [{**asdict(item), 'scenario_candidate_prices': sampled_prices.get((item.row, item.col))}
                      for item in board],
            'facts': [asdict(fact) for fact in facts],
            'facts_added': [asdict(fact) for fact in facts if fact not in self._round_facts],
            'facts_removed': [asdict(fact) for fact in self._round_facts if fact not in facts],
            'clue_action_updates': {key: value for key, value in actions.items()
                                    if self._last_action_states.get(key) != value},
        })
        self._round_facts = facts
        self._last_action_states = actions

    def record_clue_round(
        self,
        view: View,
        reasons: dict[int, str],
        selected_slot: int | None,
        board_value: BoardValue | None,
        known_facts: tuple[Fact, ...],
        extra_rankings: dict[str, object] | None = None,
        *, decision_state: dict | Callable[[], dict] | None = None, context_key: tuple | None = None,
    ) -> int | None:
        if not view.clue_cards:
            return None
        cards_sig = tuple((c.slot, c.text, c.price, c.highest, c.status) for c in view.clue_cards)
        sig = (view.phase, view.round_no, cards_sig, selected_slot, tuple(sorted(reasons.items())), context_key,
               len(self.clue_settlements))
        if sig == self._last_clue_signature:
            return len(self.clue_events)
        self._last_clue_signature = sig
        entry = {
            'sequence': len(self.clue_events) + 1,
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'phase': view.phase,
            'round_no': view.round_no,
            'spend': view.spend,
            'selected_slot': selected_slot,
            'cards': [
                {
                    'slot': c.slot,
                    'text': c.text,
                    'price': c.price,
                    'highest': c.highest,
                    'status': c.status,
                    'reason': reasons.get(c.slot, ''),
                }
                for c in view.clue_cards
            ],
            'valuation': _valuation_summary(board_value, known_facts),
        }
        if view.phase == 'clue':
            annotate(entry['cards'], view.round_no)
        if extra_rankings:
            entry['extra_rankings'] = extra_rankings
        if decision_state is not None:
            state = decision_state() if callable(decision_state) else decision_state
            entry['decision_state'] = state
            if callable(decision_state) and context_key is not None:
                board = state['board']
                observed = max(1, len(board))
                previous = next((row for row in reversed(self.clue_settlements)
                                 if row.get('outcome') == 'won' and row.get('charged') is not None), None)
                entry['selection_context'] = {
                    'visible_items': len(board),
                    'grade_known_share': sum(item['grade'] is not None for item in board) / observed,
                    'category_known_share': sum(item['category'] is not None for item in board) / observed,
                    'exact_price_count': sum(item['exact_price'] is not None for item in board),
                    'previous_confirmed_acquisition': ({key: previous.get(key) for key in
                                                        ('action_id', 'kind', 'round_no', 'title', 'charged')}
                                                       if previous else None),
                    'round_public_observations': [fact for snapshot in self.round_snapshots
                                                  if snapshot['phase'] == 'public' and snapshot['round_no'] == view.round_no
                                                  for fact in snapshot['facts_added']],
                }
        self.clue_events.append(entry)
        return entry['sequence']

    def record_clue_action(self, view: View, slot: int, title: str, offer: int, evaluation: object | None,
                           *, candidate_event_sequence: int | None = None) -> str:
        """Freeze the evaluation at the successful click, not at a later refresh."""
        action_id = f'clue-{len(self.clue_actions) + 1}'
        get = evaluation.get if isinstance(evaluation, dict) else lambda key, default=None: getattr(evaluation, key, default)
        voi = get('voi') if evaluation is not None and get('supported', True) else None
        self.clue_actions.append({
            'id': action_id, 'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'phase': view.phase, 'round_no': view.round_no, 'slot': slot,
            'title': title, 'offer': offer, 'voi': voi, 'status': 'pending',
            'candidate_event_sequence': candidate_event_sequence,
        })
        self.clue_frames.mark(f'{view.phase}_action', action_id=action_id)
        return action_id

    def supersede_clue_action(self, action_id: str | None) -> None:
        """Mark an earlier accepted quote replaced only after a later one is accepted."""
        action = next((row for row in self.clue_actions if row['id'] == action_id), None)
        if action is not None and action['status'] == 'pending':
            action['status'] = 'superseded'

    def reject_clue_action(self, action_id: str | None) -> None:
        action = next((row for row in self.clue_actions if row['id'] == action_id), None)
        if action is not None and action['status'] == 'pending':
            action['status'] = 'rejected'

    def record_clue_settlement(
        self,
        kind: str,
        round_no: int | None,
        title: str | None,
        offer: int,
        charged: int | None,
        released: int | None,
        board_value: BoardValue | None,
        known_facts: tuple[Fact, ...],
        *, action_id: str | None = None, outcome: str | None = None,
    ) -> None:
        if outcome not in (None, 'won', 'lost', 'unknown'):
            raise ValueError('invalid clue settlement outcome')
        row = {
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'kind': kind,
            'round_no': round_no,
            'title': title,
            'offer': offer,
            'charged': charged,
            'released': released,
            'valuation': _valuation_summary(board_value, known_facts),
        }
        if action_id is not None:
            row['action_id'] = action_id
        if outcome is not None:
            row['outcome'] = outcome
        self.clue_settlements.append(row)
        if outcome == 'won':
            self.clue_frames.mark(f'{kind}_settlement', action_id=action_id,
                                  settlement_index=len(self.clue_settlements))
        action = next((item for item in self.clue_actions if item['id'] == action_id), None)
        if action is not None:
            action.update(status=outcome or 'unknown', charged=charged, released=released)

    def record_final_state(
        self,
        view: View,
        cap: int | None,
        basis: int | None,
        spend: int | None,
        board_value: BoardValue | None,
        board: tuple[BoardItem, ...],
        known_facts: tuple[Fact, ...],
        scenario_dist: ScenarioDistribution | None = None,
        *,
        round_no: int | None = None,
        hud: HudSnapshot | None = None,
        rival_signal_used: bool = False,
        screen_sequence: int | None = None,
        board_source_sequence: int | None = None,
        observed_outlines: tuple[tuple[tuple[int, int], ...], ...] | None = None,
    ) -> None:
        effective_round = view.round_no if view.round_no is not None else round_no
        if effective_round is not None and effective_round < 4:
            self.early_final = True
        if view.highest and view.leader_is_self is False and view.highest > (self._last_rival_highest or 0):
            self._last_rival_highest = view.highest
            self.rival_bids.append({
                'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
                'seconds': view.seconds,
                'amount': view.highest,
            })
        rival_max = self.rival_max_bid()
        est = view.evidence.estimate()
        shown = _shown_valuation(hud, est[1] if est is not None else None, rival_signal_used)
        origin = len(self.hud_origins) or None
        sig = (effective_round, view.highest, view.leader_is_self, view.own_offer, view.remaining,
               view.seconds, view.starting, view.draft, view.confirm is not None, cap, basis, spend, view.balance,
               board_value.prediction if board_value else None, rival_max, shown, origin, self._own_final_clicks,
               board_source_sequence, est, getattr(hud, 'candidate_prediction', None),
               tuple(known_facts), board, view.add is not None)
        if sig == self._last_final_signature:
            return
        self._last_final_signature = sig
        if scenario_dist is not self._scenario_source or rival_max != self._scenario_rival:
            self._scenario_summary = summarize_scenario_distribution(scenario_dist, rival_max)
            self._scenario_source = scenario_dist
            self._scenario_rival = rival_max
        exact_cnt = sum(item.exact_price is not None for item in board)
        entry = {
            'sequence': len(self.final_snapshots) + 1,
            'screen_sequence': screen_sequence,
            'board_source_sequence': board_source_sequence,
            'observed_outlines': observed_outlines,
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'round_no': effective_round,
            'early_final': self.early_final,
            'seconds': view.seconds,
            'starting': view.starting,
            'draft': view.draft,
            'confirm_visible': view.confirm is not None,
            'confirmation_window': 1 <= view.seconds <= final_bid_window(MAX_FINAL_BIDS)
                                   if view.seconds is not None else None,
            'hud_origin_sequence': origin,
            'own_clicks_before': self._own_final_clicks,
            'highest': view.highest,
            'leader_is_self': view.leader_is_self,
            'own_offer': view.own_offer,
            'remaining': view.remaining,
            'spend': spend,
            'balance': view.balance,
            'cap': cap,
            'risk_prediction': est[1] if est else None,
            'basis': basis,
            'display_range': list(view.evidence.display_range) if view.evidence.display_range else None,
            'valuation': _valuation_summary(board_value, known_facts, exact_priced=exact_cnt,
                                            display_prediction=shown['prediction']),
            'hud': shown,
            'scenario_summary': self._scenario_summary,
            'rival_highest_seen': rival_max,
            'board': [asdict(item) for item in board],
            'facts': [asdict(fact) for fact in known_facts],
        }
        entry['z_card_offered'] = offered_z(self.clue_events, effective_round or 0)
        entry['terminal_shadow'] = shadow_prediction(entry) if view.evidence.whole_total is None else None
        if entry['terminal_shadow'] and getattr(hud, 'evidence_level', ''):
            entry['terminal_shadow']['aa57'] = hud.candidate_prediction or shown['prediction']
            entry['terminal_shadow']['evidence_level'] = hud.evidence_level
            entry['terminal_shadow'].update(synthetic_shadow(
                entry['board'], entry['facts'], entry['terminal_shadow']['aa57']))
            entry['terminal_shadow'].update(spatial_shadow(
                entry['board'], entry['facts'], entry['terminal_shadow']['aa57'], rival_max,
                self.fact_display_precision, screen_sequence))
            entry['terminal_shadow'].update(record_trial(entry))
            price = packed_trial(entry, self.fact_display_precision)
            if price:
                entry['terminal_shadow']['aa63'] = price
                entry['terminal_shadow'].update(hidden_tail_trial(entry))
            # Keep the raw estimate for diagnostics, even on sold-overlay frames.
            source = last_active_trial(self.final_snapshots, entry)
            if source:
                entry['terminal_shadow']['aa63_active'] = source['terminal_shadow']['aa63']
                if 'aa68' in source['terminal_shadow']:
                    entry['terminal_shadow']['aa68_active'] = source['terminal_shadow']['aa68']
                entry['terminal_shadow']['aa63_source_sequence'] = source['sequence']
        self.final_snapshots.append(entry)

    def record_terminal_board_crop(self, screenshot: np.ndarray, source: int) -> None:
        """Retain the first and latest independently read terminal board, for local blind review."""
        crop = board_crop(screenshot)
        if crop is None or source in self._terminal_tiles:
            return
        if len(self._terminal_tiles) == 2:
            self._terminal_tiles.popitem()
        self._terminal_tiles[source] = crop.copy()

    def _terminal_board_images(self) -> list[dict]:
        images = []
        for source, crop in self._terminal_tiles.items():
            ok, data = cv2.imencode('.png', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            if ok:
                images.append({'board_source_sequence': source, 'png': base64.b64encode(data).decode('ascii')})
        return images

    def record_final_decision(
        self, reason: str, target: int | None, *, can_confirm: bool = False, submitted: bool = False,
    ) -> None:
        if not self.final_snapshots:
            return
        entry = {'snapshot_sequence': self.final_snapshots[-1]['sequence'], 'reason': reason,
                 'target': target, 'can_confirm': can_confirm, 'submitted': submitted}
        last = self.final_decisions[-1] if self.final_decisions else {}
        if submitted:
            self._own_final_clicks += 1
        if submitted or any(last.get(key) != value for key, value in entry.items()):
            self.final_decisions.append({**entry, 'at': datetime.now().strftime('%H:%M:%S.%f')[:-3]})

    def check_snipe(self, view, reason, **signals):
        """Record gate changes without counting a check as an attempted action."""
        row = dict(round_no=view.round_no, phase=view.phase, reason=reason,
                   button=view.snipe_button is not None, cost=view.snipe_cost,
                   spend=view.spend, **signals)
        if self.snipe_checks and self.snipe_checks[-1]['signals'] == row:
            return
        if len(self.snipe_checks) >= 96:
            self.snipe_checks.pop(0)
        self.snipe_checks.append(dict(seconds=view.seconds, signals=row,
                                      round_snapshots_before=len(self.round_snapshots)))

    def record_snipe(self, action: str, round_no: int | None, cost: int | None, cap: int | None) -> None:
        self.snipe_events.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'action': action, 'round_no': round_no, 'cost': cost, 'cap': cap,
        })

    def record_bid_attempt(self, amount: int, accepted: bool | None) -> None:
        self.our_bids.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'amount': amount,
            'accepted': accepted,
        })

    def record_settlement(self, summary: SettlementSummary) -> None:
        self.settlement = {
            **version_fields(),
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'outcome': summary.outcome,
            'blind_box_value': summary.blind_box_value,
            'winner_spend': summary.winner_spend,
            'winner_profit': summary.winner_profit,
            'own_pnl': summary.own_pnl,
            'rival_pnls': list(summary.rival_pnls),
            'total_cells': summary.total_cells,
            'grade_counts': dict(summary.grade_counts),
            'ready': summary.ready,
            'reconciled': getattr(summary, 'reconciled', True),
            'residual': getattr(summary, 'residual', 0),
        }

    def rival_max_bid(self) -> int | None:
        return max((row['amount'] for row in self.rival_bids), default=None)

    def _build_payload(self) -> dict:
        rival_max = self.rival_max_bid()
        actual = self.settlement.get('blind_box_value') if self.settlement else None
        rival_trace = []
        prev_amt = None
        for row in self.rival_bids:
            amt = row['amount']
            rival_trace.append({
                **row,
                'jump': (amt - prev_amt) if prev_amt is not None else amt,
            })
            prev_amt = amt
        has_large_jump = any((row.get('jump') or 0) >= 1_000_000 for row in rival_trace[1:])
        rival_summary = {
            'bid_count': len(rival_trace),
            'first_bid': rival_trace[0]['amount'] if rival_trace else None,
            'max_bid': rival_max,
            'early_final': self.early_final,
            'has_large_jump': has_large_jump,
            'ratio_to_value': round(rival_max / actual, 4) if (rival_max and actual) else None,
        }
        return {
            'match_id': self.stamp,
            'match_format_version': 5,
            **version_fields(),
            'asset_revisions': self.asset_revisions,
            'rounds_reached': sorted(self.rounds_reached),
            'round_snapshots': self.round_snapshots,
            'hud_origins': self.hud_origins,
            'began_at': self.began_at.isoformat(timespec='seconds'),
            'ended_at': datetime.now().isoformat(timespec='seconds'),
            'limits': self.limits,
            'clue_events': self.clue_events,
            'clue_settlements': self.clue_settlements,
            'clue_actions': self.clue_actions,
            'clue_frame_windows': self.clue_frames.windows,
            'valuation_history': self.valuation_history,
            'highest_bindings': self.highest_bindings,
            'snipe_events': self.snipe_events,
            'snipe_checks': self.snipe_checks,
            'fact_anomalies': self.fact_anomalies,
            'fact_raw_tokens': self.fact_raw_tokens,
            'fact_display_precision': self.fact_display_precision,
            'final_snapshots': self.final_snapshots,
            'terminal_board_images': self._terminal_board_images(),
            'final_decisions': self.final_decisions,
            'our_bids': self.our_bids,
            'rival_bids': rival_trace,
            'rival_max_bid': rival_max,
            'rival_summary': rival_summary,
            'settlement': self.settlement,
        }

    def flush(self, data_dir: Path) -> Path | None:
        if self._written:
            return None
        matches_dir = data_dir / 'matches'
        matches_dir.mkdir(parents=True, exist_ok=True)
        out = matches_dir / f'{self.stamp}.json'
        payload = self._build_payload()
        # Keep sampling off the bid and clue decision paths.
        payload['tier_trial'] = final_trial(self.final_snapshots, self.fact_display_precision)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        summary_path = matches_dir / f'{self.stamp}_summary.md'
        summary_path.write_text(render_match_review(payload), encoding='utf-8')
        self._written = True
        return out


def _shown_valuation(hud: HudSnapshot | None, fallback: int | None, rival_used: bool) -> dict:
    if hud is None:
        return {'prediction': fallback, 'raw_prediction': None, 'low': None, 'upper': None,
                'r2_used': None, 'rival_signal_used': None, 'source': 'legacy_evidence'}
    return {'prediction': hud.prediction, 'raw_prediction': hud.raw_prediction, 'low': hud.low, 'upper': hud.upper,
            'r2_used': hud.r2_used, 'r2_prediction': hud.r2_prediction, 'rival_signal_used': rival_used, 'source': 'hud'}


def render_match_review(payload: dict) -> str:
    """生成单局自动复盘摘要：估值跃迁、线索 VOI 收益、OCR 异常、终拍限价与事后最优对比。"""
    settlement = payload.get('settlement') or {}
    actual = settlement.get('blind_box_value')
    outcome = settlement.get('outcome') or '未知'
    winner_spend = settlement.get('winner_spend')
    own_pnl = settlement.get('own_pnl')
    actual_text = f'{actual:,}' if actual else '未读到'
    spend_text = f'{winner_spend:,}' if winner_spend else '未读到'
    pnl_text = f'{own_pnl:+,}' if own_pnl is not None else '未读到'
    residual = settlement.get('residual', 0)
    reconcile_text = '已对齐 (residual=0)' if settlement.get('reconciled', True) else f'未对齐 (residual={residual:+,})'
    rival_max = payload.get('rival_max_bid')
    rival_max_text = f'{rival_max:,}' if rival_max else '无'
    lines = [
        f'# 拍卖大亨对局复盘（{payload.get("began_at", "")}）',
        '',
        '## 1. 结算总览',
        f'- 插件版本：{settlement.get("plugin_version") or "未知"}（版本序号 {settlement.get("plugin_version_code") or "未知"}）',
        f'- 结果：**{outcome}** | 盲盒实值：**{actual_text}** | 获拍总支出：**{spend_text}** | 己方净盈亏：**{pnl_text}**',
        f'- 明细对账：**{reconcile_text}** | 观测对手最高出价：{rival_max_text}',
        '',
        '## 2. 盘面估值跃迁（关键节点）',
    ]
    if events := payload.get('snipe_events'):
        labels = {'suggested': '建议', 'opened': '核对费用', 'confirmed': '已确认', 'cancelled': '已取消'}
        entries = [f'- `{row["at"]}` 第{row["round_no"] or "?"}回合 {labels.get(row["action"], row["action"])} '
                   f'费用 {row["cost"] if row["cost"] is not None else "未读到"} '
                   f'限价 {row["cap"] if row["cap"] is not None else "未读到"}' for row in events]
        lines[-1:-1] = ['### 提前竞拍', *entries, '']
    vals = payload.get('valuation_history') or [
        {
            'at': ev.get('at', ''),
            'phase': ev.get('phase', ''),
            'round_no': ev.get('round_no'),
            **(ev.get('valuation') or {}),
        }
        for ev in (payload.get('clue_events') or [])
        if ev.get('valuation')
    ]
    if not payload.get('valuation_history') and (payload.get('final_snapshots') or []):
        fin = payload['final_snapshots'][-1]
        if fin.get('valuation'):
            vals.append({'at': fin.get('at', ''), 'phase': 'final', 'round_no': 4, **fin['valuation']})
    prev_pred: int | None = None
    for idx, entry in enumerate(vals):
        pred = entry.get('prediction')
        if idx in (0, len(vals) - 1) or (prev_pred is not None and pred is not None and abs(pred - prev_pred) >= 250_000):
            delta = f' ({pred - prev_pred:+,})' if (prev_pred is not None and pred is not None) else ''
            pred_str = f'{pred:,}' if pred is not None else '?'
            disp_pred = entry.get('display_prediction')
            disp_str = f'（屏显校正 {disp_pred:,}）' if (disp_pred is not None and disp_pred != pred) else ''
            bid_v = entry.get('bid_value')
            bid_str = f'{bid_v:,}' if bid_v is not None else '?'
            exact_cnt = entry.get('exact_priced')
            exact_str = f'{exact_cnt}件' if exact_cnt is not None else '未统计'
            lines.append(
                f'- `{entry.get("at", "")}` 第{entry.get("round_no") or "?"}回合 {entry.get("phase", "")}：'
                f'{entry.get("items", 0)}件/{entry.get("cells", 0)}格/图鉴匹配{entry.get("priced", 0)}件/图标定价{exact_str}/线索{entry.get("facts_count", 0)}条'
                f' → 情景预测 `{pred_str}`{delta}{disp_str}，报价依据 `{bid_str}`'
            )
        prev_pred = pred

    lines.extend(['', '## 3. 线索购买与竞拍回报（VOI vs 实付）'])
    clue_settles = payload.get('clue_settlements') or []
    actions = {row.get('id'): row for row in payload.get('clue_actions') or [] if row.get('id')}
    if clue_settles or actions:
        for cs in clue_settles:
            title = cs.get('title') or '未知'
            charged = cs.get('charged')
            charged_text = f'{charged:,}' if charged is not None else '未知'
            action = actions.get(cs.get('action_id'))
            voi = action.get('voi') if action else None
            if action is None and not cs.get('action_id'):
                voi = _legacy_clue_voi(payload.get('clue_events') or [], cs)
            outcome = cs.get('outcome') or _legacy_clue_outcome(cs)
            label = {'won': '已拿到', 'lost': '未拿到', 'unknown': '结果未确认'}.get(outcome, '结果未确认')
            voi_str = f'VOI={voi:,}' if voi is not None else 'VOI 未记录'
            if outcome == 'won' and voi is not None and charged is not None:
                net = f'{voi - charged:+,}'
            elif outcome == 'lost' and charged is not None:
                net = f'{-charged:+,}'
            else:
                net = '未知'
            lines.append(
                f'- 第{cs.get("round_no") or "?"}回合 {cs.get("kind")}：`{title}`，{label}，'
                f'实扣 **{charged_text}**（出价 {cs.get("offer", 0):,}），{voi_str} / 实付净值={net}'
            )
        settled_ids = {row.get('action_id') for row in clue_settles}
        for action_id, action in actions.items():
            if action_id in settled_ids:
                continue
            label = {'superseded': '已被后续报价替代', 'rejected': '报价被拒绝'}.get(
                action.get('status'), '结果未确认')
            voi = action.get('voi')
            voi_str = f'VOI={voi:,}' if voi is not None else 'VOI 未记录'
            net = '+0' if action.get('status') == 'rejected' else '未知'
            lines.append(f'- 第{action.get("round_no") or "?"}回合 {action.get("phase", "")}：'
                         f'`{action.get("title") or "未知"}`，{label}，出价 {action.get("offer", 0):,}，'
                         f'{voi_str} / 实付净值={net}')
    else:
        lines.append('- 无线索扣费记录')

    lines.extend(['', '## 4. OCR 线索异常与冲突仲裁'])
    anomalies = payload.get('fact_anomalies') or []
    if anomalies:
        for row in anomalies[:12]:
            lines.append(
                f'- `{row.get("at", "")}` [{row.get("kind")}] {row.get("group") or row.get("scope")} {row.get("metric")}='
                f'`{row.get("value"):,}`（原文 `{row.get("raw", "")}`）：{row.get("detail", "")}'
            )
    else:
        lines.append('- 无拦截或千位冲突异常')

    lines.extend(['', '## 5. 终拍轨迹与事后最优对照'])
    snaps = payload.get('final_snapshots') or []
    if snaps:
        last = snaps[-1]
        last_cap = next((s.get('cap') for s in reversed(snaps) if s.get('cap') is not None), None)
        last_nonzero_cap = next((s.get('cap') for s in reversed(snaps) if s.get('cap') not in (None, 0)), None)
        cap = last_nonzero_cap if last_nonzero_cap is not None else last_cap
        basis = next((s.get('basis') for s in reversed(snaps) if s.get('basis') is not None), None)
        spend = next((s.get('spend') for s in reversed(snaps) if s.get('spend') is not None), None) or 100_000
        hindsight_cap = (actual - spend) if (actual is not None and spend is not None) else None
        rivals = payload.get('rival_bids') or []
        rival_str = ' → '.join(f'{r["seconds"]}s:{r["amount"]:,}' for r in rivals) or '无'
        our_str = ' → '.join(f'{b["amount"]:,}({"成" if b.get("accepted") else "未"})' for b in (payload.get('our_bids') or [])) or '无出价'
        basis_str = f'{basis:,}' if basis else '?'
        if last_cap == 0 and last_nonzero_cap is not None:
            cap_str = f'原封顶 {last_nonzero_cap:,}，对手超价后转观望'
        else:
            cap_str = f'{cap:,}' if cap is not None else '?'
        hind_str = f'{hindsight_cap:,}' if hindsight_cap is not None else '未知'
        lines.extend([
            f'- 己方终拍计价 `{basis_str}`，自动限价 `{cap_str}`，累计投入 `{spend:,}`',
            f'- 对手轨迹：{rival_str}',
            f'- 己方出价：{our_str}',
            f'- 事后零利润保本封顶：`{hind_str}`'
            + (f'（限价偏差 {cap - hindsight_cap:+,}）' if (cap is not None and hindsight_cap is not None) else ''),
        ])
    else:
        lines.append('- 无终拍快照')
    return '\n'.join(lines) + '\n'


def _legacy_clue_outcome(row: dict) -> str:
    """Old files did not persist an outcome: infer only unambiguous paid cases."""
    offer, charged, released = (row.get(key) for key in ('offer', 'charged', 'released'))
    if offer is None or charged is None:
        return 'unknown'
    if offer > 0 and charged == offer:
        return 'won'
    if offer > 0 and charged == 0 and released is not None and released >= offer:
        return 'lost'
    return 'unknown'


def _legacy_clue_voi(events: list[dict], settlement: dict) -> int | None:
    """Use legacy rankings only when a single selected snapshot matches."""
    candidates = []
    for event in events:
        if (event.get('phase') != settlement.get('kind')
                or event.get('round_no') is None or event.get('round_no') != settlement.get('round_no')
                or not event.get('at') or not settlement.get('at') or event['at'] > settlement['at']):
            continue
        slot = event.get('selected_slot')
        if slot is None:
            continue
        matches = [row for row in (event.get('extra_rankings') or {}).get('voi', ())
                   if row.get('slot') == slot and row.get('text') == settlement.get('title')
                   and row.get('price') == settlement.get('offer') and row.get('supported', True)
                   and isinstance(row.get('voi'), int)]
        if len(matches) == 1:
            candidates.append((event['at'], matches[0]['voi']))
    return candidates[0][1] if len(candidates) == 1 else None


def _valuation_summary(
    board_value: BoardValue | None,
    known_facts: tuple[Fact, ...],
    *,
    exact_priced: int | None = None,
    display_prediction: int | None = None,
) -> dict | None:
    if board_value is None:
        return None
    premium = getattr(board_value, 'premium_range', None)
    premium_joint = getattr(board_value, 'premium_joint_range', None)
    return {
        'items': getattr(board_value, 'items', 0),
        'cells': getattr(board_value, 'cells', 0),
        'priced': getattr(board_value, 'priced', 0),
        'exact_priced': exact_priced,
        'inferred': getattr(board_value, 'inferred', 0),
        'grade_cells': dict(getattr(board_value, 'grade_cells', ())),
        'low': getattr(board_value, 'low', 0),
        'prediction': getattr(board_value, 'prediction', None),
        'display_prediction': display_prediction,
        'upper': getattr(board_value, 'upper', None),
        'bid_value': getattr(board_value, 'bid_value', None),
        'supported_prediction': getattr(board_value, 'supported_prediction', None),
        'whole_total': getattr(board_value, 'whole_total', None),
        'unseen_cell_value_median': getattr(board_value, 'unseen_cell_value_median', None),
        'premium_range': list(premium) if premium else None,
        'premium_joint_range': list(premium_joint) if premium_joint else None,
        'facts_count': len(known_facts),
    }
