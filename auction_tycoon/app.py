from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import logging
from pathlib import Path
from threading import Lock
from time import monotonic, sleep, time

from typing import Literal
from uuid import uuid4

import numpy as np

from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils.log_utils import log
from zzz_od.application.zzz_application import ZApplication

from .board import BoardItem, close_enclosed_dashed_items, read_board, revealed_target_item
from .clue_policy import assess_clue, qualifies_for_final_bid_buffer, select_clue_plan
from .clue_decision import record_recommendation, select_guarded
from .config import AuctionConfig
from .session import AuctionSession, expired_bid_button, read_research_next, research_page
from .const import APP_ID, APP_NAME
from .facts import (ALL_REVEAL_FIELDS, METRIC_NAMES, Fact, ParsedFact, clue_title_key, highest_value_reveal_fields,
                    is_highest_complete_clue, is_highest_shape_clue, is_highest_value_reveal_clue,
                    read_fact_details, read_facts, validate_fact)
from .band_price import band_price, evidence_level
from .residual_price import adjust, bid_signal
from .hud import HudSnapshot, NullHud, create_hud, format_hud_amount
from .item_priors import load_item_priors
from .local_ai import LocalAiBundle, calibrated_display_prediction
from .live_price import LiveEstimator, guarded_cap
from .record_version import asset_revision
from .recorder import MatchRecorder
from .revealed_matcher import load_incremental_atlas, recognize_revealed
from .screen import FinalRoiAnchors, Text, View, read_final_fast_view, read_view, red_outline
from .settlement import SettlementSummary, parse_settlement_summary, reconcile_settlement, save_settlement_sample
from .simulator import ev_optimal_bid_cap, fit_rival_distribution
from .strategy import (BID_STEP, ENTRY_FEE, MAX_FINAL_BIDS, SNIPE_MIN_PROFIT, STARTING_BID, Clue, Evidence, Phase, choose_clue,
                       clue_priority, clue_rejection, clue_reveal_count, clue_sort_key, final_bid_window, next_bid, next_bid_price,
                       should_trigger_snipe, supplemental_quote)
from .valuation import (EARLY_RIVAL_SIGNAL_MIN_BID, RIVAL_SIGNAL_MIN_BID, BoardValue, ScenarioDistribution,
                        estimate_board, highest_outline_candidates, highest_value_candidates, load_catalog,
                        missing_z_display_floor, possible_highest_grades, repeat_price_guard, rival_display_estimate,
                        simulate_board_scenarios,
                        summarize_distribution)


def _log_valuation_detail(message: str, *args) -> None:
    # OneDragon's log file and overlay share a logger. Send these DEBUG records only to its file handlers.
    handlers = [handler for handler in log.handlers if isinstance(handler, logging.FileHandler)]
    if not handlers:
        log.debug(message, *args)
        return
    path, line, function, _ = log.findCaller(stacklevel=2)
    record = log.makeRecord(log.name, logging.DEBUG, path, line, message, args, None, function)
    for handler in handlers:
        try:
            handler.handle(record)
        except OSError:
            continue


@dataclass(frozen=True)
class PendingBid:
    amount: int
    remaining: int
    sent_at: float
    rejected: bool = False
    own_before: int | None = None
    unchanged_rem_hits: int = 0
    unchanged_own_hits: int = 0


@dataclass(frozen=True)
class PendingAdjustment:
    before: int
    expected: int
    highest: int | None
    sent_at: float
    preparing: bool = False


@dataclass(frozen=True)
class PendingPurchase:
    title: str
    price: int
    spend_before: int | None
    sent_at: float
    round_no: int | None = None
    slot: int | None = None
    action_id: str | None = None


@dataclass(frozen=True)
class PendingClueOffer:
    previous_offer: int
    sent_at: float
    previous_action_id: str | None


@dataclass(frozen=True)
class PendingSnipe:
    round_no: int
    cost: int
    cap: int
    spend: int
    balance: int
    opened_at: float


@dataclass(frozen=True)
class HighestOutlineOffer:
    phase: Phase
    round_no: int | None
    price: int
    spend_before: int
    board_before: tuple[BoardItem, ...]
    sent_at: float
    slot: int
    kind: Literal['highest_quality', 'highest_value'] = 'highest_quality'
    paid_at: float | None = None
    new_item: BoardItem | None = None


def special_clue_kind(text: str) -> Literal['highest_quality', 'highest_value'] | None:
    if is_highest_shape_clue(text) or is_highest_complete_clue(text):
        return 'highest_quality'
    if is_highest_value_reveal_clue(text):
        return 'highest_value'
    return None


@dataclass(frozen=True)
class ClueSettlement:
    round_no: int | None
    offer: int
    spend_before: int
    title: str | None = None
    action_id: str | None = None
    previous_offer: PendingClueOffer | None = None


def purchase_receipt(view: View) -> tuple[int, str] | None:
    """读齐三张购买卡，排除切换时还留在屏幕上的竞拍结果。"""
    if (view.phase != 'buy' or not view.purchases or len(view.clue_cards) != 3
            or any(card.text == '未识别' or card.status == 'available' for card in view.clue_cards)):
        return None
    bought = tuple(card for card in view.clue_cards if card.status == 'purchased')
    if len(bought) != 1 or bought[0].price is not None:
        return None
    return bought[0].slot, clue_title_key(bought[0].text)


def stable_purchase_receipt(view: View, previous: View | None) -> bool:
    if previous is None or view.round_no != previous.round_no:
        return False
    receipt = purchase_receipt(view)
    return receipt is not None and receipt == purchase_receipt(previous)


def final_prestep_target(
    highest: int, cap: int, draft: int, remaining: int, seconds: int | None,
    has_large_jump: bool, has_large_btn: bool,
) -> int | None:
    """终拍领先时提前预调拟报价（仅最近大跳价且余次<=2时预调4档，默认保持2档防倒退）。"""
    if seconds is None or cap < STARTING_BID or not remaining:
        return None
    if not (3 <= seconds <= 10):
        return None
    cap_grid = highest + (cap - highest) // BID_STEP * BID_STEP
    steps_ahead = 4 if (has_large_btn and cap_grid - highest >= 4 * BID_STEP
                        and remaining <= 2 and has_large_jump) else 2
    anticipated = min(cap_grid, highest + steps_ahead * BID_STEP)
    if highest <= draft < anticipated <= cap_grid:
        return anticipated
    return None


class AuctionApp(ZApplication):
    def __init__(self, ctx, config: AuctionConfig):
        super().__init__(ctx, app_id=APP_ID, op_name=APP_NAME, timeout_seconds=420,
                         need_check_game_win=False)
        self.auction_config = config
        self._hud_lock = Lock()
        self._hud_paused = False
        self.hud = NullHud()

    def handle_init(self) -> None:
        super().handle_init()
        self.limits = self.auction_config.limits
        target = getattr(self.auction_config, 'match_count', 1)
        if not self.limits.auto_actions or type(target) is not int or not 1 <= target <= 99:
            target = 1
        if self.limits.auto_actions and getattr(self.auction_config, 'continuous', False) is True:
            target = 0
        convert = self.limits.auto_actions and getattr(self.auction_config, 'convert_collectibles', False) is True
        self.session = AuctionSession(target, convert)
        self.timeout_seconds = self.session.timeout
        self._init_match()

    def _init_match(self) -> None:
        self._reset_live_price()
        self._expired_prompt = None
        self.previous: View | None = None
        self.last_phase = 'unknown'
        self.last_round_no: int | None = None
        self.last_seen = monotonic()
        self.last_report: tuple | None = None
        self.base_spend: int | None = None
        self.clue_reserved = 0
        self.bought = False
        self.purchase_confirmed = False
        self.pending_purchase: PendingPurchase | None = None
        self.clue_slot: int | None = None
        self.clue_title: str | None = None
        self.clue_offer = 0
        self.clue_bid_spend: int | None = None
        self.clue_settlement: ClueSettlement | None = None
        self.unconfirmed_clue_offer: PendingClueOffer | None = None
        self.clue_action_id: str | None = None
        self.rejected_clue_price = 0
        self.pending_bid: PendingBid | None = None
        self.pending_adjustment: PendingAdjustment | None = None
        self.preparation_failed_at: int | None = None
        self.rejected_final_price = 0
        self.bid_dialog_closed = False
        self.own_highest: int | None = None
        self.final_started = False
        self.final_locked = False
        self.final_remaining = MAX_FINAL_BIDS
        self._two_second_since = None
        self._last_final_capture = None
        self.candidate_pending: float | None = None
        self.checked_candidates: set[int] = set()
        self.candidate_average: int | None = None
        self.fact_history: dict[tuple[str, str, str], Counter[int]] = {}
        self.fact_grouped: dict[tuple[str, str, str], set[int]] = {}
        self.fact_raw_texts: dict[tuple[str, str, str], dict[int, set[str]]] = {}
        self.clue_wait_started: tuple[str, int | None, float] | None = None
        self.inactive_reported = False
        self.runtime_restored = False
        self.fresh_match_started = False
        self._runtime_instance = uuid4().hex
        self.final_round_no: int | None = None
        data_dir = self._data_dir()
        ds_path = data_dir / 'settlements' / 'dataset.jsonl' if data_dir is not None else None
        self.reconciled_live_count = self._count_reconciled_matches()
        self.rival_model = fit_rival_distribution((), ds_path) if self.reconciled_live_count >= 15 else None
        self.extra_atlas = load_incremental_atlas(data_dir)
        self.local_ai = LocalAiBundle.load(data_dir)
        if self.local_ai.embedder is not None:
            log.info('本地小 AI 已就绪：嵌入后端 %s（%d 类贴图）',
                     self.local_ai.embedder.provider, len(self.local_ai.embedder.prices))
        self._last_runtime_sig: tuple | None = None
        self.board: tuple[BoardItem, ...] = ()
        self.visible_board: tuple[BoardItem, ...] = ()
        self.stable_board: tuple[BoardItem, ...] = ()
        self._z_reveal_previous: set[tuple] = set()
        self._z_reveal_confirmed: set[tuple] = set()
        self._board_frame_sequence = 0
        self._terminal_board_source: int | None = None
        self.highest_outline_offer: HighestOutlineOffer | None = None
        self.revealed_observations: dict[tuple, tuple[int, str, str]] = {}
        self.known_facts: tuple[Fact, ...] = ()
        self.revealed_hv_fields: frozenset[str] = frozenset()
        self.board_value: BoardValue | None = None
        self.report_forecast: tuple[ScenarioDistribution, BoardValue, ScenarioDistribution] | None = None
        self.scenario_dist: ScenarioDistribution | None = None
        self._candidate_cache = (None, None, None)
        self.rival_highest: int | None = None
        self.last_rival_raise_at = 0.0
        self.reweighted_rival_highest: int | None = None
        self.catalog = load_catalog()
        self.last_valuation_report: tuple | None = None
        self._extra_used = 0
        self._extra_previous = None
        self.last_bid_breakdown: tuple | None = None
        self.last_final_wait: tuple | None = None
        self.last_final_wait_at = 0.0
        self.final_hud_cap: int | None = None
        self.final_hud_reason = ''
        self.hud_valuation = HudSnapshot()
        self.hud_rival_signal = False
        self.last_clue_options: tuple | None = None
        self.pending_clue_options: tuple | None = None
        self.clue_scan: tuple[float, int] | None = None
        self._panel_close = None
        self.scanned_clues: set[tuple] = set()
        self.continued_phases: set[tuple[str, int]] = set()
        pack = Path(__file__).parent
        revisions = {name: asset_revision(pack / name) for name in (
            'catalog.json', 'item_priors.json', 'revealed_atlas.npz', 'hidden_tail.npz',
            'tier_completion.npz', 'pooled_tier.npz', 'placement.npz', 'sequence_price.npz', 'board_balance.npz')}
        revisions.update(getattr(self.local_ai, 'asset_revisions', None) or {})
        if self.extra_atlas is not None:
            revisions['incremental_atlas_manifest'] = sha256(self.extra_atlas.manifest_sig.encode('utf-8')).hexdigest()
        self.recorder = MatchRecorder(self.limits, asset_revisions=revisions)
        self._round_observation: tuple | None = None
        self.settlement_skip_clicked = False
        self.settlement_started: float | None = None
        self.settlement_activity_at: float | None = None
        self.settlement_progress_sig: tuple[int | None, int] | None = None
        self.settlement_last: tuple[SettlementSummary, list[Text], object] | None = None
        self.settlement_stable_sig: tuple | None = None
        self.final_anchors: FinalRoiAnchors | None = None
        self.snipe_pending: PendingSnipe | None = None
        self.snipe_attempted = False
        self.snipe_spend_floor: int | None = None
        self.snipe_bid_cap: int | None = None
        self.last_snipe_advice: int | None = None
        self.snipe_cancel_clicked = False
        with self._hud_lock:
            self.hud.close()
            self.hud = create_hud(self.limits.show_hud)
            self._hud_paused = False
        log.info('%s：%s', APP_NAME, '自动购买和出价' if self.limits.auto_actions else '只分析')

    def handle_pause(self) -> None:
        self._reset_live_price()
        self.snipe_pending = None
        with self._hud_lock:
            self._hud_paused = True
            self.hud.hide()
        super().handle_pause()

    def handle_resume(self) -> None:
        super().handle_resume()
        with self._hud_lock:
            self._hud_paused = False

    def after_operation_done(self, result) -> None:
        self._reset_live_price()
        self._close_hud()
        super().after_operation_done(result)

    def _close_hud(self) -> None:
        if not hasattr(self, 'hud'):
            return
        with self._hud_lock:
            self._hud_paused = True
            self.hud.close()

    def _reset_live_price(self) -> None:
        prior = getattr(self, '_live_estimator', None)
        if prior is not None:
            prior.close()
        self._live_estimator = LiveEstimator()
        self._live_view = self._live_price = None

    def _hide_hud(self) -> None:
        if (hud := getattr(self, 'hud', None)) is not None:
            hud.hide()

    def _publish_hud(self, view: View, status: str = '') -> None:
        hud = getattr(self, 'hud', None)
        if hud is None or isinstance(hud, NullHud):
            return
        try:
            with self._hud_lock:
                if self._hud_paused:
                    return
                game_win = self.ctx.controller.game_win
                hwnd = game_win.get_hwnd()
                if not hwnd:
                    hud.hide()
                    return
                valuation = self.hud_valuation
                if valuation.prediction is None and (estimate := view.evidence.estimate()) is not None:
                    valuation = replace(valuation, low=estimate[0], prediction=estimate[1])
                final = view.phase == 'final'
                if final:
                    label = f'终拍 {view.seconds}s' if view.seconds is not None else '终拍'
                    frames = getattr(getattr(self, 'recorder', None), 'final_snapshots', ())
                    if getattr(self, '_live_view', None) is view and self._live_price:
                        valuation = replace(valuation, prediction=self._live_price, candidate_prediction=None,
                                            r2_used=False, low=min(valuation.low, self._live_price)
                                            if valuation.low is not None else None,
                                            upper=max(valuation.upper or 0, self._live_price))
                        label = '实时' + label
                    elif frames and view.evidence.whole_total is None:
                        latest = frames[-1]
                        trial = latest.get('terminal_shadow') or {}
                        if (trial.get('aa60') and latest.get('highest') == view.highest
                                and trial.get('aa57') == (valuation.candidate_prediction or valuation.prediction)):
                            # Display only. Keep the recorder's original paired baseline and bid caps.
                            valuation = replace(valuation, candidate_prediction=trial['aa60'])
                elif view.phase == 'settlement':
                    label = '结算'
                else:
                    round_no = view.round_no or self.last_round_no
                    label = f'线索 R{round_no}' if round_no is not None else '线索'
                clue_budget = None
                if view.phase in ('buy', 'clue', 'public'):
                    committed = max(view.spend or 0, (self.base_spend or 0) + self.clue_reserved)
                    clue_budget = max(0, self.limits.clue_budget - committed)
                remaining = self.final_remaining
                if final and view.remaining is not None:
                    remaining = min(remaining, view.remaining)
                if final and self.hud_rival_signal:
                    status = f'含对手信号 · {status}' if status else '含对手信号'
                if not self.limits.auto_actions and view.phase != 'settlement':
                    status = f'只分析 · {status}' if status else '只分析'
                hud.update(replace(
                    valuation, phase_label=label, status_hint=status,
                    bid_cap=self.final_hud_cap if final else None, cap_reason=self.final_hud_reason if final else '',
                    remaining_bids=remaining if final else None, clue_budget_left=clue_budget,
                ), hwnd)
        except Exception:
            log.debug('拍卖看板刷新失败', exc_info=True)

    def _count_reconciled_matches(self) -> int:
        data_dir = self._data_dir()
        if data_dir is None:
            return 0
        ds = data_dir / 'settlements' / 'dataset.jsonl'
        if not ds.is_file():
            return 0
        try:
            return sum(1 for line in ds.read_text(encoding='utf-8').splitlines()
                       if line.strip() and '"reconciled": true' in line)
        except OSError:
            return 0

    def _data_dir(self):
        getter = getattr(self.ctx, 'get_plugin_data_dir', None)
        return getter(APP_ID) if callable(getter) else None

    def _save_runtime_state(self, spend: int | None = None) -> None:
        data_dir = self._data_dir()
        if (data_dir is None or (not getattr(self, 'runtime_restored', True)
                and (spend is None or getattr(self, 'pending_purchase', None) is not None))
                or (not self.known_facts and not self.board)):
            return
        cur_spend = spend if spend is not None else self.base_spend
        snipe_floor = getattr(self, 'snipe_spend_floor', None)
        snipe_cap = getattr(self, 'snipe_bid_cap', None)
        sig = (cur_spend, self.known_facts, self.board, self.revealed_hv_fields, snipe_floor, snipe_cap)
        if sig == getattr(self, '_last_runtime_sig', None):
            return
        self._last_runtime_sig = sig
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                'saved_at': time(),
                'session': getattr(getattr(self, 'recorder', None), 'stamp', None),
                'instance': getattr(self, '_runtime_instance', None),
                'spend': cur_spend or 0,
                'facts': [asdict(f) for f in self.known_facts],
                'revealed_hv_fields': sorted(self.revealed_hv_fields),
                'board': [asdict(i) for i in self.board],
            }
            if snipe_floor is not None and snipe_cap is not None:
                payload['snipe_spend_floor'] = snipe_floor
                payload['snipe_bid_cap'] = snipe_cap
            (data_dir / 'runtime_state.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        except OSError:
            pass

    def _clear_runtime_state(self) -> None:
        data_dir = self._data_dir()
        if data_dir is None:
            return
        try:
            (data_dir / 'runtime_state.json').unlink(missing_ok=True)
        except OSError:
            pass

    def _try_restore_runtime_state(self, view: View, visible: tuple[BoardItem, ...]) -> tuple[BoardItem, ...]:
        if self.runtime_restored:
            return visible
        if view.spend == 0:
            self.runtime_restored = True
            self.fresh_match_started = True
            return visible
        if self.known_facts:
            self.runtime_restored = True
            return visible
        data_dir = self._data_dir()
        if (data_dir is None or view.spend is None or view.spend < 0
                or getattr(self, 'pending_purchase', None) is not None):
            return visible
        self.runtime_restored = True
        state_file = data_dir / 'runtime_state.json'
        if not state_file.is_file():
            return visible
        try:
            raw = json.loads(state_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return visible
        instance = getattr(self, '_runtime_instance', None)
        stamp = getattr(getattr(self, 'recorder', None), 'stamp', None)
        if ((instance is not None and raw.get('instance') == instance)
                or (not raw.get('instance') and stamp is not None and raw.get('session') == stamp)):
            return visible
        if time() - float(raw.get('saved_at') or 0.0) > 300.0 or int(raw.get('spend') or 0) > view.spend:
            return visible
        saved_board = tuple(
            BoardItem(
                r['row'], r['col'], r.get('width'), r.get('height'), r.get('cells'),
                r.get('grade'), r.get('category'),
                tuple((int(c[0]), int(c[1])) for c in r.get('visible_cells', ())),
                bool(r.get('outline_confirmed', False)), bool(r.get('revealed', False)),
                r.get('exact_price'), bool(r.get('highest_quality', False)), bool(r.get('highest_value', False)),
            )
            for r in raw.get('board', ())
        )
        saved_cells = {c for item in saved_board for c in item.visible_cells}
        vis_cells = {c for item in visible for c in item.visible_cells}
        if visible and saved_cells and len(saved_cells & vis_cells) < min(2, len(vis_cells)):
            return visible
        if saved_cells & vis_cells:
            self.revealed_hv_fields = ALL_REVEAL_FIELDS.intersection(raw.get('revealed_hv_fields', ()))
            snipe_floor, snipe_cap = raw.get('snipe_spend_floor'), raw.get('snipe_bid_cap')
            if type(snipe_floor) is int and 0 < snipe_floor <= 100_000_000 and type(snipe_cap) is int and 0 < snipe_cap <= 100_000_000:
                self.snipe_spend_floor, self.snipe_bid_cap = snipe_floor, snipe_cap
                self.snipe_attempted = True
        saved_facts = tuple(Fact(r['scope'], r['group'], r['metric'], int(r['value'])) for r in raw.get('facts', ()))
        for fact in saved_facts:
            group = (fact.scope, str(fact.value) if fact.metric == 'known_item' else fact.group, fact.metric)
            self.fact_history.setdefault(group, Counter())[fact.value] += 2
        if saved_board:
            # A saved board contains previously accepted observations, not a new screenshot.
            self._restoring_board = True
            try:
                self.board = self.update_board(saved_board)
            finally:
                self._restoring_board = False
        if saved_facts or saved_board:
            log.info('重启恢复：载入 %d 条局内线索与 %d 件盘面记忆', len(saved_facts), len(saved_board))
        return visible

    def _skip_settlement_reveal(self, captured_at: float) -> bool:
        # The empty strip left of the result title is clear of cards and 下一步 at 1080p.
        if not self.limits.auto_actions or self.settlement_skip_clicked:
            return False
        if not self.click((600, 240), captured_at):
            return False
        self.settlement_skip_clicked = True
        self.settlement_stable_sig = None
        return True

    def _finalize_settlement(self, words: list[Text], screenshot, fast_summary: SettlementSummary) -> None:
        self._close_hud()
        self._clear_runtime_state()
        embedder = getattr(getattr(self, 'local_ai', None), 'embedder', None)
        final_summary = (parse_settlement_summary(words, screenshot, match_items=True, embedder=embedder)
                         if fast_summary.ready else fast_summary)
        if final_summary.ready:
            final_summary = reconcile_settlement(final_summary, self.catalog, self.known_facts)
        self.recorder.record_settlement(final_summary)
        data_dir = self._data_dir()
        if data_dir is not None:
            match_path = self.recorder.flush(data_dir)
            if final_summary.ready and screenshot is not None:
                save_settlement_sample(
                    data_dir,
                    self.recorder.stamp,
                    screenshot,
                    final_summary,
                    {'rival_max_bid': self.recorder.rival_max_bid(),
                     'early_final': self.recorder.early_final,
                     'match_file': str(match_path) if match_path else None},
                )
                if final_summary.reconciled:
                    self.reconciled_live_count = getattr(self, 'reconciled_live_count', 0) + 1
                    self.extra_atlas = load_incremental_atlas(data_dir)
                    meta = getattr(getattr(self, 'local_ai', None), 'meta', None) or {}
                    last_trained = int(meta.get('reconciled_live_count') or (meta.get('r3_rival') or {}).get('samples') or 0)
                    delta = self.reconciled_live_count - last_trained
                    if delta >= 10 and delta % 10 == 0:
                        log.info('本地小 AI 已累计新增 %d 局零残差实盘（总计 %d 局，上次训练 %d 局），建议运行 tools/train_local_ai.py --auto-gate 自动门控重训',
                                 delta, self.reconciled_live_count, last_trained)
            log.info('结算采集：结果 %s，实值 %s，格数 %d，Z 级 %d 件，对账 %s（差额 %+d），数据已写入 %s',
                     final_summary.outcome or '未知',
                     f'{final_summary.blind_box_value:,}' if final_summary.blind_box_value is not None else '未读到',
                     final_summary.total_cells, dict(final_summary.grade_counts).get('Z', 0),
                     '一致' if final_summary.reconciled else '未一致', final_summary.residual, data_dir)

    def _finish_match(self, words, screenshot, summary):
        self._finalize_settlement(words, screenshot, summary)
        session = getattr(self, 'session', None)
        if not session or not session.finish(won=summary.outcome == 'won'):
            return self.round_success('拍卖结束，请查看结算')
        if session.finishing:
            self.settlement_last = None
            self.last_seen = monotonic()
            return self.round_wait('末局获拍，等待转换藏品', wait=0.4)
        self._init_match()
        return self.round_wait(f'已完成 {session.completed}/{session.target_label} 局，等待下一局', wait=0.4)

    @operation_node(name='读取拍卖盘面', is_start_node=True, mute=True, screenshot_before_round=False)
    def read_auction(self) -> OperationRoundResult:
        controller = self.ctx.controller
        if not controller.is_game_window_ready:
            self._hide_hud()
            return self.round_fail('请先进入绝区零富豪场对局')
        if not controller.game_win.is_win_active:
            self._hide_hud()
            self.previous = None
            self.final_anchors = None
            self.revealed_observations.clear()
            self._z_reveal_previous = set()
            self.highest_outline_offer = None
            self.snipe_pending = None
            if not getattr(self, 'inactive_reported', False):
                self.inactive_reported = True
                log.info('游戏窗口不在前台，暂停自动操作并保留当前 %d 条线索与 %d 件盘面记忆',
                         len(self.known_facts), len(self.board))
            if monotonic() - self.last_seen > 180:
                return self.round_fail('游戏窗口长时间未在前台')
            return self.round_wait('等待游戏窗口置前', wait=0.5)
        if getattr(self, 'inactive_reported', False):
            self.inactive_reported = False
            self.last_seen = monotonic()

        captured_at = monotonic()
        screenshot = self.screenshot()
        self._board_frame_sequence = getattr(self, '_board_frame_sequence', 0) + 1
        if screenshot is None or screenshot.shape[:2] != (1080, 1920):
            return self.round_fail('拍卖 OCR 需要标准 1920×1080 截图')
        if self.ctx.ocr is None:
            return self.round_fail('一条龙 OCR 尚未初始化')

        if (getattr(self, 'final_anchors', None) is not None
                and self.final_anchors.confirm is not None
                and self.final_anchors.spend is not None
                and self.final_anchors.balance is not None
                and self.settlement_last is None):
            def read_fast_line(crop, threshold: float) -> str:
                return self.ctx.ocr.run_ocr_single_line(crop, threshold=threshold)

            fast_view = read_final_fast_view(
                screenshot, self.final_anchors, read_fast_line, digit_ocr=getattr(self, 'digit_ocr', None),
            )
            if fast_view is not None:
                self.last_seen = captured_at
                self.bid_dialog_closed = False
                previous, self.previous = self.previous, fast_view
                rival_changed = self.observe_final_rival(fast_view, captured_at)
                if rival_changed:
                    updated_ev = self.collect_evidence(fast_view.evidence, (), self.board, final=True)
                    self.final_anchors = replace(self.final_anchors, evidence=updated_ev)
                    fast_view = replace(fast_view, evidence=updated_ev)
                    self.previous = fast_view
                    self.report_valuation(fast_view)
                self._record_round_observation(fast_view, frozen_board=True, reuse_hud=not rival_changed)
                self.handle_final(fast_view, previous, captured_at)
                return self.round_wait(wait_round_time=0.035)

        text_map = self.ctx.ocr.run_ocr(screenshot, threshold=0.67)
        words = [Text(text, match.center.x, match.center.y)
                 for text, matches in text_map.items() for match in matches.arr]
        expired = expired_bid_button(words)
        previous_expired = getattr(self, '_expired_prompt', None)
        self._expired_prompt = expired
        if expired and self.limits.auto_actions:
            self.final_anchors = None
            self.previous = None
            if (previous_expired and max(abs(a-b) for a, b in zip(previous_expired, expired)) <= 16
                    and self.click(expired, captured_at)):
                self._expired_prompt = None
                log.info('竞拍条目已结束，关闭提示并重新读取盘面')
            return self.round_wait('等待竞拍结束提示消失', wait=0.4)
        def read_highest() -> str:
            return self.ctx.ocr.run_ocr_single_line(screenshot[271:313, 1543:1710], threshold=0.80)

        def read_timer() -> str:
            return self.ctx.ocr.run_ocr_single_line(screenshot[41:85, 930:984], threshold=0.80)

        def read_spend() -> str:
            return self.ctx.ocr.run_ocr_single_line(screenshot[162:209, 1508:1670], threshold=0.75)

        view = read_view(words, screenshot, read_highest, read_timer, read_spend,
                         expecting_snipe=getattr(self, 'snipe_pending', None) is not None)
        if not (view.clue_panel or view.candidate_panel) and view.phase != 'unknown':
            self._panel_close = None
        session = getattr(self, 'session', None)
        if session and session.target == 1 and session.convert and not session.finishing:
            session.playing = True
        if session and (session.target != 1 or session.finishing) and not session.playing:
            if not session.finishing and (view.phase in ('buy', 'public', 'clue')
                                          or (not session.completed and view.phase == 'final')):
                session.playing = True
                session.candidate = None
                log.info('拍卖循环：第 %d/%s 局', session.completed + 1, session.target_label)
            else:
                if monotonic() - self.last_seen > 120:
                    return self.round_fail(f'循环等待超时，已完成 {session.completed}/{session.target_label} 局，请检查大厅或藏品确认')
                if session.convert and view.phase == 'unknown' and session.last_action in ('', 'settled', '下一步', '转换'):
                    read_research_next(words, screenshot, self.ctx.ocr.run_ocr_single_line)
                if session.returned_to_lobby(words, view.phase):
                    return self.round_success('末局获拍，已确认竞拍硬币并返回大厅')
                action = session.observe(words, view.phase, captured_at)
                if session.last_action == '下一步' and monotonic() - self.last_seen > 4 and not action:
                    if monotonic() - getattr(self, '_recovery_log_at', 0) > 10:
                        self._recovery_log_at = monotonic()
                        log.info('获拍回收等待：自动转换=%s，画面=%s，研究站=%s，候选=%s，识别耗时=%.2f秒',
                                 session.convert, view.phase, research_page(''.join(w.value for w in words)),
                                 session.candidate, monotonic() - captured_at)
                if action and action[0] == '关闭客户端提示' and session.mismatch_count >= 2:
                    return self.round_fail('客户端连续不一致，请检查游戏版本后再匹配')
                if action and self.click(action[1], captured_at):
                    session.clicked(action[0], captured_at)
                    self.last_seen = monotonic()
                    log.info('拍卖循环：%s，已完成 %d/%s 局', action[0], session.completed, session.target_label)
                    return self.round_wait(wait=1.2)
                if action and action[0] == '转换' and monotonic() - getattr(self, '_recovery_log_at', 0) > 10:
                    self._recovery_log_at = monotonic()
                    log.info('获拍转换点击未执行：按钮=%s，截图距今=%.2f秒', action[1], monotonic() - captured_at)
                return self.round_wait('等待富豪场大厅或下一局，获拍后请检查藏品确认', wait=0.35)
        previous, self.previous = self.previous, view
        if view.phase == 'settlement':
            self.final_anchors = None
            self._publish_hud(view, '等待结算画面完全揭晓')
            now = monotonic()
            self.last_seen = now
            summary = parse_settlement_summary(words, screenshot, match_items=False)
            self.settlement_last = (summary, words, screenshot)
            progress = (summary.blind_box_value, summary.total_cells)
            if self.settlement_started is None:
                self.settlement_started = now
                self.settlement_activity_at = now
                self.settlement_progress_sig = progress
            elif progress != getattr(self, 'settlement_progress_sig', None):
                self.settlement_progress_sig = progress
                self.settlement_activity_at = now
            # Even a partially revealed board can already have valid payout fields.
            # Only compare fresh frames after the skip, never the pre-click amount.
            if now - self.settlement_started < 3 and self._skip_settlement_reveal(captured_at):
                return self.round_wait('已点击结算空白处，等待完整结果', wait=0.6)
            sig = (summary.outcome, summary.blind_box_value, summary.winner_spend,
                   summary.total_cells, summary.grade_counts)
            stable = summary.ready and sig == self.settlement_stable_sig
            self.settlement_stable_sig = sig if summary.ready else None
            elapsed = now - self.settlement_started
            idle = now - (getattr(self, 'settlement_activity_at', None) or self.settlement_started)
            if stable or elapsed > 35.0 or idle > 18.0:
                return self._finish_match(words, screenshot, summary)
            return self.round_wait('等待结算画面完全揭晓', wait=0.4)
        if self.settlement_last is not None:
            self.final_anchors = None
            prev_summary, prev_words, prev_img = self.settlement_last
            return self._finish_match(prev_words, prev_img, prev_summary)
        if view.snipe_modal:
            self.last_seen = captured_at
            self.final_anchors = None
            self.handle_snipe_modal(view, previous, captured_at)
            return self.round_wait(wait_round_time=0.24)
        self.snipe_cancel_clicked = False
        pending_snipe = getattr(self, 'snipe_pending', None)
        if pending_snipe is not None:
            if view.phase != 'final' and captured_at - pending_snipe.opened_at <= 5:
                return self.round_wait(wait_round_time=0.24)
            self.snipe_pending = None
        if view.bid_rejected:
            self.final_anchors = None
            self.handle_bid_rejection(view, previous, captured_at)
            self._publish_hud(view, '出价被拒，等待最新报价')
            return self.round_wait(wait_round_time=0.08)
        if view.clue_panel:
            self.last_seen = monotonic()
            self.collect_evidence(view.evidence, read_fact_details(words, clue_panel=True), ())
            if previous is not None and previous.phase in ('buy', 'clue', 'public'):
                self._publish_hud(previous, '读取已有线索')
            if self.clue_scan is not None and view.detail_close:
                started, frames = self.clue_scan
                if frames >= 1 and self._close_auto_panel(view, captured_at, opening=True):
                    self.clue_scan = None
                else:
                    self.clue_scan = (started, frames + 1)
            elif self.clue_scan is None:
                self._close_auto_panel(view, captured_at)
            return self.round_wait(wait_round_time=0.24)
        if view.candidate_panel:
            if self._close_auto_panel(view, captured_at, opening=self.candidate_pending is not None):
                self.candidate_pending = None
            if view.evidence.candidate_average is not None:
                self.candidate_average = view.evidence.candidate_average
                self.report(('candidate', view.evidence.candidate_average), '藏品候选均价 %s', view.evidence.candidate_average)
        if view.phase == 'unknown' or (self.final_started and view.phase != 'final'):
            self._hide_hud()
            if monotonic() - self.last_seen > (50 if self.final_started else 35):
                return self.round_fail('未识别到富豪场对局画面或结算')
            return self.round_wait('等待可识别的拍卖画面', wait=0.15)

        self.last_seen = monotonic()
        self.bid_dialog_closed = False
        if previous is not None and previous.bid_rejected and self.pending_bid is not None and self.pending_bid.rejected:
            self.pending_bid = replace(self.pending_bid, sent_at=self.last_seen)
        self.observe_highest_purchase(view, previous, captured_at)
        if self.purchase_confirmed:
            self.report_purchase_fee(view, previous, captured_at)
        self.update_phase(view)
        self.settle_clue_reservation(view, previous)
        visible = read_board(
            screenshot,
            extra_atlas=getattr(self, 'extra_atlas', None),
            embedder=getattr(getattr(self, 'local_ai', None), 'embedder', None),
        )
        self._observe_board_frame(visible, frame_id=self._board_frame_sequence)
        self._terminal_board_source = self._board_frame_sequence if view.phase == 'final' and visible else None
        if self._terminal_board_source is not None and (view.seconds or 0) > 0:
            self.recorder.record_terminal_board_crop(screenshot, self._terminal_board_source)
        visible = self._try_restore_runtime_state(view, visible)
        self.stable_board = visible if visible == self.visible_board else ()
        self.visible_board = visible
        if view.phase == 'final':
            self.observe_final_rival(view, captured_at)
        board = self.price_revealed_items(screenshot, self.bind_highest_outline(view, visible, captured_at))
        view = replace(view, evidence=self.collect_evidence(view.evidence, read_fact_details(words), board,
                                                            final=view.phase == 'final'))
        self.previous = view
        self.report_valuation(view)
        freeze_final_board = (
            view.phase == 'final' and view.add is not None and view.subtract is not None
            and view.confirm is not None and view.spend is not None and view.balance is not None
            and view.leader_is_self is not None and self.board_value is not None
        )
        self._record_round_observation(view, frozen_board=freeze_final_board)
        clue_frames = getattr(self.recorder, 'clue_frames', None)
        if clue_frames is not None and not view.candidate_panel:
            clue_frames.observe(screenshot, captured_at, self._board_frame_sequence, view.phase,
                                view.round_no or self.last_round_no, outline_stable=bool(self.stable_board),
                                hud_origin_sequence=len(self.recorder.hud_origins) or None,
                                stable_outlines=tuple(item.visible_cells for item in self.stable_board
                                                      if item.outline_confirmed))
        self._save_runtime_state(view.spend)
        if self.base_spend is None and view.spend is not None:
            self.base_spend = view.spend
        if self.clue_scan is not None and monotonic() - self.clue_scan[0] > 1.5:
            self.clue_scan = None
        if self.candidate_pending is not None and monotonic() - self.candidate_pending > 1.2:
            self.candidate_pending = None
        if self.clue_scan is not None or self.candidate_pending is not None:
            return self.round_wait(wait_round_time=0.24)
        ready_to_continue = view.phase == 'public'
        if view.phase == 'buy':
            if self.maybe_open_pre_buy_clues(view, previous, captured_at):
                return self.round_wait(wait_round_time=0.24)
            ready_to_continue = self.handle_clue(view, previous, captured_at)
        if (view.phase != 'buy' or (ready_to_continue and self.pending_purchase is None)) and self.maybe_snipe(
            view, previous, captured_at,
        ):
            return self.round_wait(wait_round_time=0.24)
        if self.maybe_open_clues(view, previous, captured_at):
            return self.round_wait(wait_round_time=0.24)
        if view.phase == 'final':
            if freeze_final_board:
                self.final_anchors = FinalRoiAnchors(
                    view.round_no or self.last_round_no,
                    view.spend, view.balance, view.starting,
                    view.add, view.add_large, view.subtract, view.confirm, view.evidence,
                )
            self.handle_final(view, previous, captured_at)
        elif view.phase == 'clue':
            self.handle_clue(view, previous, captured_at)
        elif (view.phase == 'public' and self.limits.auto_actions and view.seconds is not None and view.seconds >= 8
              and previous is not None and previous.phase == 'public' and previous.round_no == view.round_no):
            round_no = view.round_no or self.last_round_no
            if round_no is not None and round_no not in self.checked_candidates:
                outline = red_outline(screenshot)
                self.checked_candidates.add(round_no)
                if outline and self.click(outline, captured_at):
                    self.candidate_pending = monotonic()
        if ready_to_continue and self.candidate_pending is None:
            self.maybe_continue(view, previous, captured_at)
        return self.round_wait(wait_round_time=0.04 if view.phase == 'final' else 0.24)

    def observe_highest_purchase(self, view: View, previous: View | None, now: float) -> None:
        if (self.highest_outline_offer is not None or view.phase != 'buy'
                or previous is None or previous.phase != 'buy' or view.round_no != previous.round_no
                or not view.purchases or previous.purchases):
            return
        bought = tuple(card for card in view.clue_cards if card.status == 'purchased')
        if len(bought) != 1 or (kind := special_clue_kind(bought[0].text)) is None:
            return
        earlier_card = next((card for card in previous.clue_cards if card.slot == bought[0].slot
                             and card.price is not None and clue_title_key(card.text) == clue_title_key(bought[0].text)), None)
        spend_before = previous.spend if previous.spend is not None else self.base_spend or 0
        if earlier_card is None or (view.spend is not None and not spend_before <= view.spend <= spend_before + earlier_card.price):
            return
        self.highest_outline_offer = HighestOutlineOffer('buy', view.round_no or self.last_round_no, earlier_card.price,
                                                         spend_before, self.stable_board or self.board, now,
                                                         bought[0].slot, kind=kind)

    def bind_highest_outline(self, view: View, board: tuple[BoardItem, ...], now: float) -> tuple[BoardItem, ...]:
        offer = self.highest_outline_offer
        if offer is None:
            return board
        round_no = view.round_no or self.last_round_no
        same_round = view.phase == offer.phase and round_no == offer.round_no
        # 购买确认后立即点「继续」会进入同回合 public；允许跨 buy→public 继续完成轮廓绑定。
        same_buy_public = offer.phase == 'buy' and view.phase == 'public' and round_no == offer.round_no
        following_buy = view.phase == 'buy' and offer.round_no is not None and round_no == offer.round_no + 1
        same_final = view.phase == 'final' and round_no == offer.round_no
        auction_just_ended = offer.phase == 'clue' and (following_buy or same_final)
        receipts = tuple(card for card in view.clue_cards if card.status == 'purchased') if same_round else ()
        matches_receipt = any(card.slot == offer.slot and special_clue_kind(card.text) == offer.kind
                              for card in receipts)
        candidate_item = revealed_target_item(offer.board_before, board)
        spend_paid = view.spend == offer.spend_before + offer.price
        receipt_paid = (
            offer.phase == 'buy' and (
                (same_round and matches_receipt and (
                    offer.paid_at is not None
                    or (now - offer.sent_at >= 0.8 and candidate_item is not None)
                ))
                or (same_buy_public and offer.paid_at is not None)
            )
        )
        paid = (
            (spend_paid or receipt_paid)
            and (matches_receipt if (same_round and offer.phase == 'buy')
                 else (offer.phase == 'buy' and offer.paid_at is not None) or offer.price > 0 or offer.paid_at is not None)
        )
        bad_spend = (
            view.spend is not None
            and not (same_round and offer.phase == 'clue')
            and not (same_round and offer.phase == 'buy' and matches_receipt)
            and not (same_buy_public and offer.paid_at is not None and view.spend == offer.spend_before)
            and not (offer.spend_before <= view.spend <= offer.spend_before + offer.price)
        )
        if (not (same_round or same_buy_public or auction_just_ended) or now - offer.sent_at > 42
                or (offer.paid_at is not None and now - offer.paid_at > 5)
                or (receipts and not matches_receipt)
                or bad_spend):
            self.highest_outline_offer = None
            if offer.paid_at is not None:
                log.info('%s线索：扣费已确认，新增轮廓未能唯一确认',
                         '最高价值' if offer.kind == 'highest_value' else '最高品质')
            return board
        if not paid:
            self.highest_outline_offer = replace(offer, new_item=None)
            return board
        item = candidate_item
        if item is None or offer.new_item is None or item.visible_cells != offer.new_item.visible_cells:
            self.highest_outline_offer = replace(offer, paid_at=offer.paid_at or now, new_item=item)
            return board
        if offer.kind == 'highest_value':
            linked = replace(item, highest_value=True)
            labeled = tuple(linked if row == item else row for row in board)
            board_now = self.update_board(labeled)
            candidates = highest_value_candidates(linked, board_now, self.known_facts, self.catalog)
            item_ceiling = max((row.price for row in candidates), default=None)
            qualities = '/'.join(
                grade for grade in possible_highest_grades(board_now, self.known_facts)
                if any(row.grade == grade for row in candidates)
            )
            self.highest_outline_offer = None
            self.recorder.record_highest_binding(
                'highest_value', item.row, item.col, item.width, item.height, item.cells, qualities, item_ceiling,
            )
            extra_info = f'，候选品质 {qualities or "?"}，全局单件上限 {item_ceiling:,}' if item_ceiling else ''
            log.info('最高价值线索：扣费 %s，关联第 %d 行第 %d 列 %s%s',
                     f'{offer.price:,}', item.row + 1, item.col + 1,
                     f'{item.width}×{item.height} 共 {item.cells} 格' if item.cells else '轮廓', extra_info)
            return labeled
        linked = replace(item, highest_quality=True)
        labeled = tuple(linked if row == item else row for row in board)
        grades = possible_highest_grades(self.update_board(labeled), self.known_facts)
        candidates = highest_outline_candidates(linked, grades, self.catalog)
        self.highest_outline_offer = None
        if candidates:
            prices = tuple(row.price for row in candidates)
            qualities = '/'.join(grade for grade in grades if any(row.grade == grade for row in candidates))
            self.recorder.record_highest_binding(
                'highest_quality', item.row, item.col, item.width, item.height, item.cells, qualities, max(prices),
            )
            log.info('最高品质线索：扣费 %s，关联第 %d 行第 %d 列 %d×%d 共 %d 格，候选 %s 级 %s–%s',
                     f'{offer.price:,}', item.row + 1, item.col + 1, item.width, item.height, item.cells,
                     qualities, f'{min(prices):,}', f'{max(prices):,}')
            return labeled
        log.info('最高品质线索：扣费 %s，新增 %d 格轮廓暂无匹配候选，沿用普通估价', f'{offer.price:,}', item.cells)
        return board

    def collect_evidence(self, evidence: Evidence, observations: set[Fact] | tuple[ParsedFact, ...],
                         board: tuple[BoardItem, ...], *, final: bool = False) -> Evidence:
        board_now = self.update_board(board) if board else self.board
        for obs in observations:
            if isinstance(obs, ParsedFact):
                fact, grouped, raw_token = obs.fact, obs.grouped, obs.raw_token
                source_text = obs.source_text
            else:
                fact, grouped, raw_token = obs, False, ''
                source_text = ''
            if reason := validate_fact(fact, self.catalog, board_now, self.known_facts):
                self.report(('invalid_fact', fact), '跳过异常线索：%s %s %s（%s）',
                            fact.group or fact.scope, METRIC_NAMES.get(fact.metric, fact.metric),
                            f'{fact.value:,}', reason)
                self.recorder.record_fact_anomaly('rejected', fact, raw_token or str(fact.value), reason)
                continue
            group = (fact.scope, fact.group, fact.metric)
            # Several individual-value clues can coexist. Independent single items are not summed here.
            if fact.metric == 'known_item':
                group = (fact.scope, str(fact.value), fact.metric)
            self.fact_history.setdefault(group, Counter())[fact.value] += 1
            if grouped:
                self.fact_grouped.setdefault(group, set()).add(fact.value)
            if raw_token:
                self.fact_raw_texts.setdefault(group, {}).setdefault(fact.value, set()).add(raw_token)
            self.recorder.record_fact_raw(group, fact.value, raw_token, grouped, source_text=source_text,
                                          screen_sequence=getattr(self, '_board_frame_sequence', None))

        facts = []
        for group_key, samples in sorted(self.fact_history.items()):
            scope, group, metric = group_key
            group_name = group if metric != 'known_item' else ''
            grouped_vals = self.fact_grouped.get(group_key, set())
            for low_val in sorted(list(samples)):
                high_val = low_val * 1000
                if (low_val not in grouped_vals and high_val in grouped_vals and high_val in samples
                        and validate_fact(Fact(scope, group_name, metric, high_val), self.catalog, board_now, ()) is None):
                    raw_pair = f'{low_val} vs {"/".join(sorted(self.fact_raw_texts.get(group_key, {}).get(high_val, set())))}'
                    self.report(
                        ('x1000_conflict', group_key, low_val),
                        'OCR千位冲突仲裁：%s %s，优先千位分组读数 %s（原始 %s），抑制 %s',
                        group_name or scope, METRIC_NAMES.get(metric, metric), f'{high_val:,}', raw_pair, f'{low_val:,}',
                    )
                    self.recorder.record_fact_anomaly(
                        'x1000_conflict', Fact(scope, group_name, metric, high_val), raw_pair,
                        f'采用千位分组读数 {high_val:,}',
                    )
                    samples[high_val] += samples.pop(low_val)
            # 随盘面新增已知藏品时，剔除已与盘面矛盾的历史误读投票。
            for val in list(samples):
                if invalid_reason := validate_fact(Fact(scope, group_name, metric, val), self.catalog, board_now, ()):
                    samples.pop(val, None)
                    self.recorder.record_fact_anomaly('invalidated_by_board', Fact(scope, group_name, metric, val), str(val), invalid_reason)
            common = samples.most_common(2)
            if not common:
                continue
            value, count = common[0]
            if len(common) > 1:
                self.recorder.record_fact_anomaly(
                    'oscillation', Fact(scope, group_name, metric, value),
                    f'{value}({count}) vs {common[1][0]}({common[1][1]})',
                    '同指标出现多值竞票',
                )
            if count >= 2 and (len(common) == 1 or count >= common[1][1] + 2):
                facts.append(Fact(scope, group_name, metric, value))
        known = tuple(facts)
        active_rival = getattr(self, 'rival_highest', None) if final else None
        live_early = (getattr(self, 'reconciled_live_count', 0) >= 15 and getattr(self.recorder, 'early_final', False))
        rb = getattr(self.recorder, 'rival_bids', ())
        live_jump = any((b['amount'] - a['amount']) >= 2 * BID_STEP for a, b in zip(rb, rb[1:]))
        board_cells_cnt = sum(item.cells or 0 for item in board_now)
        min_signal = EARLY_RIVAL_SIGNAL_MIN_BID if (live_early and (live_jump or board_cells_cnt < 65)) else RIVAL_SIGNAL_MIN_BID
        if self.board_value is None or (board_now, known) != (self.board, self.known_facts):
            for fact in known:
                if fact not in self.known_facts:
                    group = {'grade': f'{fact.group}级', 'size': f'{fact.group}格藏品',
                             'category': fact.group}.get(fact.scope, '盲盒')
                    if fact.metric in ('complete', 'attrs_revealed'):
                        log.info('已读线索：%s %s', group, METRIC_NAMES[fact.metric])
                    elif fact.metric == 'highest_grade':
                        log.info('已读线索：本场最高品质 %s级', fact.group)
                    else:
                        suffix = {'cells': '格', 'count': '件', 'max_cells': '格'}.get(fact.metric, '')
                        log.info('已读线索：%s %s %s%s', group, METRIC_NAMES[fact.metric], f'{fact.value:,}', suffix)
            old_means = self.board_value.category_means if self.board_value is not None else ()
            self.scenario_dist = simulate_board_scenarios(board_now, known, self.catalog)
            self.board_value = summarize_distribution(
                self.scenario_dist, rival_highest=active_rival,
                early_final=live_early, has_large_jump=live_jump,
            )
            self.reweighted_rival_highest = active_rival
            for line in self.board_value.category_means:
                if line in old_means:
                    continue
                if line.subtotal_confirmed:
                    log.info('品类小计：%s已全部揭示，归类 %d 件 × 均价 %s = %s', line.category, line.visible_count,
                             f'{line.average:,}', f'{line.visible_count * line.average:,}')
                else:
                    log.info('品类小计待确认：%s已全部揭示，已归类 %d 件，均价 %s', line.category, line.visible_count,
                             f'{line.average:,}')
            self.board, self.known_facts = board_now, known
        elif (final and getattr(self, 'scenario_dist', None) is not None
              and active_rival != getattr(self, 'reweighted_rival_highest', None)):
            previous_val = self.board_value
            updated_val = summarize_distribution(
                self.scenario_dist, rival_highest=active_rival,
                early_final=live_early, has_large_jump=live_jump,
            )
            self.board_value = updated_val
            self.reweighted_rival_highest = active_rival
            if (active_rival is not None and active_rival >= min_signal
                    and (updated_val.prediction != previous_val.prediction
                         or updated_val.bid_value != previous_val.bid_value)):
                log.info('对手出价信号：对手领先 %s，重加权后整盒预测 %s → %s，可计入报价 %s → %s',
                         f'{active_rival:,}', f'{previous_val.prediction:,}', f'{updated_val.prediction:,}',
                         f'{previous_val.bid_value:,}', f'{updated_val.bid_value:,}')
        if evidence.candidate_average is not None:
            self.candidate_average = evidence.candidate_average
        value = self.board_value
        return Evidence(
            display_range=evidence.display_range, candidate_average=self.candidate_average,
            board_low=value.low, board_prediction=value.prediction, whole_total=value.whole_total,
            board_bid_value=value.bid_value, board_supported_prediction=value.supported_prediction,
            final_bid_buffer_allowed=final and qualifies_for_final_bid_buffer(value),
            board_cells=value.cells,
        )

    def _observe_board_frame(self, current: tuple[BoardItem, ...], *, frame_id: int | None = None) -> None:
        """Record each screenshot once, independently of how often its board is merged."""
        observed = {item.visible_cells for item in current
                    if item.grade == 'Z' and item.revealed and item.exact_price is None}
        previous_frame = getattr(self, '_z_reveal_previous_frame', None)
        consecutive = frame_id is None or (previous_frame is not None and frame_id == previous_frame + 1)
        previous = getattr(self, '_z_reveal_previous', set()) if consecutive else set()
        self._z_reveal_confirmed = observed & previous
        self._z_reveal_previous = observed
        self._z_reveal_previous_frame = frame_id

    def update_board(self, current: tuple[BoardItem, ...]) -> tuple[BoardItem, ...]:
        merged = list(self.board)
        for item in current:
            occupied = set(item.visible_cells)
            prior = [old for old in merged if occupied.intersection(old.visible_cells)]
            if not item.outline_confirmed and any(old.outline_confirmed for old in prior):
                continue
            if any(old.outline_confirmed and occupied < set(old.visible_cells) for old in prior):
                continue
            if (item.grade == 'Z' and item.revealed and item.exact_price is None
                    and not getattr(self, '_restoring_board', False)
                    and item.visible_cells not in getattr(self, '_z_reveal_confirmed', set())):
                item = replace(item, revealed=False)
            if len(prior) == 1 and prior[0].visible_cells == item.visible_cells:
                old = prior[0]
                if old.highest_quality and not item.highest_quality:
                    item = replace(item, highest_quality=True)
                if old.highest_value and not item.highest_value:
                    item = replace(item, highest_value=True)
                same_grade = not item.grade or not old.grade or item.grade == old.grade
                if same_grade:
                    price = item.exact_price
                    if price is None and item.category in (None, old.category):
                        price = old.exact_price
                    item = replace(item, grade=item.grade or old.grade, category=item.category or old.category,
                                   revealed=item.revealed or old.revealed, exact_price=price)
            merged = [old for old in merged if old not in prior]
            merged.append(item)
        return close_enclosed_dashed_items(merged)

    def price_revealed_items(self, screenshot, items: tuple[BoardItem, ...]) -> tuple[BoardItem, ...]:
        prior = {item.visible_cells: item for item in self.board}
        checked: dict[tuple, tuple[int, str, str]] = {}
        updated = []
        for item in items:
            old = prior.get(item.visible_cells)
            matching_grade = old is not None and old.grade in (None, item.grade)
            if not item.revealed or item.grade is None or (matching_grade and old.exact_price is not None):
                updated.append(item)
                continue
            candidate = replace(item, category=old.category) if matching_grade and item.category is None else item
            embedder = getattr(getattr(self, 'local_ai', None), 'embedder', None)
            match = recognize_revealed(screenshot, candidate, extra_atlas=getattr(self, 'extra_atlas', None),
                                       embedder=embedder)
            if match is not None:
                value = (match.price, match.category, match.grade)
                checked[item.visible_cells] = value
                if self.revealed_observations.get(item.visible_cells) == value:
                    item = replace(item, grade=match.grade, category=match.category, exact_price=match.price)
                    log.info('图标定价：第 %d 行第 %d 列，%s级%s，%s', item.row + 1, item.col + 1,
                             match.grade, match.category, f'{match.price:,}')
                    if (data_dir := self._data_dir()) is not None:
                        import cv2
                        x = round(270 + item.col * 67.7)
                        y = round(240 + item.row * 67.8)
                        x2 = round(270 + (item.col + item.width) * 67.7) - 5
                        y2 = round(240 + (item.row + item.height) * 67.8) - 5
                        crop_dir = data_dir / 'crops' / f'board_{match.grade}_{match.category}_{item.width}x{item.height}_{match.price}'
                        crop_dir.mkdir(parents=True, exist_ok=True)
                        ok, buf = cv2.imencode('.png', cv2.cvtColor(screenshot[y:y2, x:x2], cv2.COLOR_RGB2BGR))
                        if ok:
                            (crop_dir / f'{self.recorder.stamp}_r{item.row}c{item.col}.png').write_bytes(buf.tobytes())
            updated.append(item)
        self.revealed_observations = checked
        return tuple(updated)

    def _display_forecast(self, view: View) -> tuple[ScenarioDistribution | None, BoardValue, Evidence]:
        """Cache the display-only simulation; the decision distribution is never changed."""
        raw = getattr(self, 'scenario_dist', None)
        board = self.board_value
        forecast = raw
        if raw is None:
            return forecast, board, view.evidence
        if raw.priced and raw.whole_value is None and board.whole_total is None:
            cached = getattr(self, 'report_forecast', None)
            if cached is None or cached[0] is not raw:
                forecast = simulate_board_scenarios(self.board, self.known_facts, self.catalog,
                                                     item_priors=load_item_priors())
                board = summarize_distribution(forecast)
                self.report_forecast = (raw, board, forecast)
            else:
                _, board, forecast = cached
        else:
            board = summarize_distribution(raw)
        evidence = replace(
            view.evidence, board_low=board.low, board_prediction=board.prediction,
            board_bid_value=board.bid_value, board_supported_prediction=board.supported_prediction,
            final_bid_buffer_allowed=qualifies_for_final_bid_buffer(board),
        )
        return forecast, board, evidence

    def _rival_display_prediction(self, view: View) -> int | None:
        self._rival_display_raw_prediction = None
        self._rival_display_r2_prediction = None
        self._rival_display_r2_used = False
        self._rival_display_upper = None
        raw, rival = getattr(self, 'scenario_dist', None), getattr(self, 'reweighted_rival_highest', None)
        if (view.phase != 'final' or raw is None or self.board_value is None or not rival
                or view.evidence.whole_total is not None):
            return None
        early = (getattr(self, 'reconciled_live_count', 0) >= 15
                 and getattr(self.recorder, 'early_final', False))
        bids = getattr(self.recorder, 'rival_bids', ())
        jump = any((b['amount'] - a['amount']) >= 2 * BID_STEP for a, b in zip(bids, bids[1:]))
        forecast, board, evidence = self._display_forecast(view)
        if forecast is None:
            return None
        base, r2_used = calibrated_display_prediction(evidence, board, forecast, self.known_facts,
                                                       getattr(self, 'local_ai', None),
                                                       risk_evidence=self._display_risk_evidence(view))
        if base is None:
            return None
        low = (view.evidence.estimate() or (0, 0))[0]
        result = rival_display_estimate(forecast, board, base, rival, early_final=early, has_large_jump=jump,
                                        display_floor=low)
        if result is None:
            return None
        prediction, self._rival_display_upper = result
        self._rival_display_r2_prediction = base
        self._rival_display_r2_used = r2_used
        raw_estimate = evidence.estimate()
        self._rival_display_raw_prediction = raw_estimate[1] if raw_estimate else None
        return prediction

    def _display_risk_evidence(self, view: View) -> Evidence:
        raw = getattr(self, 'scenario_dist', None)
        if view.phase != 'final' or not getattr(self, 'reweighted_rival_highest', None) or raw is None:
            return view.evidence
        risk = summarize_distribution(raw)
        return replace(view.evidence, board_low=risk.low, board_prediction=risk.prediction,
                       board_bid_value=risk.bid_value, board_supported_prediction=risk.supported_prediction,
                       final_bid_buffer_allowed=qualifies_for_final_bid_buffer(risk))

    def _record_round_observation(self, view: View, *, frozen_board: bool = False, reuse_hud: bool = False) -> None:
        frame = replace(view, round_no=view.round_no or self.last_round_no)
        state = (frame.round_no, view.phase, self.board, self.known_facts, view.evidence.display_range)
        stable = frozen_board or state == getattr(self, '_round_observation', None)
        self._round_observation = state
        self.recorder.record_round_state(frame, self.board, self.known_facts, self.hud_valuation,
                                         stable=stable, rival_signal_used=self.hud_rival_signal,
                                         scenario_dist=self.scenario_dist, reuse_hud=reuse_hud,
                                         rival_highest=self.rival_highest)

    def _record_hud_origin(self, view: View) -> None:
        frame = replace(view, round_no=view.round_no or self.last_round_no)
        self.recorder.record_hud_origin(
            frame, self.board, self.known_facts, self.hud_valuation,
            rival_signal_used=self.hud_rival_signal, rival_highest=self.rival_highest,
        )

    def report_valuation(self, view: View) -> None:
        board = self.board_value
        estimate = view.evidence.estimate()
        if board is None or estimate is None:
            self.hud_valuation = (HudSnapshot(low=estimate[0], prediction=estimate[1], raw_prediction=estimate[1])
                                  if estimate is not None else HudSnapshot())
            self.hud_rival_signal = False
            self._record_hud_origin(view)
            if view.phase != 'final':
                self._publish_hud(view, '等待读取估值')
            return
        posterior = self._rival_display_prediction(view)
        self.hud_rival_signal = posterior is not None
        forecast, forecast_board, forecast_evidence = self._display_forecast(view)
        display_prediction, calibrated = (posterior, self._rival_display_r2_used) if posterior is not None else calibrated_display_prediction(
            forecast_evidence, forecast_board, forecast, self.known_facts,
            getattr(self, 'local_ai', None), risk_evidence=self._display_risk_evidence(view),
        )
        display_estimate = (estimate[0], max(estimate[0], display_prediction
                                             if display_prediction is not None else estimate[1]))
        if view.phase == 'final' and view.evidence.whole_total is None:
            guard = self._repeat_guard()
            if guard:
                display_estimate = (estimate[0], max(estimate[0], min(display_estimate[1], guard[0])))
            elif (z_floor := missing_z_display_floor(getattr(self, 'scenario_dist', None), self.catalog)):
                display_estimate = (estimate[0], max(display_estimate[1], z_floor))
        upper = (self._rival_display_upper if posterior is not None
                 else max(display_estimate[1], forecast_board.upper or 0))
        upper = max(upper or 0, display_estimate[1])
        raw_forecast = forecast_evidence.estimate()
        z_count = sum(item.grade == 'Z' for item in self.board)
        facts = len(self.known_facts)
        self.hud_valuation = HudSnapshot(
            evidence_level=(evidence_level(self.board) if view.phase == 'final' else ''),
            candidate_prediction=(self._candidate_forecast(display_estimate[1], view)
                                  if view.phase == 'final' and view.evidence.whole_total is None else None),
            prediction=display_estimate[1], raw_prediction=raw_forecast[1] if raw_forecast else estimate[1],
            r2_prediction=self._rival_display_r2_prediction if posterior is not None else display_prediction,
            r2_used=calibrated, low=estimate[0], upper=upper, cells=board.cells, z_count=z_count, facts_count=facts,
        )
        self._record_hud_origin(view)
        if view.phase != 'final':
            self._publish_hud(view, '读取盘面与线索')
        revealed = sum(item.revealed for item in self.board)
        exact = sum(item.exact_price is not None for item in self.board)
        gray = sum(item.cells or 0 for item in self.board if item.grade is None)
        categories = tuple(sorted(Counter(item.category for item in self.board
                                          if item.outline_confirmed and item.cells is not None and item.category).items()))
        unknown_category = board.items - sum(count for _, count in categories)
        bid_value = view.evidence.bid_value()
        self.recorder.record_valuation_snapshot(
            view.phase, view.round_no or self.last_round_no, board, self.known_facts,
            exact_priced=exact, hud=self.hud_valuation, rival_signal_used=self.hud_rival_signal,
        )
        state = (board, revealed, exact, gray, categories, self.known_facts, display_estimate, bid_value)
        old = self.last_valuation_report
        if old == state:
            return
        previous_premium = old[0].premium_range if old else None
        previous_joint = old[0].premium_joint_range if old else None
        self.last_valuation_report = state
        grades = '，'.join(f'{grade}级{cells}格' for grade, cells in board.grade_cells) or '品质未揭示'
        groups = '，'.join(f'{name}{count}件' for name, count in categories) or '暂无'
        raw_label = (f'（原{format_hud_amount(self.hud_valuation.raw_prediction)} R2'
                     f'{" + 对手信号" if posterior is not None else ""}）') if calibrated else (
                         '（含对手信号）' if posterior is not None else '')
        log.info('【估价】预测 %s%s｜保守 %s｜较高 %s｜%d 格 %dZ（线索 %d 条）',
                 format_hud_amount(display_estimate[1]), raw_label, format_hud_amount(estimate[0]),
                 format_hud_amount(upper), board.cells, z_count, facts)
        _log_valuation_detail('估价：%d 件完整轮廓、%d 格（其中品质未知 %d 格），具体藏品图案 %d 件，已定价 %d 件，图鉴匹配 %d 件，虚线推断 %d 件（%s），线索 %d 条，已归类 %s，品类未确认 %d 件',
                 board.items, board.cells, gray, revealed, exact, board.priced, board.inferred, grades, facts, groups, unknown_category)
        _log_valuation_detail('估价：保守 %s，预测 %s，较高情形 %s，可计入报价 %s',
                              f'{estimate[0]:,}', f'{display_estimate[1]:,}', f'{upper:,}', f'{bid_value:,}')
        if calibrated:
            _log_valuation_detail('估价 R2 显示校准：原始预测 %s → 校准预测 %s',
                                  f'{self.hud_valuation.raw_prediction:,}', f'{display_estimate[1]:,}')
        if forecast_board.unseen_cell_value_median is not None and board.supported_prediction is not None:
            _log_valuation_detail('估价构成：未见格补估的情景中位数 %s，有盘面或价格依据的估值中位数 %s',
                     f'{forecast_board.unseen_cell_value_median:,}', f'{board.supported_prediction:,}')
        if view.evidence.final_bid_buffer_allowed:
            base_bid = replace(view.evidence, final_bid_buffer_allowed=False).bid_value()
            if base_bid is not None and bid_value > base_bid:
                _log_valuation_detail('终拍报价依据增加 %s，盘面已读 %d 格，已知品质至少占已读格的九成',
                         f'{bid_value - base_bid:,}', board.cells)
        if old is not None:
            earlier, old_revealed, old_exact, _, old_categories, old_facts, old_estimate, old_bid = old
            _log_valuation_detail('第%s回合 %s估价变化：完整轮廓 %+d 件，已读 %+d 格，已知品质 %+d 格，已归类 %+d 件，图案 %+d 件，'
                     '已定价 %+d 件，确认线索 %+d 条，整盒预测 %s → %s，报价依据 %s → %s',
                     view.round_no or self.last_round_no or '未识别',
                     {'buy': '线索购买', 'clue': '线索竞拍', 'public': '公共线索', 'final': '终拍'}.get(view.phase, '盘面'),
                     board.items - earlier.items, board.cells - earlier.cells,
                     sum(n for _, n in board.grade_cells) - sum(n for _, n in earlier.grade_cells),
                     sum(n for _, n in categories) - sum(n for _, n in old_categories),
                     revealed - old_revealed, exact - old_exact, facts - len(old_facts),
                     f'{old_estimate[1]:,}', f'{display_estimate[1]:,}', f'{old_bid:,}', f'{bid_value:,}')
        if board.premium_range is not None and board.premium_range != previous_premium:
            row, col, lower, higher = board.premium_range
            _log_valuation_detail('估价关键项：第 %d 行第 %d 列 Z 级候选 %s–%s，具体价格待揭示',
                     row + 1, col + 1, f'{lower:,}', f'{higher:,}')
        if board.premium_joint_range is not None and board.premium_joint_range != previous_joint:
            lower, higher = board.premium_joint_range
            _log_valuation_detail('估价关键项：多件未定价 Z 级联合情景 %s–%s，价差 %s',
                     f'{lower:,}', f'{higher:,}', f'{higher - lower:,}')

    def maybe_open_clues(self, view: View, previous: View | None, captured_at: float) -> bool:
        # 终拍可能随时被超价，不打开会遮挡报价按钮的线索面板。
        if view.phase == 'final' or not self.limits.auto_actions or not view.open_clues or view.seconds is None:
            return False
        if self.pending_adjustment is not None or self.pending_bid is not None:
            return False
        # 重启冷启动补偿：若局内已有投入但已知线索为空，只要倒计时充足立即打开一次「已有线索」补读。
        if (not getattr(self, 'fresh_match_started', False) and not self.scanned_clues
                and getattr(self, 'pending_purchase', None) is None
                and not self.known_facts and view.spend is not None and view.spend > 0
                and view.phase in ('buy', 'public', 'clue') and view.seconds >= 4):
            rec_key = ('recover',)
            if rec_key not in self.scanned_clues and self.click(view.open_clues, captured_at):
                self.scanned_clues.add(rec_key)
                self.clue_scan = monotonic(), 0
                log.info('检测到本局已投入 %s 但线索为空，主动打开「已有线索」补读', f'{view.spend:,}')
                return True
        if view.seconds < 8 or previous is None or previous.phase != view.phase:
            return False
        if not (view.phase == 'public' or (view.phase == 'buy' and self.purchase_confirmed
                                                      and view.continue_button is not None)):
            return False
        key = (view.phase, view.round_no or self.last_round_no or 0)
        if key in self.scanned_clues or not self.click(view.open_clues, captured_at):
            return False
        self.scanned_clues.add(key)
        self.clue_scan = monotonic(), 0
        return True

    def maybe_open_pre_buy_clues(self, view: View, previous: View | None, captured_at: float) -> bool:
        """每轮 buy 选卡决策前先扫一次「已有线索」，确保开局角色技能/系统赠送线索已并入 known_facts。"""
        if (view.phase != 'buy' or not self.limits.auto_actions or not view.open_clues
                or view.seconds is None or view.seconds < 10
                or self.bought or self.pending_purchase is not None or view.purchases
                or self.pending_adjustment is not None or self.pending_bid is not None):
            return False
        key = ('pre_buy', view.round_no or self.last_round_no or 0)
        if key in self.scanned_clues:
            return False
        if (previous is None or previous.phase != 'buy'
                or (view.round_no is not None and previous.round_no != view.round_no)):
            return True
        if not self.click(view.open_clues, captured_at):
            return False
        self.scanned_clues.add(key)
        self.clue_scan = monotonic(), 0
        log.info('第%s回合买卡前先扫描「已有线索」（倒计时 %s 秒）',
                 view.round_no or self.last_round_no or '未识别', view.seconds)
        return True

    def maybe_continue(self, view: View, previous: View | None, captured_at: float) -> None:
        offer = self.highest_outline_offer
        if view.phase == 'buy' and offer is not None and (view.seconds is None or view.seconds > 2):
            anchor = offer.paid_at or offer.sent_at
            hold_for_second_frame = offer.new_item is not None and captured_at - anchor < 3.2
            hold_for_paid = offer.paid_at is not None and captured_at - offer.paid_at < 1.5
            hold_for_initial = (view.seconds is None or view.seconds > 3) and captured_at - anchor < 1.8
            if hold_for_second_frame or hold_for_paid or hold_for_initial:
                return
        key = (view.phase, view.round_no or self.last_round_no or 0)
        if (view.phase not in ('buy', 'public') or key in self.continued_phases or view.continue_button is None
                or previous is None or previous.phase != view.phase or previous.round_no != view.round_no
                or previous.continue_button is None):
            return
        if self.click(view.continue_button, captured_at):
            self.continued_phases.add(key)
            log.info('%s已处理，点击继续', '线索购买' if view.phase == 'buy' else '公共线索')

    def update_phase(self, view: View) -> None:
        new_round = view.round_no is not None and view.round_no != self.last_round_no
        if (self.last_phase == 'clue' and (view.phase != 'clue' or new_round) and self.clue_offer
                and self.clue_bid_spend is not None and self.clue_settlement is None):
            self.clue_settlement = ClueSettlement(
                self.last_round_no, self.clue_offer, self.clue_bid_spend, self.clue_title,
                self.clue_action_id, self.unconfirmed_clue_offer,
            )
            self.clue_bid_spend = None
        if view.phase == 'buy' and (self.last_phase != 'buy' or new_round):
            self.bought = False
            self.purchase_confirmed = False
            self.pending_purchase = None
            self.clue_slot, self.clue_title, self.clue_offer = None, None, 0
            self.clue_action_id = None
            self.unconfirmed_clue_offer = None
            self.rejected_clue_price = 0
        elif view.phase == 'clue' and (self.last_phase != 'clue' or new_round):
            self.clue_slot, self.clue_title, self.clue_offer = None, None, 0
            self.clue_action_id = None
            self.unconfirmed_clue_offer = None
            self.rejected_clue_price = 0
        if view.round_no is not None:
            self.last_round_no = view.round_no
        if view.phase == 'final' and not self.final_started and self.final_round_no is None:
            self.final_round_no = view.round_no or self.last_round_no
        if view.phase != self.last_phase or new_round:
            self.clue_wait_started = None
        self.last_phase = view.phase
        self.final_started |= view.phase == 'final'

    def settle_clue_reservation(self, view: View, previous: View | None) -> None:
        pending = self.clue_settlement
        if (pending is None or previous is None or view.phase not in ('buy', 'public', 'final')
                or previous.phase != view.phase or previous.round_no != view.round_no
                or view.spend is None or view.spend != previous.spend or view.spend < pending.spend_before):
            return
        if view.phase == 'buy' and (not view.clues and not self.purchase_confirmed and not stable_purchase_receipt(view, previous)
                                    or (pending.round_no is not None and view.round_no is not None
                                        and view.round_no <= pending.round_no)):
            return
        charged = min(pending.offer, view.spend - pending.spend_before)
        if pending.title is not None and pending.offer > 0 and view.spend - pending.spend_before == pending.offer:
            self.revealed_hv_fields |= highest_value_reveal_fields(pending.title)
        released = pending.offer - charged
        self.clue_reserved = max(0, self.clue_reserved - released)
        self.clue_settlement = None
        remaining = max(0, self.limits.clue_budget - max(view.spend, (self.base_spend or 0) + self.clue_reserved))
        log.info('第%s回合 线索竞拍结算：%s，末次出价 %s，屏显新增投入 %s，计入该卡扣费 %s，释放预算 %s，线索预算剩 %s',
                 pending.round_no or '未识别', pending.title or '卡名未读到', f'{pending.offer:,}',
                 f'{view.spend - pending.spend_before:,}', f'{charged:,}', f'{released:,}', f'{remaining:,}')
        offer, action_id = pending.offer, pending.action_id
        previous_offer = pending.previous_offer
        if (previous_offer is not None and charged == previous_offer.previous_offer
                and previous_offer.previous_action_id is not None):
            self.recorder.reject_clue_action(action_id)
            offer, action_id = charged, previous_offer.previous_action_id
        elif previous_offer is not None and charged == offer:
            self.recorder.supersede_clue_action(previous_offer.previous_action_id)
        self.recorder.record_clue_settlement(
            'clue', pending.round_no, pending.title, offer, charged, offer - charged,
            self.board_value, self.known_facts, action_id=action_id, outcome='won' if charged == offer else 'lost',
        )

    def report_purchase_fee(self, view: View, previous: View | None, now: float) -> None:
        pending = self.pending_purchase
        if pending is None:
            return
        same_round = view.round_no is None or pending.round_no is None or view.round_no == pending.round_no
        receipt = same_round and view.phase == 'buy' and any(
            card.status == 'purchased' and (pending.slot is None or card.slot == pending.slot)
            and clue_title_key(card.text) == clue_title_key(pending.title) for card in view.clue_cards
        )
        if receipt:
            self.revealed_hv_fields |= highest_value_reveal_fields(pending.title)
        round_no = pending.round_no or view.round_no or self.last_round_no
        if pending.price == 0 and (receipt or self.purchase_confirmed):
            log.info('线索购买扣费：%s，免费', pending.title)
            self.recorder.record_clue_settlement('buy', round_no, pending.title,
                                                 0, 0, 0, self.board_value, self.known_facts,
                                                 action_id=pending.action_id, outcome='won')
        elif (same_round and previous is not None and previous.phase == view.phase and previous.round_no == view.round_no
              and pending.spend_before is not None and view.spend is not None and previous.spend == view.spend
              and view.spend == pending.spend_before + pending.price and pending.price > 0):
            paid = view.spend - pending.spend_before
            if same_round and paid == pending.price:
                self.revealed_hv_fields |= highest_value_reveal_fields(pending.title)
            log.info('线索购买扣费：%s，报价 %s，屏显投入 %s → %s（增加 %s）', pending.title,
                     f'{pending.price:,}', f'{pending.spend_before:,}', f'{view.spend:,}',
                     f'{paid:,}')
            self.recorder.record_clue_settlement('buy', round_no, pending.title, pending.price, paid, 0,
                                                 self.board_value, self.known_facts,
                                                 action_id=pending.action_id, outcome='won')
        elif now - pending.sent_at > 2.5 or view.phase in ('clue', 'final'):
            if self.purchase_confirmed:
                log.info('线索已购买，实扣未核对：%s，报价 %s',
                         pending.title, f'{pending.price:,}')
                self.recorder.record_clue_settlement(
                    'buy', round_no, pending.title, pending.price, None, None,
                    self.board_value, self.known_facts, action_id=pending.action_id, outcome='won',
                )
            else:
                log.info('线索购买扣费待核对：%s，报价 %s，未读到稳定的投入变化', pending.title, f'{pending.price:,}')
        else:
            return
        self.pending_purchase = None

    def report(self, state: tuple, message: str, *args) -> None:
        if state and state[0] == 'clue_dual_rank':
            if getattr(self, 'last_clue_dual_rank', None) != state:
                self.last_clue_dual_rank = state
                log.info(message, *args)
            return
        if self.last_report != state:
            self.last_report = state
            log.info(message, *args)

    def _close_auto_panel(self, view, captured_at, *, opening=False):
        # Input delivery alone does not prove that the game closed this overlay.
        # Never take ownership of panels opened manually.
        panel = '已有线索' if view.clue_panel else '候选详情'
        point = view.detail_close
        if not point:
            return False
        attempts = 0
        if not opening:
            pending = getattr(self, '_panel_close', None)
            if not pending or pending[:2] != (panel, point):
                return False
            _, _, sent, attempts, previous_frame = pending
            if attempts >= 3 or captured_at - sent > 8:
                self._panel_close = None
                return False
            self._panel_close = (panel, point, sent, attempts, self._board_frame_sequence)
            if previous_frame != self._board_frame_sequence - 1 or captured_at - sent < 1.2:
                return False
        if not self.click(point, captured_at):
            return False
        self._panel_close = (panel, point, captured_at, attempts + 1, self._board_frame_sequence)
        if attempts:
            log.info('%s仍可见，重试关闭（%d/2）', panel, attempts)
        return True

    def click(self, point: tuple[int, int], captured_at: float) -> bool:
        controller = self.ctx.controller
        if (not self.limits.auto_actions or monotonic() - captured_at > 0.9
                or not controller.game_win.is_win_active or controller.background_mode
                or self.ctx.run_context.is_context_pause or self.ctx.run_context.is_context_stop):
            return False
        return controller.click(Point(*point), press_time=0.03)

    def handle_bid_rejection(self, view: View, previous: View | None, captured_at: float) -> None:
        self.last_seen = monotonic()
        self.highest_outline_offer = None
        if self.pending_bid is not None and not self.pending_bid.rejected:
            self.rejected_final_price = max(self.rejected_final_price, self.pending_bid.amount)
            self.pending_bid = replace(self.pending_bid, rejected=True, sent_at=self.last_seen)
        if self.last_phase == 'clue' and self.unconfirmed_clue_offer is not None:
            earlier = self.unconfirmed_clue_offer
            self.recorder.reject_clue_action(self.clue_action_id)
            self.clue_action_id = earlier.previous_action_id
            self.rejected_clue_price = self.clue_offer
            self.clue_reserved -= self.clue_offer - earlier.previous_offer
            self.clue_offer = earlier.previous_offer
            self.unconfirmed_clue_offer = None
        if not self.bid_dialog_closed and view.detail_close is not None and self.click(view.detail_close, captured_at):
            self.bid_dialog_closed = True
            log.info('出价过低：已关闭提示，等待读取最新价格 %s', self._final_quote_tag(view))

    def report_clue_options(self, view: View, reasons: dict[int, str]) -> None:
        if not view.clue_cards:
            return
        round_no = view.round_no or self.last_round_no
        stage_key = view.phase, round_no
        first_report = self.last_clue_options is None or self.last_clue_options[:2] != stage_key
        cards = tuple((card.slot, clue_title_key(card.text), card.price, card.highest, card.status)
                      for card in view.clue_cards)
        state = (*stage_key, cards, tuple(sorted(reasons.items())))
        stable = state == self.pending_clue_options
        self.pending_clue_options = state
        if self.last_clue_options == state or (not first_report and not stable):
            return
        self.last_clue_options = state
        stage = '购买' if view.phase == 'buy' else '竞拍'
        round_label = f'第{round_no}回合' if round_no is not None else '回合未识别'
        log.info('%s 线索%s候选（共三张）', round_label, stage)
        for card in view.clue_cards:
            price = f'{card.price:,}' if card.price is not None else '未读到'
            highest = f'，当前最高 {card.highest:,}' if card.highest is not None else ''
            status = {'disabled': '卡片或按钮不可用', 'unreadable': '报价或按钮未确认',
                      'purchased': '已购买'}.get(card.status, '等待判断')
            log.info('线索候选 %d：%s，报价 %s%s。%s', card.slot + 1, card.text, price, highest,
                     reasons.get(card.slot, status))

    def assess_current_clue(self, title: str, visible: int) -> tuple[int, str, int | None]:
        return assess_clue(title, visible, self.board, self.known_facts, self.board_value,
                           self.catalog, self.limits.clue_budget)

    def _clue_bid_balance(self, view: View) -> int:
        unpaid = max(0, (self.base_spend or 0) + self.clue_reserved - (view.spend or 0))
        return max(0, (view.balance or 0) - unpaid)

    def handle_clue(self, view: View, previous: View | None, captured_at: float) -> bool:
        """Return whether the buy phase is ready for Continue."""
        if view.phase == 'buy' and self.pending_purchase is not None and not self.purchase_confirmed:
            pending = self.pending_purchase
            same_round = view.round_no is None or pending.round_no is None or view.round_no == pending.round_no
            paid = (pending.price > 0 and pending.spend_before is not None and view.spend is not None
                    and view.spend >= pending.spend_before + pending.price)
            if same_round and (view.purchases or paid):
                log.info('第%s回合 线索购买已确认：%s，报价 %s', view.round_no or self.last_round_no or '未识别',
                         pending.title, f'{pending.price:,}')
                self.purchase_confirmed = True
                self.report_purchase_fee(view, previous, captured_at)
            elif monotonic() - pending.sent_at > 2.5:
                log.warning('本轮线索购买未读回结果')
                self.pending_purchase = None
            return self.purchase_confirmed
        if view.phase == 'buy' and view.purchases and not self.bought:
            if not stable_purchase_receipt(view, previous):
                self.report_clue_options(view, {card.slot: '等待读齐本轮购买卡和购买结果'
                                                for card in view.clue_cards})
                return False
            self.bought = True
            self.purchase_confirmed = True
            slot, title = purchase_receipt(view)
            self.revealed_hv_fields |= highest_value_reveal_fields(title)
            log.info('第%s回合已读到第%d张线索的购买回执：%s，屏显总投入 %s',
                     view.round_no or self.last_round_no or '未识别', slot + 1, title,
                     f'{view.spend:,}' if view.spend is not None else '未读到')
        if view.phase == 'buy' and self.bought:
            self.report_clue_options(view, {row.slot: '已买这张线索' if row.status == 'purchased' else
                                            '本轮购买额度已用完' for row in view.clue_cards})
            return self.purchase_confirmed
        if view.phase == 'clue' and self.unconfirmed_clue_offer is not None:
            pending = self.unconfirmed_clue_offer
            confirmed = any(row.slot == self.clue_slot and row.highest == self.clue_offer
                            for row in (*view.clue_cards, *view.clues))
            if confirmed:
                self.recorder.supersede_clue_action(pending.previous_action_id)
            if confirmed or monotonic() - pending.sent_at > 3:
                self.unconfirmed_clue_offer = None
        base = self.base_spend
        # The displayed total excludes the entry fee and updates when clue charges settle.
        remaining = self.limits.clue_budget - max(view.spend or 0, (base or 0) + self.clue_reserved)
        visible = self.board_value.cells if self.board_value is not None else 0
        eligible = tuple(row for row in view.clues if row.slot != self.clue_slot
                         or (row.price > self.rejected_clue_price and self.clue_title is not None
                             and clue_title_key(row.text) == clue_title_key(self.clue_title)))
        if self.clue_slot is None and view.clue_cards:
            cards_unreadable = len(view.clue_cards) < 3 or any(
                card.status == 'unreadable' or card.text == '未识别' for card in view.clue_cards
            )
            fade_in_waiting = (
                view.phase == 'clue'
                and len(view.clues) < 3
                and any(card.status == 'disabled' for card in view.clue_cards)
            )
            if cards_unreadable or fade_in_waiting:
                wait_key = (view.phase, view.round_no or self.last_round_no)
                if self.clue_wait_started is None or self.clue_wait_started[:2] != wait_key:
                    self.clue_wait_started = (*wait_key, monotonic())
                waited = monotonic() - self.clue_wait_started[2]
                max_wait = 1.8 if cards_unreadable else 1.0
                if waited < max_wait and (view.seconds is None or view.seconds >= 5):
                    self.report_clue_options(view, {
                        card.slot: '等待三张线索卡识别完整再作决策' for card in view.clue_cards
                    })
                    return False
        decision_cost = ENTRY_FEE + max(view.spend or 0, (base or 0) + self.clue_reserved)
        bid_balance = self._clue_bid_balance(view)
        bid_ceiling = min(bid_balance, self.limits.bid_limit or bid_balance)
        plan = select_clue_plan(
            view.clues, eligible, visible, self.board, self.known_facts, self.board_value,
            getattr(self, 'scenario_dist', None), self.catalog, remaining,
            self.limits.clue_budget, self.clue_slot, self.clue_offer, decision_cost=decision_cost,
            round_no=view.round_no or self.last_round_no, phase=view.phase,
            revealed_hv_fields=self.revealed_hv_fields,
            active_slots=frozenset(c.slot for c in view.clue_cards if c.highest),
            profit_floor=self.limits.profit, bid_ceiling=bid_ceiling, bid_balance=bid_balance,
        )
        assessments = plan.assessments
        price_limits = plan.price_limits
        priorities = plan.priorities
        clue = plan.chosen
        abandoned_old = None
        if (view.phase == 'clue' and self.clue_slot is not None and self.clue_offer > 0
                and self.unconfirmed_clue_offer is None and previous is not None
                and previous.phase == view.phase and previous.round_no == view.round_no):
            tracked_key = clue_title_key(self.clue_title) if self.clue_title is not None else None
            old_card = next(
                (c for c in view.clue_cards if c.slot == self.clue_slot
                 and (tracked_key is None or clue_title_key(c.text) == tracked_key)),
                None,
            )
            prev_card = next(
                (c for c in previous.clue_cards if c.slot == self.clue_slot
                 and (tracked_key is None or clue_title_key(c.text) == tracked_key)),
                None,
            )
            if (old_card is not None and prev_card is not None
                    and old_card.highest is not None and old_card.highest > self.clue_offer
                    and prev_card.highest == old_card.highest):
                old_clue = next((c for c in view.clues if c.slot == self.clue_slot), None)
                if old_clue is not None:
                    old_rej = clue_rejection(
                        old_clue, assessments[old_clue.text][0], price_limits.get(old_clue.text),
                        remaining, self.limits.clue_budget, self.clue_slot, self.clue_offer,
                    )
                    if old_rej in ('超过信息限价', '超过线索预算', '当前证据下无需购买'):
                        abandoned_old = old_card
                elif old_card.status == 'disabled' and old_card.price is not None:
                    probe = Clue(old_card.slot, old_card.text, old_card.price, (0, 0), old_card.highest)
                    probe_plan = select_clue_plan(
                        (probe,), (probe,), visible, self.board, self.known_facts, self.board_value,
                        getattr(self, 'scenario_dist', None), self.catalog, remaining,
                        self.limits.clue_budget, self.clue_slot, self.clue_offer, decision_cost=decision_cost,
                        round_no=view.round_no or self.last_round_no, phase=view.phase,
                        revealed_hv_fields=self.revealed_hv_fields,
                        active_slots=frozenset(c.slot for c in view.clue_cards if c.highest),
                        profit_floor=self.limits.profit, bid_ceiling=bid_ceiling, bid_balance=bid_balance,
                    )
                    old_rej = clue_rejection(
                        probe, probe_plan.assessments[probe.text][0], probe_plan.price_limits.get(probe.text),
                        remaining, self.limits.clue_budget, self.clue_slot, self.clue_offer,
                    )
                    if old_rej in ('超过信息限价', '超过线索预算', '当前证据下无需购买'):
                        abandoned_old = old_card
        if abandoned_old is not None:
            abandoned_offer = self.clue_offer
            abandoned_title = self.clue_title or abandoned_old.text
            abandoned_action_id, self.clue_action_id = self.clue_action_id, None
            charged = (min(abandoned_offer, view.spend - self.clue_bid_spend)
                       if (self.clue_bid_spend is not None and view.spend is not None
                           and previous is not None and view.spend == previous.spend
                           and view.spend >= self.clue_bid_spend) else None)
            self.clue_reserved = max(0, self.clue_reserved - abandoned_offer)
            self.clue_slot, self.clue_title, self.clue_offer = None, None, 0
            self.clue_bid_spend = None
            self.rejected_clue_price = 0
            if self.highest_outline_offer is not None and self.highest_outline_offer.phase == 'clue':
                self.highest_outline_offer = None
            remaining = self.limits.clue_budget - max(view.spend or 0, (base or 0) + self.clue_reserved)
            decision_cost = ENTRY_FEE + max(view.spend or 0, (base or 0) + self.clue_reserved)
            bid_balance = self._clue_bid_balance(view)
            bid_ceiling = min(bid_balance, self.limits.bid_limit or bid_balance)
            eligible = view.clues
            log.info('第%s回合 线索竞拍被超价，立即释放预算 %s（%s，原出价 %s，释放后可用 %s）',
                     view.round_no or self.last_round_no or '未识别', f'{abandoned_offer:,}',
                     abandoned_title, f'{abandoned_offer:,}', f'{remaining:,}')
            self.recorder.record_clue_settlement(
                'clue', view.round_no or self.last_round_no, abandoned_title,
                abandoned_offer, charged, abandoned_offer - charged if charged is not None else None,
                self.board_value, self.known_facts,
                action_id=abandoned_action_id, outcome='lost',
            )
            plan = select_clue_plan(
                view.clues, eligible, visible, self.board, self.known_facts, self.board_value,
                getattr(self, 'scenario_dist', None), self.catalog, remaining,
                self.limits.clue_budget, None, 0, decision_cost=decision_cost,
                round_no=view.round_no or self.last_round_no, phase=view.phase,
                revealed_hv_fields=self.revealed_hv_fields,
                active_slots=frozenset(c.slot for c in view.clue_cards if c.highest),
                profit_floor=self.limits.profit, bid_ceiling=bid_ceiling, bid_balance=bid_balance,
            )
            assessments = plan.assessments
            price_limits = plan.price_limits
            priorities = plan.priorities
            clue = plan.chosen
        shadow = record_recommendation(
            view.clues, self.board, self.known_facts, view.round_no or self.last_round_no,
            view.phase, remaining, self.limits.clue_budget, plan, eligible,
            self.clue_slot, self.clue_offer)
        # Hot reload may retain the previous plugin's Limits instance.
        enabled = getattr(self.limits, 'learned_clues', False) is True and self.clue_slot is None
        clue = select_guarded(plan.chosen, eligible, shadow, enabled)
        if shadow:
            shadow.update(mode='guarded' if enabled else 'shadow',
                          original_slot=plan.chosen.slot if plan.chosen else None,
                          changed=clue != plan.chosen)
        if plan.used_voi:
            voi_desc = ' > '.join(
                f'{entry["slot"] + 1}:{entry["kind"]}({entry["net_value"]:+,})'
                for entry in plan.voi_ranking
            )
            leg_desc = ' > '.join(
                f'{entry["slot"] + 1}:P{entry["priority"]}({entry["price"]:,})'
                for entry in plan.legacy_ranking
            )
            self.report(
                ('clue_dual_rank', view.phase, view.round_no,
                 tuple((c.slot, c.price, c.text, c.highest) for c in view.clues), voi_desc, leg_desc,
                 clue.slot if clue else None),
                '第%s回合 线索双排序 — VOI: [%s] | 规则: [%s]',
                view.round_no or '?', voi_desc, leg_desc,
            )
        old_offer_over_limit = (view.phase == 'clue' and self.clue_slot is not None and self.clue_offer > 0
                                and self.unconfirmed_clue_offer is None and previous is not None
                                and previous.phase == view.phase and previous.round_no == view.round_no
                                and any(old.slot == self.clue_slot and old.highest is not None
                                        and old.highest > self.clue_offer and old in previous.clues
                                        and old.price > price_limits.get(old.text, old.price) for old in eligible))
        reasons = {}
        for row in view.clues:
            priority, reason, _ = assessments[row.text]
            if row == clue:
                decision = ('模拟训练模型优选' if clue != plan.chosen else
                            '优先选择' if self.clue_slot is None else '继续跟拍')
            elif row == plan.chosen and clue != plan.chosen:
                decision = '原策略首选，模型选择了报价不更高的其他线索'
            elif row not in eligible:
                decision = '等待同一张线索刷新报价'
            else:
                rejected = clue_rejection(row, priority, price_limits.get(row.text), remaining,
                                          self.limits.clue_budget, self.clue_slot, self.clue_offer)
                decision = rejected or '本轮排序靠后'
                if rejected == '本轮在跟另一张线索' and old_offer_over_limit:
                    alternate_rejection = clue_rejection(row, priority, price_limits.get(row.text), remaining,
                                                        self.limits.clue_budget, None, 0)
                    decision = alternate_rejection or '旧卡已超信息限价，这张仍可点击，等待旧卡预留结算'
                if rejected is None and clue is not None:
                    if plan.used_voi and plan.sort_keys is not None:
                        differences = zip(
                            plan.sort_keys[row.slot], plan.sort_keys[clue.slot],
                            (
                                'VOI 未超过报价或不可建模',
                                'VOI 净值较低',
                                'VOI 绝对值较低',
                                '确定性口径优先于随机揭示',
                                '同净值同价下，本口竞得概率较低',
                                '可揭示件数较少',
                                '规则优先级较低',
                                '报价较高',
                                '同条件按卡位顺序',
                            ),
                        )
                    else:
                        differences = zip(clue_sort_key(row, priority), clue_sort_key(clue, priorities[clue.text]),
                                          ('补足估价的优先级较低', '能揭示的件数较少', '同优先级下报价较高', '同条件按卡位顺序'))
                    decision = next((msg for rank, selected, msg in differences if rank != selected), decision)
            reasons[row.slot] = f'{decision}（{reason}）'
        self.report_clue_options(view, reasons)
        extra_rankings = (
            {'voi': list(plan.voi_ranking), 'legacy': list(plan.legacy_ranking)}
            if plan.used_voi or plan.legacy_ranking
            else None
        )
        if extra_rankings is not None and shadow:
            extra_rankings['decision_model'] = shadow
        eligible_slots = tuple(candidate.slot for candidate in eligible)
        candidate_event = self.recorder.record_clue_round(
            replace(view, round_no=view.round_no or self.last_round_no), reasons,
            clue.slot if clue else None,
            self.board_value, self.known_facts, extra_rankings=extra_rankings, decision_state=lambda: {
                'board': [asdict(item) for item in self.board],
                'facts': [asdict(fact) for fact in self.known_facts],
                'balance': view.balance, 'bid_balance': bid_balance, 'bid_ceiling': bid_ceiling,
                'decision_cost': decision_cost,
                'remaining': remaining, 'tracked_slot': self.clue_slot, 'reserved': self.clue_offer,
                'eligible_slots': list(eligible_slots),
                'revealed_hv_fields': sorted(self.revealed_hv_fields),
            }, context_key=(self.board, self.known_facts, view.balance, bid_balance, bid_ceiling, decision_cost,
                            remaining, self.clue_slot, self.clue_offer, eligible_slots, self.revealed_hv_fields))
        if clue is None:
            if assessments and not any(priorities.values()):
                reasons = '、'.join(dict.fromkeys(reason for _, reason, _ in assessments.values()))
                self.report((view.phase, reasons), '跳过线索：%s', reasons)
            elif view.clues and self.clue_slot is None:
                self.report((view.phase, None, view.round_no,
                             tuple((c.slot, c.price, c.text, c.highest) for c in view.clues)),
                            '线索：没有符合选择规则和预算的项目')
            if view.phase != 'buy' or view.spend is None or len(view.clues) != 3 or previous is None:
                return False
            # A partially loaded or unreadable option list should keep waiting.
            choices = tuple((row.slot, clue_title_key(row.text), row.price) for row in view.clues)
            earlier = tuple((row.slot, clue_title_key(row.text), row.price) for row in previous.clues)
            return view.spend == previous.spend and choices == earlier
        reason = assessments[clue.text][1]
        kind = special_clue_kind(clue.text)
        self._publish_hud(view, f'推荐 {clue.text}')
        self.report((view.phase, clue.text, clue.price, reason), '线索建议：%s（%s），当前报价 %s',
                    clue.text, reason, f'{clue.price:,}')
        if (previous is None or previous.phase != view.phase or previous.round_no != view.round_no
                or (clue.price > 0 and (view.balance is None or view.balance < clue.price
                                       or (view.spend is None and not (view.phase == 'buy' and kind is not None))))
                or view.seconds is None or view.seconds <= 1):
            return False
        signature = (clue.slot, clue_title_key(clue.text), clue.price, clue.highest)
        if not any((old.slot, clue_title_key(old.text), old.price, old.highest) == signature for old in previous.clues):
            return False
        if not self.click(clue.button, captured_at):
            return False
        action_id = self.recorder.record_clue_action(
            replace(view, round_no=view.round_no or self.last_round_no), clue.slot, clue.text, clue.price,
            plan.voi_evals.get(clue.slot), candidate_event_sequence=candidate_event,
        )
        spend_before = view.spend if view.spend is not None else previous.spend
        if spend_before is None:
            spend_before = self.base_spend or 0
        if kind is not None:
            self.highest_outline_offer = HighestOutlineOffer(view.phase, view.round_no or self.last_round_no,
                                                             clue.price, spend_before, self.stable_board or self.board,
                                                             captured_at, clue.slot, kind=kind)
        else:
            self.highest_outline_offer = None
        if view.phase == 'buy':
            self.bought = True
            self.pending_purchase = PendingPurchase(
                clue.text, clue.price, spend_before if kind is not None else view.spend,
                monotonic(), view.round_no or self.last_round_no, clue.slot, action_id,
            )
            self.clue_reserved += clue.price
        else:
            if self.clue_offer == 0:
                self.clue_bid_spend = view.spend
            self.unconfirmed_clue_offer = PendingClueOffer(self.clue_offer, monotonic(), self.clue_action_id)
            self.clue_action_id = action_id
            self.clue_reserved += clue.price - self.clue_offer
            self.clue_slot, self.clue_title, self.clue_offer = clue.slot, clue.text, clue.price
        log.info('已点击线索：%s，屏显报价 %s', clue.text, f'{clue.price:,}')
        return False

    def maybe_snipe(self, view: View, previous: View | None, captured_at: float) -> bool:
        if view.phase not in ('buy', 'public', 'clue') or view.round_no not in (2, 3) or self.snipe_attempted:
            return False
        if view.snipe_button is None or view.snipe_cost is None:
            self.recorder.check_snipe(view, 'missing_button_or_fee')
            return False
        if (view.spend is None or view.balance is None or view.seconds is None
                or view.seconds <= 1 or previous is None):
            self.recorder.check_snipe(view, 'missing_funds_or_time')
            return False
        if (self.clue_settlement is not None or (view.phase == 'clue' and self.clue_offer)
                or self.highest_outline_offer is not None or self.board_value is None):
            self.recorder.check_snipe(view, 'pending_clue_or_board')
            return False
        if (view.phase, view.round_no, view.snipe_button, view.snipe_cost) != (
            previous.phase, previous.round_no, previous.snipe_button, previous.snipe_cost,
        ):
            self.recorder.check_snipe(view, 'unstable')
            return False
        private_wins = 0
        for row in self.recorder.clue_settlements:
            name = row.get('title') or ''
            if row.get('offer', 0) <= 0 or row.get('charged') != row['offer'] or row.get('outcome') not in (None, 'won'):
                continue
            if (special_clue_kind(name) is not None or clue_priority(name) >= 5
                    or (clue_reveal_count(name) >= 3 and ('轮廓' in name or '完整信息' in name))):
                private_wins += 1
        if not private_wins:
            self.recorder.check_snipe(view, 'no_private_advantage')
            return False

        value = self.board_value
        single, joint = value.premium_range, value.premium_joint_range
        has_large_spread = (single is not None and single[3] - single[2] >= 1_000_000
                            or joint is not None and joint[1] - joint[0] >= 1_000_000)
        cost = view.snipe_cost
        spend = max(view.spend, (self.base_spend or 0) + self.clue_reserved)
        total_spend = ENTRY_FEE + spend + cost
        ev_cap = self._final_bid_cap(view.evidence, total_spend, view.balance)
        bid_value = view.evidence.bid_value()
        exact_total = sum(item.exact_price or 0 for item in self.board)
        hard_value = max(bid_value or 0, view.evidence.whole_total or 0, exact_total)
        cap = min(ev_cap, hard_value - total_spend - SNIPE_MIN_PROFIT) if ev_cap is not None else None
        eligible = should_trigger_snipe(
            round_no=view.round_no, board_cells=value.cells, has_large_spread=has_large_spread,
            private_clue_wins=private_wins, bid_value=bid_value, ev_cap=cap,
            balance=view.balance, snipe_cost=cost, spend=spend,
            whole_total=view.evidence.whole_total, exact_total=exact_total,
        )
        self.recorder.check_snipe(view, 'eligible' if eligible else 'risk_limit',
                                  cells=value.cells, spread=has_large_spread, private_wins=private_wins,
                                  bid_value=bid_value, cap=cap, exact_total=exact_total, committed=spend)
        if not eligible:
            return False

        if not (self.limits.auto_actions and self.limits.auto_snipe):
            self._publish_hud(view, f'建议提前竞拍，费用 {format_hud_amount(cost)}')
            if self.last_snipe_advice != view.round_no:
                self.last_snipe_advice = view.round_no
                self.recorder.record_snipe('suggested', view.round_no, cost, cap)
                log.info('【建议提前竞拍】费用 %s，计费后限价 %s', format_hud_amount(cost), format_hud_amount(cap))
            return False
        if not self.click(view.snipe_button, captured_at):
            return False
        self.snipe_pending = PendingSnipe(view.round_no, cost, cap, spend, view.balance, monotonic())
        self.snipe_attempted = True
        self.recorder.record_snipe('opened', view.round_no, cost, cap)
        self._publish_hud(view, '核对提前竞拍费用')
        return True

    def handle_snipe_modal(self, view: View, previous: View | None, captured_at: float) -> None:
        if getattr(self, 'snipe_spend_floor', None) is not None or self.snipe_cancel_clicked:
            return
        pending = self.snipe_pending
        cost = view.snipe_modal_cost
        balance = view.balance if view.balance is not None else (pending.balance if pending else None)
        authorized = (
            pending is not None and self.limits.auto_actions and self.limits.auto_snipe
            and 0 <= captured_at - pending.opened_at <= 5 and cost == pending.cost
            and (view.spend is None or view.spend <= pending.spend)
            and balance is not None and balance >= pending.cap + pending.cost + ENTRY_FEE
        )
        if authorized:
            point = view.snipe_confirm_button
            if (point is None or previous is None or not previous.snipe_modal
                    or previous.snipe_modal_cost != cost or previous.snipe_confirm_button != point):
                return
            if self.click(point, captured_at):
                self.snipe_spend_floor = pending.spend + pending.cost
                self.snipe_bid_cap = pending.cap
                self.snipe_pending = None
                self.recorder.record_snipe('confirmed', pending.round_no, pending.cost, pending.cap)
                self._save_runtime_state(pending.spend)
                self.final_hud_cap = pending.cap
                self._publish_hud(replace(view, phase='final', seconds=None), '已确认提前竞拍，等待线索和终拍')
                log.info('触发信息优势提前竞拍，支付 %s，计费后限价 %s，等待附赠线索和终拍',
                         format_hud_amount(pending.cost), format_hud_amount(pending.cap))
        elif self.limits.auto_actions and view.snipe_cancel_button is not None and self.click(view.snipe_cancel_button, captured_at):
            self.snipe_pending = None
            self.snipe_cancel_clicked = True
            self.recorder.record_snipe('cancelled', pending.round_no if pending else self.last_round_no,
                                       cost, pending.cap if pending else None)
            log.info('提前竞拍已取消，弹窗费用 %s', format_hud_amount(cost))

    def _final_spend(self, view: View) -> int | None:
        if view.spend is None:
            return None
        return ENTRY_FEE + max(view.spend, getattr(self, 'snipe_spend_floor', None) or 0)

    def _candidate_forecast(self, baseline, view=None):
        dist = getattr(self, 'scenario_dist', None)
        if dist is None:
            return None
        source, previous, value = getattr(self, '_candidate_cache', (None, None, None))
        bounds = view.evidence.display_range if view else None
        signal = bid_signal(getattr(getattr(self, 'recorder', None), 'rival_bids', ()),
                            getattr(view, 'highest', None), getattr(view, 'leader_is_self', None),
                            getattr(view, 'seconds', None))
        key = (baseline, bounds, signal)
        if source is not dist or previous != key:
            try:
                value = band_price(dist, self.catalog, baseline, self.board)
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
                if not getattr(self, '_band_load_warned', False):
                    log.warning('试算数据不可用，继续使用主预测', exc_info=True)
                    self._band_load_warned = True
                value = None
            if value and view is not None:
                try:
                    value = adjust(value, self.board, dist, bounds, signal)
                except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
                    if not getattr(self, '_residual_warned', False):
                        log.warning('校正模型不可用，保留原试算', exc_info=True)
                        self._residual_warned = True
            if value == baseline:
                value = None
            self._candidate_cache = (dist, key, value)
        return value

    def _repeat_guard(self):
        dist = getattr(self, 'scenario_dist', None)
        cache = getattr(self, '_repeat_cache', None)
        if cache is None or cache[0] is not dist:
            self._repeat_cache = (dist, repeat_price_guard(dist))
        return self._repeat_cache[1]

    def _effective_final_cap(self, view: View, spend: int | None) -> int | None:
        cap = self._final_bid_cap(view.evidence, spend, view.balance)
        if cap and spend is not None and view.evidence.whole_total is None:
            guard = self._repeat_guard()
            if guard:
                cap = min(cap, max(0, guard[1] - max(ENTRY_FEE, spend) - self.limits.profit))
        snipe_cap = getattr(self, 'snipe_bid_cap', None)
        return min(cap, snipe_cap) if cap is not None and snipe_cap is not None else cap

    def _final_quote_tag(self, view: View) -> str:
        prediction = self.hud_valuation.prediction
        if getattr(self, '_live_view', None) is view and self._live_price:
            prediction = self._live_price
        if prediction is None and (estimate := view.evidence.estimate()) is not None:
            prediction = estimate[1]
        signal = ' 含对手信号' if self.hud_rival_signal else ''
        return f'[估 {format_hud_amount(prediction)}{signal}｜限 {format_hud_amount(self.final_hud_cap)}]'

    def report_final_wait(
        self, reason: str, view: View, target: int | None, *, can_confirm: bool = False,
    ) -> None:
        self.recorder.record_final_decision(reason, target, can_confirm=can_confirm)
        self._publish_hud(view, reason)
        state = (reason, view.highest, self.final_hud_cap)
        now = monotonic()
        if self.last_final_wait != state or now - self.last_final_wait_at >= 4.0:
            self.last_final_wait = state
            self.last_final_wait_at = now
            log.info('终拍等待：%s %s', reason, self._final_quote_tag(view))
            _log_valuation_detail('终拍等待明细：倒计时 %s，拟价 %s，目标 %s，榜单本人 %s，屏显剩余 %s',
                                  view.seconds, view.draft, target, view.own_offer, view.remaining)

    def reconcile_final_bid(self, sent: PendingBid, view: View, previous: View | None, now: float) -> bool:
        earlier = previous if previous is not None and previous.phase == 'final' else None
        remaining = view.remaining
        stable_count = remaining is not None and earlier is not None and earlier.remaining == remaining
        stable_own = view.own_offer is not None and earlier is not None and earlier.own_offer == view.own_offer
        elapsed = now - sent.sent_at
        own_accepted = stable_own and view.own_offer == sent.amount and view.own_offer != sent.own_before
        lost_count = remaining is not None and remaining < sent.remaining
        accepted_lead = (lost_count and view.leader_is_self is True and view.highest == sent.amount
                         and view.own_offer in (None, sent.amount))
        if own_accepted or accepted_lead or (stable_count and lost_count):
            self.pending_bid = None
            if lost_count and (stable_count or accepted_lead):
                self.final_remaining = min(self.final_remaining, remaining)
            if own_accepted or accepted_lead:
                self.own_highest = sent.amount
                self.recorder.record_bid_attempt(sent.amount, True)
                log.info('终拍已确认出价 %s，凭%s，剩 %d 次 %s', f'{sent.amount:,}',
                         '本人榜单报价' if own_accepted else '领先报价与扣次', self.final_remaining,
                         self._final_quote_tag(view))
            else:
                self.recorder.record_bid_attempt(sent.amount, True)
                log.info('终拍已确认扣次，拟提交 %s，屏显剩 %d 次，继续核对最新领先价 %s',
                         f'{sent.amount:,}', remaining, self._final_quote_tag(view))
            return True

        # Y3：独立累计 remaining 未变与 own_offer 未变命中数，抗单字段交替丢帧导致长期不重连。
        rem_unchanged = remaining is not None and remaining == sent.remaining
        own_unchanged = (view.own_offer is not None and view.own_offer < sent.amount
                         and (sent.own_before is None or view.own_offer == sent.own_before))
        rem_hits = 0 if lost_count else (sent.unchanged_rem_hits + (1 if rem_unchanged else 0))
        own_hits = 0 if view.own_offer == sent.amount else (sent.unchanged_own_hits + (1 if own_unchanged else 0))
        if rem_hits != sent.unchanged_rem_hits or own_hits != sent.unchanged_own_hits:
            sent = replace(sent, unchanged_rem_hits=rem_hits, unchanged_own_hits=own_hits)
            self.pending_bid = sent

        strict_overbid = (
            earlier is not None
            and view.highest is not None and earlier.highest is not None
            and view.highest > sent.amount and earlier.highest > sent.amount
        )
        rival_timeout = 0.65 if strict_overbid else 0.80
        two_frame_rival_over = (
            earlier is not None and elapsed >= rival_timeout
            and view.leader_is_self is False and earlier.leader_is_self is False
            and view.highest is not None and earlier.highest is not None
            and view.highest >= sent.amount and earlier.highest >= sent.amount
        )
        own_price_updated = view.own_offer == sent.amount or (earlier is not None and earlier.own_offer == sent.amount)
        two_frame_unchanged = (
            stable_count and remaining == sent.remaining
            and stable_own and view.own_offer < sent.amount
            and (sent.own_before is None or view.own_offer == sent.own_before)
        )
        accum_unchanged = (
            rem_hits >= 2 and own_hits >= 2
            and (remaining is None or remaining == sent.remaining)
            and (view.own_offer is None or own_unchanged)
        )
        rival_confirmed = two_frame_rival_over and (two_frame_unchanged or accum_unchanged)
        rejected_confirmed = sent.rejected and (
            (stable_count and remaining == sent.remaining)
            or (rem_hits >= 2 and (remaining is None or remaining == sent.remaining))
        )
        if not own_price_updated and (rejected_confirmed or rival_confirmed):
            self.pending_bid = None
            self.final_remaining = min(sent.remaining, self.final_remaining + 1)
            self.rejected_final_price = max(self.rejected_final_price, sent.amount)
            self.recorder.record_bid_attempt(sent.amount, False)
            log.info('终拍未生效：%s，%s，恢复本次预扣后剩 %d 次 %s', f'{sent.amount:,}',
                     '游戏提示出价过低' if sent.rejected else '榜单本人报价和屏显剩余次数均未变',
                     self.final_remaining, self._final_quote_tag(view))
            return True

        reason = '回执暂不明确，保留本次预扣并继续复核' if elapsed > 0.85 else '等待读回榜单报价和剩余次数'
        self.report_final_wait(reason, view, sent.amount)
        return False

    def _final_bid_cap(self, evidence: Evidence, spend: int | None, balance: int | None) -> int | None:
        """统一终拍限价计算，供当前帧与上一帧两帧校验共同调用（保留手工 bid_limit 优先）。"""
        cap = self.limits.cap(evidence, spend, balance)
        if (cap is None or self.limits.bid_limit > 0 or getattr(self, 'reconciled_live_count', 0) < 15
                or getattr(self, 'rival_model', None) is None or spend is None
                or balance is None or getattr(self, 'scenario_dist', None) is None):
            return cap
        rm = self.rival_model
        recorder_rh = self.recorder.rival_max_bid() if hasattr(self, 'recorder') else None
        rh = max(getattr(self, 'rival_highest', None) or 0, recorder_rh or 0) or None
        rh_rb = [b['amount'] for b in getattr(self.recorder, 'rival_bids', ())]
        if rh is not None and rh > (rh_rb[-1] if rh_rb else 0):
            rh_rb.append(rh)
        lj = any((b - a) >= 2 * BID_STEP for a, b in zip(rh_rb, rh_rb[1:]))
        eff_round = self.final_round_no or self.last_round_no
        early = bool(getattr(self.recorder, 'early_final', False)) or (eff_round is not None and eff_round < 4)
        estimate = evidence.estimate()
        r3_center = None
        r3_shift = 0.0
        r3_model = getattr(getattr(self, 'local_ai', None), 'rival_predictor', None)
        r3_meta = (getattr(getattr(self, 'local_ai', None), 'meta', None) or {}).get('r3_rival') or {}
        if r3_model is not None and r3_meta.get('live_switch_ready'):
            dist = self.scenario_dist
            probs = dist.weights / (float(dist.weights.sum()) or 1.0)
            p50_v = float(estimate[1]) if estimate else float(np.sum(dist.projected * probs))
            exp_z = float((dist.qualities == 'Z').sum(axis=1).dot(probs) + dist.unseen_z_count.dot(probs))
            s_share = float((dist.qualities == 'S').sum(axis=1).dot(probs)) / max(1.0, float(dist.items))
            occ = min(1.0, float(dist.cells + dist.non_z_missing.dot(probs)) / 120.0)
            r3_feat = np.array([float(np.log1p(p50_v / 1_000_000.0)), exp_z, s_share, occ, 1.0 if early else 0.0], dtype=np.float32)
            r3_center = r3_model.predict(r3_feat)
            r3_shift = 0.50
        ev_cap = ev_optimal_bid_cap(
            self.scenario_dist, spend, balance,
            profit_floor=self.limits.profit,
            rival_spends=rm['spend_quantiles'],
            rival_ratios=rm['ratio_quantiles'],
            rival_highest=rh,
            estimate_ceiling=estimate[1] if estimate else None,
            early_final=early,
            has_large_jump=lj,
            normal_ratio_quantiles=rm.get('normal_ratio_quantiles'),
            early_ratio_quantiles=rm.get('early_ratio_quantiles'),
            rival_ratio_center=r3_center,
            rival_ratio_shift=r3_shift,
        )
        return ev_cap if ev_cap is not None else cap

    def observe_final_rival(self, view: View, captured_at: float) -> bool:
        if view.highest is None or view.leader_is_self is not False or view.highest <= (self.rival_highest or 0):
            return False
        self.rival_highest = view.highest
        self.last_rival_raise_at = captured_at
        return True

    def _extra_quote(self, view, cap, spend):
        if (cap != 0 or self.limits.bid_limit or self.final_locked
                or getattr(self, '_extra_used', 0) >= 3 or self.final_remaining < 2
                or self.pending_bid is not None or view.leader_is_self is not False
                or view.evidence.whole_total is not None or self._repeat_guard()
                or getattr(self, 'snipe_bid_cap', None) is not None
                or not self.recorder.final_snapshots):
            return None
        frame = self.recorder.final_snapshots[-1]
        if (frame.get('highest'), frame.get('spend'), frame.get('seconds'), frame.get('remaining')) != (
                view.highest, spend, view.seconds, view.remaining):
            return None
        target = supplemental_quote(frame, self.limits.profit)
        estimate = view.evidence.estimate()
        if (not target or not estimate or estimate[1] < target + spend + self.limits.profit
                or (getattr(self, '_live_view', None) is view
                    and guarded_cap(target, self._live_price, spend, self.limits.profit) < target)):
            return None
        # Preserve the opportunity independently of whether the user allows
        # extra bids. A qualified quote is not proof the button was clickable.
        frame['supplemental_candidate'] = target
        frame['supplemental_ready'] = bool(view.confirm and view.draft == target and view.add)
        return target if self.limits.auto_actions and getattr(self.limits, 'supplemental_bid', False) is True else None

    def _apply_live_price(self, view, cap, spend):
        self._live_view, self._live_price = view, None
        estimator = getattr(self, '_live_estimator', None)
        if (estimator is None or not self.recorder.final_snapshots or view.evidence.whole_total is not None
                or (view.seconds or 0) <= 0):
            return cap
        frame = self.recorder.final_snapshots[-1]
        if (frame.get('seconds'), frame.get('highest')) != (view.seconds, view.highest):
            return cap
        result = estimator.poll(frame, self.recorder.fact_display_precision)
        if not result:
            return cap
        value = result['aa74']
        evidence = view.evidence
        if value < max(evidence.largest_item, sum(evidence.grade_totals.values()),
                       sum(evidence.category_totals.values())):
            return cap
        repeat = self._repeat_guard()
        if repeat:
            value = min(value, max(repeat[0], (evidence.estimate() or (0, 0))[0]))
        self._live_price = value
        guarded = guarded_cap(cap, value, spend)
        # Keep the original HUD and shadow features intact for paired replay.
        frame['live_price'] = dict(result, shown=value, original_cap=cap, cap=guarded)
        frame['cap'] = guarded
        return guarded

    def handle_final(self, view: View, previous: View | None, captured_at: float) -> None:
        last_capture = getattr(self, '_last_final_capture', None)
        fast = last_capture is not None and 0 < captured_at - last_capture <= 0.25
        self._last_final_capture = captured_at
        if view.seconds != 2:
            self._two_second_since = None
        elif getattr(self, '_two_second_since', None) is None:
            self._two_second_since = captured_at
        self.observe_final_rival(view, captured_at)
        # Clue auctions are settled by the final phase. Use actual spending, not the outstanding reservations.
        spend = self._final_spend(view)
        estimate = view.evidence.estimate()
        cap = self._effective_final_cap(view, spend)
        basis = view.evidence.bid_value()
        board_source = getattr(self, '_terminal_board_source', None)
        self.recorder.record_final_state(view, cap, basis, spend, self.board_value, self.board, self.known_facts,
                                         scenario_dist=getattr(self, 'scenario_dist', None),
                                         round_no=self.final_round_no or self.last_round_no,
                                         hud=self.hud_valuation, rival_signal_used=self.hud_rival_signal,
                                         screen_sequence=getattr(self, '_board_frame_sequence', None),
                                         board_source_sequence=board_source,
                                         observed_outlines=(tuple(item.visible_cells for item in self.visible_board
                                                                  if item.outline_confirmed)
                                                            if board_source is not None else None))
        previous_price = (getattr(self, '_live_price', None)
                          if getattr(self, '_live_view', None) is previous else None)
        original_cap = cap
        cap = self._apply_live_price(view, cap, spend)
        self.final_hud_cap = cap
        if self.final_hud_reason == '实验补价':
            self.final_hud_reason = '观望补偿' if cap == 0 else ''
        breakdown = (cap, basis, spend, self._live_price)
        if breakdown != self.last_bid_breakdown:
            self.last_bid_breakdown = breakdown
            self.final_hud_reason = ''
            ref_cap = self.limits.cap(view.evidence, spend, view.balance) if cap == 0 else None
            if cap == 0 and ref_cap is not None and ref_cap > 0:
                self.final_hud_reason = '观望补偿'
                recorder_rh = self.recorder.rival_max_bid() if hasattr(self, 'recorder') else None
                rh_val = max(getattr(self, 'rival_highest', None) or 0, recorder_rh or 0)
                rh_text = f'{rh_val:,}' if rh_val else '先验区'
                _log_valuation_detail('自动限价 0（对手 %s，风控封顶 %s，观望补偿）', rh_text, f'{ref_cap:,}')
            if cap is not None:
                _log_valuation_detail('自动限价 %s，计价 %s，实际费用 %s，预留利润 %s，风控预测 %s',
                                      cap, basis, spend, self.limits.profit, estimate[1] if estimate else None)
        prior_extra = getattr(self, '_extra_previous', None)
        extra = self._extra_quote(view, cap, spend) if original_cap == cap else None
        self._extra_previous = (view, extra) if extra else None
        if extra:
            snap = self.recorder.final_snapshots[-1]
            snap.update(base_cap=cap, cap=extra, supplemental_target=extra)
            cap = self.final_hud_cap = extra
            self.final_hud_reason = '实验补价'
        if (view.remaining is not None and previous is not None and previous.phase == 'final'
                and previous.remaining == view.remaining):
            self.final_remaining = min(self.final_remaining, view.remaining)
        sent = self.pending_bid
        if sent is not None and not self.reconcile_final_bid(sent, view, previous, captured_at):
            return
        own = view.highest if view.leader_is_self is True else view.own_offer
        if own is None:
            own = self.own_highest
        remaining = min(self.final_remaining, view.remaining) if view.remaining is not None else None
        target = next_bid(view.highest, view.starting, cap, remaining, own)
        bid_grid = view.highest or view.starting or STARTING_BID
        valid_draft = view.draft is not None and (view.draft - bid_grid) % BID_STEP == 0
        next_price = next_bid_price(view.highest, view.starting, own)
        if target is not None and target <= self.rejected_final_price:
            target = None
        window = final_bid_window(remaining or 0, target, cap)
        if self.recorder.final_snapshots:
            snapshot = self.recorder.final_snapshots[-1]
            snapshot['bid_window_seconds'] = window
            snapshot['confirmation_window'] = 1 <= view.seconds <= window if view.seconds is not None else None
        idle_reason = None
        if remaining == 0:
            idle_reason = '出价次数已用完，等待结算'
        elif self.final_hud_reason and not extra:
            idle_reason = 'EV 转观望吃补偿'
        elif next_price and cap is not None and next_price > cap:
            idle_reason = f'下一口 {format_hud_amount(next_price)} 超过限价，继续观望'
        elif cap is None:
            idle_reason = '等待读取估值、本局投入和余额'
        elif target is not None:
            self.report(('final_target', cap, target, remaining), '终拍：准备出价 %s，剩 %d 次，最后 %d 秒内提交 %s',
                        format_hud_amount(target), remaining, window, self._final_quote_tag(view))
        preparation = None
        rival_history = getattr(self.recorder, 'rival_bids', ())
        has_large_jump = (
            len(rival_history) >= 2
            and (rival_history[-1]['amount'] - rival_history[-2]['amount']) >= 3 * BID_STEP
        )
        if (target is None and view.leader_is_self is True and view.highest and remaining and cap is not None
                and self.preparation_failed_at != view.highest and view.draft is not None):
            preparation = final_prestep_target(
                view.highest, cap, view.draft, remaining, view.seconds, has_large_jump, view.add_large is not None,
            )
        aim = target if target is not None else preparation
        if self.pending_adjustment is not None:
            adjustment = self.pending_adjustment
            quote_changed = (previous is not None and previous.phase == 'final' and view.highest is not None
                             and adjustment.highest is not None and view.highest > adjustment.highest
                             and view.highest == previous.highest
                             and view.draft == previous.draft)
            rebased = quote_changed and (view.draft != adjustment.before or adjustment.preparing)
            elapsed_adj = monotonic() - adjustment.sent_at
            partial_resync = (
                valid_draft and previous is not None and previous.phase == 'final'
                and view.draft == previous.draft and view.draft != adjustment.before
                and elapsed_adj >= 0.75
            )
            if valid_draft and (view.draft == adjustment.expected or rebased):
                self.pending_adjustment = None
                log.info('拟出价调整已读回：%s → %s，倒计时 %s %s',
                         f'{adjustment.before:,}', f'{view.draft:,}', view.seconds, self._final_quote_tag(view))
            elif partial_resync:
                self.pending_adjustment = None
                log.info('拟出价多步调整部分生效：%s → %s（原目标 %s），按最新拟价继续对齐 %s',
                         f'{adjustment.before:,}', f'{view.draft:,}', f'{adjustment.expected:,}', self._final_quote_tag(view))
            elif adjustment.preparing and elapsed_adj > 1.5:
                self.pending_adjustment = None
                self.preparation_failed_at = adjustment.highest
                self.report_final_wait('领先时的拟价准备未读回，继续等最新报价', view, aim)
                return
            elif elapsed_adj > 2.5:
                self.pending_adjustment = None
                self.final_locked = True
                self.report_final_wait('拟价未读回，停止自动出价', view, target)
                log.warning('拟出价调整未能读回，本局停止自动出价 %s', self._final_quote_tag(view))
                return
            else:
                self.report_final_wait('等待调整后的金额', view, aim)
                return

        if self.final_locked:
            self.report_final_wait('本局自动出价已停止', view, target)
            return
        if aim is None:
            self.report_final_wait(idle_reason or ('当前领先' if view.leader_is_self else '没有可提交的目标价格'),
                                   view, target)
            return
        if not valid_draft or view.add is None:
            self.report_final_wait('拟出价或加价按钮未确认', view, target)
            return
        if view.highest and view.leader_is_self is None:
            self.report_final_wait('领先者未识别', view, target)
            return
        if view.remaining is None or view.seconds is None or view.seconds < 1 or previous is None:
            self.report_final_wait('剩余次数、倒计时或上一帧不可用', view, target)
            return
        if (previous.phase, previous.highest, previous.remaining, previous.leader_is_self) != (
            view.phase, view.highest, view.remaining, view.leader_is_self
        ):
            self.report_final_wait('等待最高价、领先者和剩余次数稳定', view, target)
            return
        previous_spend = self._final_spend(previous)
        previous_cap = self._effective_final_cap(previous, previous_spend)
        previous_cap = guarded_cap(previous_cap, previous_price, previous_spend)
        if extra:
            if (not prior_extra or prior_extra[0] is not previous or prior_extra[1] != extra or previous_cap != 0
                    or guarded_cap(extra, previous_price, previous_spend, self.limits.profit) < extra):
                self.report_final_wait('等待连续两帧确认补价条件', view, target)
                return
            previous_cap = extra
        previous_target = next_bid(previous.highest, previous.starting, previous_cap, remaining, own)
        if previous_cap is None or aim > previous_cap or (target is not None and previous_target != target):
            self.report_final_wait('上一帧限价或目标价格未确认', view, aim)
            return
        difference = aim - view.draft
        if difference:
            if view.seconds <= 1:
                self.report_final_wait('最后一秒不再调整金额', view, target)
                return
            if difference >= 4 * BID_STEP and view.add_large is not None:
                button = view.add_large
                step_delta = 4 * BID_STEP
                click_count = 1
            else:
                button = view.add if difference > 0 else view.subtract
                step_delta = BID_STEP if difference > 0 else -BID_STEP
                click_count = min(3, max(1, abs(difference) // BID_STEP))
                if difference > 0:
                    click_count = min(click_count, max(0, (previous_cap - view.draft) // BID_STEP))
            sent_clicks = 0
            if button is not None and click_count >= 1:
                for step_idx in range(click_count):
                    if step_idx > 0:
                        sleep(0.045)
                    if self.click(button, captured_at):
                        sent_clicks += 1
                    else:
                        break
            if sent_clicks > 0:
                expected = view.draft + sent_clicks * step_delta
                self.pending_adjustment = PendingAdjustment(view.draft, expected, view.highest, monotonic(), target is None)
                self.recorder.record_final_decision('调整拟价', aim)
                self._publish_hud(view, f'调整拟价至 {format_hud_amount(expected)}')
                log.info('%s拟出价：%s → %s（连击 %d），倒计时 %s %s', '领先时准备' if target is None else '已调整',
                         f'{view.draft:,}', f'{expected:,}', sent_clicks, view.seconds, self._final_quote_tag(view))
            else:
                self.report_final_wait('调整按钮不可用或点击被拦截', view, target)
        elif extra and view.seconds > 1:
            self.report_final_wait('补价仅在最后一秒确认', view, target)
        elif view.seconds > window:
            self.report_final_wait(f'等待进入最后 {window} 秒确认窗', view, target)
        elif (view.seconds == 2 and fast and window == 2 and target is not None
              and cap - target >= (2 * remaining - 1) * BID_STEP
              and captured_at - self._two_second_since < 0.45):
            self.report_final_wait('保留出价次数，等待其他对手跟价', view, target)
        elif (view.seconds == 3 and view.highest and view.leader_is_self is False
              and captured_at - self.last_rival_raise_at < 1.5):
            self.report_final_wait('对手刚抬价，短暂观望其他对手跟价', view, target)
        elif target is not None and remaining and view.confirm is not None and previous.confirm and previous.draft == target:
            if self.click(view.confirm, captured_at):
                if extra:
                    self.recorder.final_snapshots[-1]['supplemental_submitted'] = True
                    self._extra_used += 1
                    log.info('终拍实验补价：已提交 %s，已补 %d/3 次', target, self._extra_used)
                self.recorder.record_final_decision('点击确认', target, can_confirm=True, submitted=True)
                self.final_remaining = remaining - 1
                self.pending_bid = PendingBid(target, view.remaining, monotonic(), own_before=own)
                self._publish_hud(view, f'已提交 {format_hud_amount(target)}，等待回执')
                log.info('已点击确认出价，拟出价 %s，倒计时 %d，剩余最多 %d 次 %s',
                         f'{target:,}', view.seconds, self.final_remaining, self._final_quote_tag(view))
            else:
                self.report_final_wait('确认点击被拦截', view, target, can_confirm=True)
        else:
            self.report_final_wait('等待连续两帧确认金额和按钮，或点击被拦截', view, target)
