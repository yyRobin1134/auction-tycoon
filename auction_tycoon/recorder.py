from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from .board import BoardItem
from .facts import Fact
from .screen import ClueCard, View
from .settlement import SettlementSummary
from .strategy import Limits
from .valuation import BoardValue, ScenarioDistribution, summarize_scenario_distribution


class MatchRecorder:
    """自动记录单局拍卖的线索选择、扣费退款、盘面估价、终拍报价与结算结果。"""

    def __init__(self, limits: Limits) -> None:
        self.began_at = datetime.now()
        self.stamp = self.began_at.strftime('%Y%m%d_%H%M%S')
        self.limits = asdict(limits)
        self.clue_events: list[dict] = []
        self.clue_settlements: list[dict] = []
        self.final_snapshots: list[dict] = []
        self.our_bids: list[dict] = []
        self.rival_bids: list[dict] = []
        self.early_final = False
        self.fact_anomalies: list[dict] = []
        self.fact_raw_tokens: dict[str, dict[str, list[str]]] = {}
        self.valuation_history: list[dict] = []
        self.highest_bindings: list[dict] = []
        self.snipe_events: list[dict] = []
        self.settlement: dict | None = None
        self._last_clue_signature: tuple | None = None
        self._last_final_signature: tuple | None = None
        self._last_rival_highest: int | None = None
        self._last_val_sig: tuple | None = None
        self._seen_anomaly_keys: set[tuple] = set()
        self._written = False

    def record_fact_raw(self, group: tuple[str, str, str], value: int, raw_token: str, grouped: bool) -> None:
        key = '|'.join(group)
        bucket = self.fact_raw_tokens.setdefault(key, {})
        label = f'{raw_token}({"grouped" if grouped else "bare"})' if raw_token else str(value)
        tokens = bucket.setdefault(str(value), [])
        if label not in tokens and len(tokens) < 6:
            tokens.append(label)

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
    ) -> None:
        if board_value is None:
            return
        sig = (
            phase, round_no, board_value.items, board_value.cells, board_value.priced,
            exact_priced, board_value.prediction, display_prediction, board_value.bid_value, len(known_facts),
        )
        if sig == self._last_val_sig:
            return
        self._last_val_sig = sig
        summary = _valuation_summary(board_value, known_facts, exact_priced=exact_priced,
                                     display_prediction=display_prediction) or {}
        self.valuation_history.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'phase': phase,
            'round_no': round_no,
            'trigger': trigger,
            **summary,
        })

    def record_clue_round(
        self,
        view: View,
        reasons: dict[int, str],
        selected_slot: int | None,
        board_value: BoardValue | None,
        known_facts: tuple[Fact, ...],
        extra_rankings: dict[str, object] | None = None,
    ) -> None:
        if not view.clue_cards:
            return
        cards_sig = tuple((c.slot, c.text, c.price, c.highest, c.status) for c in view.clue_cards)
        sig = (view.phase, view.round_no, cards_sig, selected_slot, tuple(sorted(reasons.items())))
        if sig == self._last_clue_signature:
            return
        self._last_clue_signature = sig
        entry = {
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
        if extra_rankings:
            entry['extra_rankings'] = extra_rankings
        self.clue_events.append(entry)

    def record_clue_settlement(
        self,
        kind: str,
        round_no: int | None,
        title: str | None,
        offer: int,
        charged: int,
        released: int,
        board_value: BoardValue | None,
        known_facts: tuple[Fact, ...],
    ) -> None:
        self.clue_settlements.append({
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'kind': kind,
            'round_no': round_no,
            'title': title,
            'offer': offer,
            'charged': charged,
            'released': released,
            'valuation': _valuation_summary(board_value, known_facts),
        })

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
        sig = (view.highest, view.leader_is_self, view.remaining, cap, basis, spend,
               board_value.prediction if board_value else None, rival_max)
        if sig == self._last_final_signature:
            return
        self._last_final_signature = sig
        exact_cnt = sum(item.exact_price is not None for item in board)
        est = view.evidence.estimate()
        display_pred = est[1] if est is not None else None
        entry = {
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'round_no': effective_round,
            'early_final': self.early_final,
            'seconds': view.seconds,
            'highest': view.highest,
            'leader_is_self': view.leader_is_self,
            'own_offer': view.own_offer,
            'remaining': view.remaining,
            'spend': spend,
            'balance': view.balance,
            'cap': cap,
            'basis': basis,
            'display_range': list(view.evidence.display_range) if view.evidence.display_range else None,
            'valuation': _valuation_summary(board_value, known_facts, exact_priced=exact_cnt,
                                            display_prediction=display_pred),
            'scenario_summary': summarize_scenario_distribution(scenario_dist, rival_max),
            'rival_highest_seen': rival_max,
            'board': [asdict(item) for item in board],
            'facts': [asdict(fact) for fact in known_facts],
        }
        self.final_snapshots.append(entry)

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
            'began_at': self.began_at.isoformat(timespec='seconds'),
            'ended_at': datetime.now().isoformat(timespec='seconds'),
            'limits': self.limits,
            'clue_events': self.clue_events,
            'clue_settlements': self.clue_settlements,
            'valuation_history': self.valuation_history,
            'highest_bindings': self.highest_bindings,
            'snipe_events': self.snipe_events,
            'fact_anomalies': self.fact_anomalies,
            'fact_raw_tokens': self.fact_raw_tokens,
            'final_snapshots': self.final_snapshots,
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
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        summary_path = matches_dir / f'{self.stamp}_summary.md'
        summary_path.write_text(render_match_review(payload), encoding='utf-8')
        self._written = True
        return out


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
    if clue_settles:
        best_voi_by_title: dict[str, dict] = {}
        for ev in payload.get('clue_events') or []:
            for entry in (ev.get('extra_rankings') or {}).get('voi', ()):
                title_k = entry.get('text', '')
                prev_e = best_voi_by_title.get(title_k)
                if prev_e is None or entry.get('voi', 0) > prev_e.get('voi', 0):
                    best_voi_by_title[title_k] = entry
        for cs in clue_settles:
            title = cs.get('title') or '未知'
            charged = int(cs.get('charged') or 0)
            voi_info = best_voi_by_title.get(title)
            voi_str = f'VOI={voi_info["voi"]:,} / 实付净值={voi_info["voi"] - charged:+,}' if voi_info else 'VOI 未记录'
            lines.append(
                f'- 第{cs.get("round_no") or "?"}回合 {cs.get("kind")}：`{title}`，实扣 **{charged:,}**（出价 {cs.get("offer", 0):,}），{voi_str}'
            )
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
