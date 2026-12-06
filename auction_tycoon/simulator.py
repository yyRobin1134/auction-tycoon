from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .board import BoardItem
from .clue_policy import qualifies_for_final_bid_buffer
from .facts import Fact
from .strategy import BID_STEP, BOARD_CAPACITY, ENTRY_FEE, FINAL_BID_BUFFER, STARTING_BID, Evidence
from .valuation import (
    BoardValue, Collectible, ScenarioDistribution, rival_bid_likelihood, simulate_board_scenarios,
    summarize_distribution, weighted_percentile,
)
from .voi import RIVAL_RATIO_QUANTILES, RIVAL_SPEND_QUANTILES, VOI_BID_GRID


@dataclass(frozen=True)
class BacktestCase:
    """单局离线回测样本，兼顾完整盘面与仅摘要回放两种来源。"""
    name: str
    board: tuple[BoardItem, ...]
    facts: tuple[Fact, ...]
    display_range: tuple[int, int] | None
    spend: int
    balance: int
    actual: int
    outcome: str
    winner_spend: int | None
    rival_max_bid: int | None
    own_pnl: int | None
    board_value: BoardValue | None = None
    early_final: bool = False
    has_large_jump: bool = False


@dataclass(frozen=True)
class SimulationParams:
    """终拍报价策略参数组合。"""
    bid_percentile: float = 0.25
    spread_discount: float = 0.10
    profit: int = 500_000
    final_bid_buffer: int = FINAL_BID_BUFFER
    use_rival_signal: bool = False
    low_cov_p10_factor: float = 0.65
    use_ev_cap: bool = False
    ev_profit_floor: int = 500_000
    ev_max_tail_loss: int = 0
    normal_ratio_quantiles: tuple[float, ...] | None = None
    early_ratio_quantiles: tuple[float, ...] | None = None


@dataclass(frozen=True)
class BacktestCaseResult:
    """单局回测模拟结论。"""
    name: str
    grid_cap: int
    won: bool
    clear_price: int | None
    pnl: int | None
    prediction: int | None
    rel_error: float | None
    unsafe_overbid: bool


@dataclass(frozen=True)
class BacktestReport:
    """跨多局的离线利润回测汇总，以总利润为主、最大单局亏损与过拍数为约束。"""
    params: SimulationParams
    cases_evaluated: int
    total_profit: int
    wins: int
    win_rate: float
    max_loss: int
    unsafe_count: int
    mape: float | None
    per_case: tuple[BacktestCaseResult, ...]


def _parse_board(raw_board: list[dict]) -> tuple[BoardItem, ...]:
    items = []
    for row in raw_board:
        items.append(BoardItem(
            row['row'], row['col'], row.get('width'), row.get('height'), row.get('cells'),
            row.get('grade'), row.get('category'),
            tuple((int(c[0]), int(c[1])) for c in row.get('visible_cells', ())),
            outline_confirmed=bool(row.get('outline_confirmed', False)),
            revealed=bool(row.get('revealed', False)),
            exact_price=row.get('exact_price'),
            highest_quality=bool(row.get('highest_quality', False)),
            highest_value=bool(row.get('highest_value', False)),
        ))
    return tuple(items)


def _parse_facts(raw_facts: list[dict]) -> tuple[Fact, ...]:
    return tuple(Fact(row['scope'], row['group'], row['metric'], int(row['value'])) for row in raw_facts)


def load_backtest_cases(path: Path) -> tuple[BacktestCase, ...]:
    """加载整理好的回测样本集合（backtest_cases.json）。"""
    rows = json.loads(path.read_text(encoding='utf-8'))
    cases = []
    for row in rows:
        disp = tuple(row['display']) if row.get('display') else None
        raw_bv = row.get('board_value')
        bv = BoardValue(
            items=raw_bv['items'], cells=raw_bv['cells'], priced=raw_bv['priced'],
            grade_cells=tuple((g, int(c)) for g, c in raw_bv['grade_cells']),
            low=raw_bv['low'], prediction=raw_bv['prediction'], whole_total=raw_bv.get('whole_total'),
            bid_value=raw_bv.get('bid_value'), upper=raw_bv.get('upper'), inferred=raw_bv.get('inferred', 0),
            supported_prediction=raw_bv.get('supported_prediction'),
            premium_range=tuple(raw_bv['premium_range']) if raw_bv.get('premium_range') else None,
            premium_joint_range=tuple(raw_bv['premium_joint_range']) if raw_bv.get('premium_joint_range') else None,
        ) if raw_bv else None
        cases.append(BacktestCase(
            name=row['name'],
            board=_parse_board(row.get('board', [])),
            facts=_parse_facts(row.get('facts', [])),
            display_range=disp,
            spend=int(row.get('spend') or 0),
            balance=int(row.get('balance') or 20_000_000),
            actual=int(row['actual']),
            outcome=row.get('outcome', 'unknown'),
            winner_spend=row.get('winner_spend'),
            rival_max_bid=row.get('rival_max_bid'),
            own_pnl=row.get('own_pnl'),
            board_value=bv,
        ))
    return tuple(cases)


def load_recorded_matches(matches_dir: Path) -> tuple[BacktestCase, ...]:
    """从插件运行期自动记录的 matches/*.json 目录加载已完成结算的对局。"""
    if not matches_dir.is_dir():
        return ()
    cases = []
    for path in sorted(matches_dir.glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        settlement = data.get('settlement') or {}
        snaps = data.get('final_snapshots') or []
        if not settlement.get('ready') or not settlement.get('blind_box_value') or not snaps:
            continue
        final = snaps[-1]
        total_spend = int(final.get('spend') or ENTRY_FEE)
        clue_spend = max(0, total_spend - ENTRY_FEE)
        disp = tuple(final['display_range']) if final.get('display_range') else None
        rival_sum = data.get('rival_summary') or {}
        raw_rivals = [int(r['amount']) for r in (data.get('rival_bids') or []) if r.get('amount')]
        mono_rivals: list[int] = []
        for amt in raw_rivals:
            if not mono_rivals or amt > mono_rivals[-1]:
                mono_rivals.append(amt)
        large_jump = (any((b - a) >= 1_000_000 for a, b in zip(mono_rivals, mono_rivals[1:]))
                      if len(mono_rivals) >= 2 else bool(rival_sum.get('has_large_jump')))
        cases.append(BacktestCase(
            name=path.stem,
            board=_parse_board(final.get('board', [])),
            facts=_parse_facts(final.get('facts', [])),
            display_range=disp,
            spend=clue_spend,
            balance=int(final.get('balance') or 20_000_000),
            actual=int(settlement['blind_box_value']),
            outcome=str(settlement.get('outcome') or 'unknown'),
            winner_spend=settlement.get('winner_spend'),
            rival_max_bid=data.get('rival_max_bid'),
            own_pnl=settlement.get('own_pnl'),
            early_final=bool(rival_sum.get('early_final') or final.get('early_final')),
            has_large_jump=large_jump,
        ))
    return tuple(cases)


def _infer_rival_bid(case: BacktestCase, cost: int) -> int | None:
    if case.winner_spend is None:
        return case.rival_max_bid
    if case.outcome == 'won':
        return max(STARTING_BID, case.winner_spend - cost - BID_STEP)
    if case.rival_max_bid is not None:
        return case.rival_max_bid
    return round((case.winner_spend - ENTRY_FEE - 40_000) / 100_000) * 100_000


_ARCHIVE_NORMAL_RATIOS: tuple[float, ...] = (0.62, 0.66, 0.67, 0.69, 0.93, 0.98)
_ARCHIVE_EARLY_RATIOS: tuple[float, ...] = (0.64, 0.74, 0.84)


def fit_rival_distribution(
    cases: tuple[BacktestCase, ...],
    dataset_path: Path | None = None,
) -> dict[str, object]:
    """统计实盘及回测样本的对手终拍出价分位与分阶段条件出价比例 P(B_rival | V)，并检查实盘切换门槛 (>= 15)。"""
    spends: list[int] = []
    ratios: list[float] = []
    normal_ratios: list[float] = list(_ARCHIVE_NORMAL_RATIOS)
    early_ratios: list[float] = list(_ARCHIVE_EARLY_RATIOS)
    for case in cases:
        rival = _infer_rival_bid(case, ENTRY_FEE + case.spend)
        if rival and rival >= STARTING_BID:
            spends.append(int(rival))
            if case.actual > 0:
                r_val = round(rival / case.actual, 4)
                ratios.append(r_val)
                (early_ratios if case.early_final else normal_ratios).append(r_val)
    reconciled_live = 0
    if dataset_path is not None and dataset_path.is_file():
        for line in dataset_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get('reconciled', False):
                continue
            reconciled_live += 1
            actual = row.get('blind_box_value') or 0
            rival = row.get('rival_max_bid') or row.get('winner_spend')
            if rival and actual > 0:
                spends.append(int(rival))
                r_val = round(rival / actual, 4)
                ratios.append(r_val)
                (early_ratios if row.get('early_final') else normal_ratios).append(r_val)
    spends.sort()
    ratios.sort()
    q_grid = (0.15, 0.25, 0.40, 0.50, 0.65, 0.80, 0.90)
    if spends:
        qs = [round(float(np.quantile(spends, q))) for q in q_grid]
        r_qs = [round(float(np.quantile(ratios, q)), 4) for q in q_grid] if ratios else list(RIVAL_RATIO_QUANTILES)
    else:
        qs = [int(x) for x in RIVAL_SPEND_QUANTILES]
        r_qs = list(RIVAL_RATIO_QUANTILES)
    normal_qs = tuple(round(float(np.quantile(sorted(normal_ratios), q)), 4) for q in q_grid)
    early_qs = tuple(round(float(np.quantile(sorted(early_ratios), q)), 4) for q in q_grid)
    return {
        'sample_count': len(spends),
        'reconciled_live_count': reconciled_live,
        'sufficient_for_live_switch': reconciled_live >= 15,
        'spend_quantiles': tuple(qs),
        'ratio_quantiles': tuple(r_qs),
        'normal_ratio_quantiles': normal_qs,
        'early_ratio_quantiles': early_qs,
    }


def ev_optimal_bid_cap(
    dist: ScenarioDistribution | None,
    cost: int,
    balance: int,
    *,
    profit_floor: int = 500_000,
    max_tail_loss: int = 0,
    rival_spends: tuple[float, ...] = RIVAL_SPEND_QUANTILES,
    rival_ratios: tuple[float, ...] = RIVAL_RATIO_QUANTILES,
    rival_highest: int | None = None,
    estimate_ceiling: int | None = None,
    early_final: bool = False,
    has_large_jump: bool = False,
    normal_ratio_quantiles: tuple[float, ...] | None = None,
    early_ratio_quantiles: tuple[float, ...] | None = None,
    rival_ratio_center: float | None = None,
    rival_ratio_shift: float = 0.0,
) -> int | None:
    """结合 P(B_rival | V) 条件出价分布与 10% 尾部风险约束，计算最大化期望净收益的封顶价 c*。"""
    if dist is None:
        return None
    if dist.whole_value is not None:
        val = dist.whole_value.prediction or dist.whole_value.low
        return max(0, min(balance, val - cost - profit_floor))
    weights = dist.weights
    if (lik := rival_bid_likelihood(dist, rival_highest, early_final=early_final,
                                    has_large_jump=has_large_jump)) is not None:
        weights = weights * lik
    if weights.sum() <= 0:
        return None
    probs = weights / weights.sum()
    values = np.maximum(float(dist.floor), dist.projected)
    if estimate_ceiling is not None:
        values = np.minimum(values, float(estimate_ceiling))

    single_spread = dist.premium_range[3] - dist.premium_range[2] if dist.premium_range else 0
    joint_spread = dist.premium_joint_range[1] - dist.premium_joint_range[0] if dist.premium_joint_range else 0
    has_large_spread = max(single_spread, joint_spread) >= BID_STEP * 2
    sup_pct = 0.25
    if has_large_spread:
        coverage = min(1.0, dist.cells / max(1, dist.whole.get('cells', BOARD_CAPACITY)))
        sup_pct = max(0.05, sup_pct - 0.10 * coverage)

    supported = np.maximum(float(dist.floor), dist.supported)
    p10_sup = weighted_percentile(supported, weights, 0.10)
    p_sup = weighted_percentile(supported, weights, sup_pct)
    p10_val = weighted_percentile(values, weights, 0.10)
    p50_val = weighted_percentile(values, weights, 0.50)

    eff_p10_sup = p10_sup
    eff_p_sup = p_sup
    if dist.cells < 75 and dist.priced:
        # 48–75 格平滑衰减至纯支持集，消除 60 格台阶突降；<=48 格按覆盖率解绑 p10_sup 死锁。
        cov_t = float(np.clip((dist.cells - 25) / 22.0, 0.0, 1.0))
        low_cov_factor = 0.65 + (0.88 - 0.65) * cov_t
        decay = 1.0 if dist.cells <= 48 else (75 - dist.cells) / 27.0
        total_w = float(weights.sum()) or 1.0
        unseen_z_exp = float((dist.unseen_z_price * weights).sum() / total_w)
        proj_p10_target = round(max(0.0, p10_val - 0.5 * unseen_z_exp) * low_cov_factor)
        proj_psup_target = round(max(0.0, p10_val - 0.35 * unseen_z_exp) * low_cov_factor)
        eff_p10_sup = max(eff_p10_sup, p10_sup + round(decay * max(0, proj_p10_target - p10_sup)))
        eff_p_sup = max(eff_p_sup, p_sup + round(decay * max(0, proj_psup_target - p_sup)))
    if not has_large_spread and dist.cells >= 60 and dist.priced:
        # C1: 无大价差高覆盖确定性箱（>=60 格）温和纳入确定性非 Z 残差，解除纯 p10_sup 过保守压顶；
        # 大价差陷阱箱（如 23:18:20）仍严格锁死在纯支持集。
        xs = (60, 75, 90, 95, 102)
        nz_share = float(np.interp(dist.cells, xs, (0.70, 0.78, 0.85, 0.85, 0.96)))
        lo_pct = float(np.interp(dist.cells, xs, (0.10, 0.12, 0.13, 0.13, 0.18)))
        safe_nz = np.maximum(supported, values - dist.unseen_z_price)
        blended = supported + nz_share * (safe_nz - supported)
        b_lo = weighted_percentile(blended, weights, lo_pct)
        eff_p10_sup = max(eff_p10_sup, b_lo)
        eff_p_sup = max(eff_p_sup, b_lo + max(0, p_sup - p10_sup))

    hard_tail_limit = max(
        0,
        min(
            balance,
            eff_p10_sup - cost - profit_floor // 2 + max_tail_loss,
            eff_p_sup - cost - profit_floor + max(0, max_tail_loss),
            p50_val - cost - profit_floor,
        ),
    )

    if early_final and early_ratio_quantiles:
        cond_ratios = early_ratio_quantiles
    elif not early_final and normal_ratio_quantiles:
        cond_ratios = normal_ratio_quantiles
    else:
        cond_ratios = rival_ratios

    if rival_ratio_center is not None and rival_ratio_shift > 0:
        med_q = float(np.median(cond_ratios))
        center = float(np.clip(rival_ratio_center, 0.65, 1.35))
        scale = (1.0 - rival_ratio_shift) + rival_ratio_shift * (center / max(0.35, med_q))
        cond_ratios = tuple(float(np.clip(q * scale, 0.55, 1.48)) for q in cond_ratios)

    r_cond = np.clip(values[:, None] * np.asarray(cond_ratios, dtype=float)[None, :], STARTING_BID, 12_500_000.0)
    r_uncond = np.broadcast_to(np.asarray(rival_spends, dtype=float)[None, :], r_cond.shape)
    rivals = np.concatenate([r_cond, r_uncond], axis=1)
    if rival_highest is not None and rival_highest >= STARTING_BID:
        rivals = np.maximum(rivals, float(rival_highest))
    pass_comp = np.maximum(0.0, (rivals - values[:, None]) // 4.0)

    candidates = [int(cand) for cand in VOI_BID_GRID if 0 < int(cand) <= hard_tail_limit]
    if hard_tail_limit >= STARTING_BID:
        ht_int = int(hard_tail_limit)
        if ht_int not in candidates:
            candidates.append(ht_int)
        tail_floor = _grid_floor(ht_int)
        for step in range(tail_floor + 100_000, ht_int + 1, 100_000):
            if step not in candidates:
                candidates.append(step)
        candidates.sort()

    best_cap = 0
    best_ev = float(np.sum(probs[:, None] * (pass_comp - cost)) / rivals.shape[1])
    for c in candidates:
        # 赢牌实付按当前挡位估计（至多不超过 c），评估边际加价期望收益；仅当严格提升 EV 时才加档。
        pay = np.minimum(float(c), np.maximum(float(STARTING_BID), rivals))
        win_pnl = values[:, None] - pay - cost
        lose_pnl = pass_comp - cost
        won = float(c) >= rivals
        sc_ev = np.where(won, win_pnl, lose_pnl).mean(axis=1)
        ev = float(np.sum(probs * sc_ev))
        p10_win_pnl = weighted_percentile(values - c - cost, weights, 0.10)
        if p10_win_pnl < -max_tail_loss:
            continue
        if ev > best_ev + 1e-6:
            best_ev = ev
            best_cap = c
    if best_cap == 0 and (rival_highest is None or rival_highest <= 0):
        # 无人叫价的冷场局面保留起拍价试探捡漏，防止过早弃拍错失 60 万底价拍得。
        if balance >= STARTING_BID and p10_val - cost - profit_floor >= STARTING_BID:
            return STARTING_BID
    elif best_cap == 0 and rival_highest is not None and STARTING_BID <= rival_highest < hard_tail_limit:
        # 低位未超尾险封顶且 p10 显著盈余时，保留安全格点封顶防过早退场（33 局+15 局回测 unsafe=0）。
        next_bid_price = int(_grid_floor(rival_highest) + BID_STEP)
        c_safe = int(_grid_floor(min(balance, int(hard_tail_limit))))
        if (next_bid_price <= c_safe and balance >= next_bid_price
                and p10_val - c_safe - cost - profit_floor >= STARTING_BID):
            return c_safe
    return best_cap


def _grid_floor(cap: int) -> int:
    if cap < STARTING_BID:
        return 0
    return STARTING_BID + (cap - STARTING_BID) // BID_STEP * BID_STEP


def simulate_case(
    case: BacktestCase, catalog: tuple[Collectible, ...], params: SimulationParams = SimulationParams(),
    dist: ScenarioDistribution | None = None,
) -> BacktestCaseResult:
    """给定终拍策略参数，模拟单局出价上限、拍得成败与实际收益。"""
    cost = ENTRY_FEE + case.spend
    rival_high = _infer_rival_bid(case, cost) if params.use_rival_signal else None
    if dist is not None:
        bv = summarize_distribution(
            dist, bid_percentile=params.bid_percentile, spread_discount=params.spread_discount,
            rival_highest=rival_high, low_cov_p10_factor=params.low_cov_p10_factor,
            early_final=case.early_final, has_large_jump=case.has_large_jump,
        )
    elif case.board:
        built = simulate_board_scenarios(case.board, case.facts, catalog)
        bv = summarize_distribution(
            built, bid_percentile=params.bid_percentile, spread_discount=params.spread_discount,
            rival_highest=rival_high, low_cov_p10_factor=params.low_cov_p10_factor,
            early_final=case.early_final, has_large_jump=case.has_large_jump,
        )
    else:
        bv = case.board_value

    if bv is None:
        return BacktestCaseResult(case.name, 0, False, None, None, None, None, False)

    buffer_ok = qualifies_for_final_bid_buffer(bv)
    evidence = Evidence(
        display_range=case.display_range,
        board_low=bv.low,
        board_prediction=bv.prediction,
        board_bid_value=bv.bid_value,
        board_supported_prediction=bv.supported_prediction,
        whole_total=bv.whole_total,
        final_bid_buffer_allowed=buffer_ok,
        board_cells=bv.cells,
    )
    est = evidence.estimate()
    low_est, pred_est = est if est is not None else (bv.low, bv.prediction or bv.low)
    rel_err = abs(pred_est - case.actual) / case.actual if case.actual > 0 else None

    if bv.bid_value is not None:
        basis = min(pred_est, max(low_est, bv.bid_value))
        if buffer_ok and bv.supported_prediction is not None:
            sup = min(pred_est, bv.supported_prediction)
            basis += min(params.final_bid_buffer, max(0, sup - basis))
    else:
        basis = min(pred_est, low_est + BID_STEP)

    if params.use_ev_cap:
        ev_source = dist if dist is not None else (simulate_board_scenarios(case.board, case.facts, catalog) if case.board else None)
        ev_cap = ev_optimal_bid_cap(
            ev_source, cost, case.balance,
            profit_floor=params.ev_profit_floor,
            max_tail_loss=params.ev_max_tail_loss,
            rival_highest=rival_high,
            estimate_ceiling=pred_est,
            early_final=case.early_final,
            has_large_jump=case.has_large_jump,
            normal_ratio_quantiles=params.normal_ratio_quantiles,
            early_ratio_quantiles=params.early_ratio_quantiles,
        )
        cap = ev_cap if ev_cap is not None else max(0, min(case.balance, basis - cost - params.profit))
    else:
        cap = max(0, min(case.balance, basis - cost - params.profit))
    grid_cap = _grid_floor(cap)
    unsafe = grid_cap >= STARTING_BID and grid_cap > case.actual - cost

    if case.winner_spend is None or case.outcome not in ('won', 'lost', 'compensated'):
        return BacktestCaseResult(case.name, grid_cap, False, None, None, pred_est, rel_err, unsafe)

    if case.outcome == 'won':
        clear_ref = case.winner_spend - cost
        if grid_cap >= clear_ref:
            pnl = case.actual - cost - clear_ref
            return BacktestCaseResult(case.name, grid_cap, True, clear_ref, pnl, pred_est, rel_err, unsafe)
        return BacktestCaseResult(case.name, grid_cap, False, None, -cost, pred_est, rel_err, unsafe)

    rival_bid = case.rival_max_bid or round((case.winner_spend - ENTRY_FEE - 40_000) / 100_000) * 100_000
    needed = rival_bid + BID_STEP
    if grid_cap >= needed:
        pnl = case.actual - cost - needed
        return BacktestCaseResult(case.name, grid_cap, True, needed, pnl, pred_est, rel_err, unsafe)
    comp = max(0, (case.winner_spend - case.actual) // 4)
    return BacktestCaseResult(case.name, grid_cap, False, None, -cost + comp, pred_est, rel_err, unsafe)


def run_backtest(
    cases: tuple[BacktestCase, ...], catalog: tuple[Collectible, ...],
    params: SimulationParams = SimulationParams(),
    distributions: dict[str, ScenarioDistribution] | None = None,
) -> BacktestReport:
    """在回测样本集上运行参数配置并统计总利润、胜率、最大亏损与 MAPE。"""
    results = tuple(
        simulate_case(case, catalog, params, distributions.get(case.name) if distributions else None)
        for case in cases
    )
    pnls = [res.pnl for res in results if res.pnl is not None]
    errs = [res.rel_error for res in results if res.rel_error is not None]
    wins = sum(1 for res in results if res.won)
    evaluated = len(pnls)
    max_loss = abs(min(0, min(pnls))) if pnls else 0
    return BacktestReport(
        params=params,
        cases_evaluated=evaluated,
        total_profit=sum(pnls),
        wins=wins,
        win_rate=wins / evaluated if evaluated else 0.0,
        max_loss=max_loss,
        unsafe_count=sum(1 for res in results if res.unsafe_overbid),
        mape=mean(errs) if errs else None,
        per_case=results,
    )


def search_parameters(
    cases: tuple[BacktestCase, ...], catalog: tuple[Collectible, ...],
    grid: tuple[SimulationParams, ...],
) -> tuple[BacktestReport, ...]:
    """预计算一次盘面情景后批量搜索参数组合，按安全性与总利润排序返回。"""
    distributions = {
        case.name: simulate_board_scenarios(case.board, case.facts, catalog)
        for case in cases if case.board
    }
    reports = [run_backtest(cases, catalog, params, distributions) for params in grid]
    reports.sort(key=lambda rep: (rep.unsafe_count == 0, rep.total_profit, -rep.max_loss, -(rep.mape or 0.0)), reverse=True)
    return tuple(reports)


def compare_strategies(
    cases: tuple[BacktestCase, ...],
    catalog: tuple[Collectible, ...],
    dataset_path: Path | None = None,
) -> dict[str, object]:
    """并排评估基线限价与期望最优 c* 策略，并校验实盘对手样本门槛 (>= 15)。"""
    distributions = {
        case.name: simulate_board_scenarios(case.board, case.facts, catalog)
        for case in cases if case.board
    }
    rival_fit = fit_rival_distribution(cases, dataset_path)
    baseline = run_backtest(cases, catalog, SimulationParams(use_ev_cap=False), distributions)
    baseline_rival = run_backtest(cases, catalog, SimulationParams(use_ev_cap=False, use_rival_signal=True), distributions)
    ev_opt = run_backtest(
        cases, catalog,
        SimulationParams(
            use_ev_cap=True, use_rival_signal=True,
            normal_ratio_quantiles=rival_fit['normal_ratio_quantiles'],
            early_ratio_quantiles=rival_fit['early_ratio_quantiles'],
        ),
        distributions,
    )
    return {
        'baseline': baseline,
        'baseline_rival': baseline_rival,
        'ev_optimal': ev_opt,
        'rival_fit': rival_fit,
        'ev_live_ready': bool(rival_fit['sufficient_for_live_switch'] and ev_opt.unsafe_count == 0),
    }
