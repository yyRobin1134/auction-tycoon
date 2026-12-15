from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from itertools import combinations
import re

from .board import BoardItem
from .facts import (COMPLEMENT, Fact, clue_scope, clue_title_key, grade_reveal_details, highest_value_reveal_fields,
                    is_highest_complete_clue, is_highest_grade_question,
                    is_highest_shape_clue, is_highest_value_reveal_clue, match_max_cells_clue, parse_fact_detail,
                    question_metric, scoped_reveal)
from .strategy import BID_STEP, Clue, ENTRY_FEE, STARTING_BID, clue_reveal_count, scenario_bid_prices, scenario_rival_quotes
from .screen import CATEGORIES
from .valuation import (GRADE_ORDER, GRADE_PRIOR_COUNTS, SCENARIOS, Collectible, ScenarioDistribution,
                        complete_scope_dimensions, final_bid_tail_limit, matches, weighted_percentile)

# 18 局去重结算样本的对手获拍总支出分位。建模时先扣已知入场费得到报价。
RIVAL_SPEND_QUANTILES: tuple[float, ...] = (
    3_500_000.0, 3_800_000.0, 4_350_000.0, 5_550_000.0, 5_740_000.0, 6_050_000.0, 7_150_000.0,
)
RIVAL_QUOTE_QUANTILES = tuple(total - ENTRY_FEE for total in RIVAL_SPEND_QUANTILES)
RIVAL_RATIO_QUANTILES: tuple[float, ...] = (0.60, 0.69, 0.72, 0.84, 0.89, 1.15, 1.27)
VOI_LOSS_WEIGHT = 2.0
VOI_BID_GRID = np.concatenate(([0.0], np.arange(STARTING_BID, 12_600_000 + BID_STEP, BID_STEP, dtype=float)))
_NON_Z_GRADES = ('C', 'B', 'A', 'S')


@dataclass(frozen=True)
class VoiEvaluation:
    """竞拍 VOI 与独立估值分数。估值分数为绝对误差的预计减少量，可为负。"""
    title: str
    kind: str
    voi: int
    net_value: int
    reason: str
    supported: bool = True
    valuation_error_reduction: int | None = None
    forward_bonus: int = 0
    later_opportunities: int = 0


@dataclass(frozen=True)
class VoiContext:
    """单回合多张候选卡共用的场景收益矩阵与未见区分布缓存。"""
    values: np.ndarray
    weights: np.ndarray
    pnl: np.ndarray
    nz_cells_grade: np.ndarray
    nz_observed_cells: np.ndarray
    nz_avg_cells: np.ndarray
    nz_densities: dict[str, float]
    nz_grade_values: np.ndarray
    cat_cell_shares: Mapping[str, float]
    total_cell_weight: float
    cat_val_shares: Mapping[str, float]
    total_val_weight: float
    cat_grade_vals: Mapping[str, tuple[float, ...]]
    reveal_noises: tuple[np.ndarray, ...]
    cost: int
    profit_floor: int
    bid_ceiling: int
    catalog: tuple[Collectible, ...]

    @property
    def bid_choices(self) -> int:
        return int(np.searchsorted(VOI_BID_GRID, max(0, self.bid_ceiling), side='right'))

    @property
    def can_gain_from_bidding(self) -> bool:
        return bool(np.any((self.pnl[:, 1:self.bid_choices] > self.pnl[:, :1]) & (self.weights[:, None] > 0)))


def _is_highest_grade_query(line: str) -> bool:
    if '价值' in line or '占格' in line:
        return False
    clean = line.replace('?', '').replace('？', '').strip()
    return is_highest_grade_question(line) or ('最高品质' in clean and '为' in clean)


def _unclipped_values(dist: ScenarioDistribution) -> np.ndarray:
    """计算未做早盘覆盖率折减的场景全盘价值，准确反映首轮揭示线索消减的不确定度。"""
    if dist.whole_value is not None or not dist.priced or ('count' in dist.whole or 'cells' in dist.whole):
        return np.maximum(dist.floor, dist.projected)
    # accounted_value includes the selected axis's visible-only corrections.
    existing = np.maximum(dist.extra - dist.accounted_value, 0.0)
    unseen = np.maximum(dist.non_z_missing * dist.non_z_density + dist.unseen_z_price - existing, 0.0)
    return np.maximum(dist.floor, dist.modeled + unseen)


def _pnl_matrix(
    values: np.ndarray, cost: int,
    *, z_present: np.ndarray | None = None,
    rival_quotes: tuple[float, ...] = RIVAL_QUOTE_QUANTILES,
    rival_ratios: tuple[float, ...] = RIVAL_RATIO_QUANTILES,
) -> np.ndarray:
    """按整盒能否稳定跨过对手竞争上沿（5M–5.8M）评估期望收益矩阵，同时识别 Z 与高 S 右尾。"""
    ratios = np.asarray(rival_ratios, dtype=float)
    base_quotes = np.asarray(rival_quotes, dtype=float)
    r_cond = np.clip(values[:, None] * ratios[None, :], 0, 12_500_000.0)
    # 高价值右尾（>5.5M，无论来自 Z 还是多 S/高 S）都会吸引对手跟进到更高竞价走廊。
    right_tail_pressure = 1.0 + 0.06 * np.tanh((values - 5_500_000.0) / 1_200_000.0)
    if z_present is not None:
        right_tail_pressure = np.where(z_present, np.maximum(right_tail_pressure, 1.03), right_tail_pressure)
    r_uncond = np.clip(base_quotes[None, :] * right_tail_pressure[:, None], 0, 10_000_000.0)
    rivals = np.concatenate([r_cond, r_uncond], axis=1)
    quotes = scenario_rival_quotes(rivals)
    rival_total = quotes + np.where(quotes > 0, ENTRY_FEE, 0)
    pass_comp = np.maximum(0.0, (rival_total - values[:, None]) // 4.0)
    pay = scenario_bid_prices(rivals)
    win_raw = values[:, None] - pay - cost
    win_u = np.where(win_raw < -cost, -cost + VOI_LOSS_WEIGHT * (win_raw + cost), win_raw)
    lose_u = pass_comp - cost
    won = VOI_BID_GRID[:, None, None] >= pay[None, :, :]
    return np.where(won, win_u[None, :, :], lose_u[None, :, :]).mean(axis=2).T


def _non_z_composition(
    dist: ScenarioDistribution, catalog: tuple[Collectible, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], dict[str, float], float,
           dict[str, float], float, dict[str, tuple[float, ...]], np.ndarray, np.ndarray]:
    """为未见非 Z 占格抽样品质构成与单品质量方差，识别无 Z 高 S 右尾行情。"""
    nz_cat = dist.non_z_catalog or tuple(row for row in catalog if row.grade != 'Z'
                                         and row.grade not in dist.complete_grades)
    by_grade: dict[str, list[Collectible]] = defaultdict(list)
    cat_g_val: dict[str, list[float]] = {cat: [0.0] * len(_NON_Z_GRADES) for cat in CATEGORIES}
    for row in nz_cat:
        by_grade[row.grade].append(row)
        if row.grade in _NON_Z_GRADES and row.category in cat_g_val:
            cat_g_val[row.category][_NON_Z_GRADES.index(row.grade)] += row.price
    full_densities: dict[str, float] = {}
    for grade in _NON_Z_GRADES:
        rows = [row for row in catalog if row.grade == grade]
        full_densities[grade] = sum(row.price for row in rows) / sum(row.cells for row in rows) if rows else 0.0

    g_avg_cells: dict[str, float] = {}
    g_density: dict[str, float] = {}
    g_cell_w: dict[str, float] = {}
    cat_cells: dict[str, float] = defaultdict(float)
    cat_vals: dict[str, float] = defaultdict(float)
    tot_cw = tot_vw = 0.0
    for grade, rows in by_grade.items():
        avg_c = sum(row.cells for row in rows) / len(rows)
        avg_p = sum(row.price for row in rows) / len(rows)
        g_avg_cells[grade] = avg_c
        g_density[grade] = avg_p / avg_c
        g_weight = GRADE_PRIOR_COUNTS[grade]
        g_cell_w[grade] = g_weight * avg_c
        for row in rows:
            rw = g_weight / len(rows)
            cat_cells[row.category] += rw * row.cells
            cat_vals[row.category] += rw * row.price
            tot_cw += rw * row.cells
            tot_vw += rw * row.price

    alpha = np.array([max(0.25, g_cell_w.get(grade, 0.01) / 8.0) for grade in _NON_Z_GRADES], dtype=float)
    rng = np.random.default_rng(9201)
    mix = rng.dirichlet(alpha, size=SCENARIOS)
    if dist.complete_grades:
        mix[:, [grade in dist.complete_grades for grade in _NON_Z_GRADES]] = 0.0
        open_mix = mix.sum(axis=1, keepdims=True)
        np.divide(mix, open_mix, out=mix, where=open_mix > 0)
    nz_cells = dist.non_z_missing[:, None] * mix
    # 数量与占格线索只观察品质构成，不把未知的整盒填充量当作线索结果。
    nz_observed_cells = float(dist.non_z_missing.mean()) * mix
    dens_arr = np.array([g_density.get(grade, 0.0) for grade in _NON_Z_GRADES], dtype=float)
    # 局间同品质单品均价自身存在显著离散（尤其 S 级 15万–70万/件），使 S 级均价/总价线索对高 S 右尾灵敏。
    disp_sigma = np.array([0.15, 0.18, 0.22, 0.42], dtype=float)
    grade_price_mult = np.exp(rng.normal(0.0, disp_sigma, size=(SCENARIOS, len(_NON_Z_GRADES))) - 0.5 * disp_sigma ** 2)
    grade_price_mult = np.clip(grade_price_mult, 0.35, 2.5)
    nz_grade_values = nz_cells * dens_arr[None, :] * grade_price_mult
    base_mix = np.array([g_cell_w.get(grade, 0.01) for grade in _NON_Z_GRADES], dtype=float)
    base_mix /= max(float(base_mix.sum()), 1e-9)
    base_dens = float((base_mix * dens_arr).sum())
    delta_v = nz_grade_values.sum(axis=1) - dist.non_z_missing * base_dens
    avg_cells_arr = np.array([g_avg_cells.get(grade, 3.0) for grade in _NON_Z_GRADES], dtype=float)
    cat_grade_shares = {cat: tuple(vals) for cat, vals in cat_g_val.items()}
    return (nz_cells, nz_observed_cells, avg_cells_arr, full_densities, cat_cells, tot_cw,
            cat_vals, tot_vw, cat_grade_shares, delta_v, nz_grade_values)


def build_voi_context(dist: ScenarioDistribution, catalog: tuple[Collectible, ...],
                      cost: int = ENTRY_FEE + 12_000, *, profit_floor: int = 500_000,
                      bid_ceiling: int = int(VOI_BID_GRID[-1])) -> VoiContext:
    """构建本轮复用的 VOI 上下文，将多张线索的并行评估压缩到毫秒级。"""
    (nz_cells, nz_observed_cells, avg_cells, densities, cat_cells, tot_cw,
     cat_vals, tot_vw, cat_grade_vals, delta_v, nz_grade_values) = _non_z_composition(dist, catalog)
    base_values = _unclipped_values(dist)
    values = np.maximum(float(dist.floor), base_values + delta_v)
    seen_z = (dist.qualities == 'Z').any(axis=1) if dist.qualities.shape[1] else np.zeros(len(values), dtype=bool)
    z_present = seen_z | (dist.unseen_z_count > 0)
    pnl = _pnl_matrix(values, cost, z_present=z_present)
    reveal_noises = tuple(np.random.default_rng(seed).standard_normal(SCENARIOS) for seed in range(9301, 9309))
    return VoiContext(
        values=values,
        weights=dist.weights,
        pnl=pnl,
        nz_cells_grade=nz_cells,
        nz_observed_cells=nz_observed_cells,
        nz_avg_cells=avg_cells,
        nz_densities=densities,
        nz_grade_values=nz_grade_values,
        cat_cell_shares=cat_cells,
        total_cell_weight=tot_cw,
        cat_val_shares=cat_vals,
        total_val_weight=tot_vw,
        cat_grade_vals=cat_grade_vals,
        reveal_noises=reveal_noises,
        cost=cost,
        profit_floor=profit_floor,
        bid_ceiling=bid_ceiling,
        catalog=catalog,
    )


def _partition_groups(
    keys: Iterable, *, random_answers: bool,
) -> list[tuple[object, np.ndarray, np.ndarray]]:
    buckets: dict[object, list[tuple[int, float]]] = defaultdict(list)
    for idx, key in enumerate(keys):
        if random_answers:
            for answer, count in Counter(key).items():
                buckets[answer].append((idx, count / len(key)))
        else:
            buckets[key].append((idx, 1.0))
    return [(key, np.fromiter((idx for idx, _ in members), dtype=int),
             np.fromiter((probability for _, probability in members), dtype=float))
            for key, members in buckets.items()]


def _eval_partition_cv(
    context: VoiContext, keys: list[object], n_folds: int = 4,
    *, full_outline: ScenarioDistribution | None = None, bid_ceiling: int | None = None,
    pooled_bid_weight: float = 0.0, random_answers: bool = False,
) -> int:
    """采用分层 K 折交叉验证评估分组决策增益，消除小样本桶选档位造成的过拟合虚高。"""
    weights = context.weights
    total_w = float(weights.sum())
    if total_w <= 0:
        return 0
    groups = _partition_groups(keys, random_answers=random_answers)
    if len(groups) <= 1 and full_outline is None:
        return 0
    pnl = context.pnl
    folds = np.arange(len(context.values)) % n_folds
    base_cv = after_cv = 0.0
    ceiling_choices = context.bid_choices
    if bid_ceiling is not None:
        ceiling_choices = min(ceiling_choices, int(np.searchsorted(VOI_BID_GRID, max(0, bid_ceiling), side='right')))
    if ceiling_choices <= 1:
        return 0
    if full_outline is not None:
        occupied = (np.maximum(full_outline.used_cells, full_outline.cells) + full_outline.accounted_cells
                    + full_outline.non_z_missing + full_outline.unseen_z_cells)
        projected = np.maximum(float(full_outline.floor), full_outline.projected)

    def bid_choices(train_weights: np.ndarray, coverage: int) -> int:
        if full_outline is None:
            return ceiling_choices
        cap = final_bid_tail_limit(full_outline, train_weights, projected, context.cost, context.bid_ceiling,
                                   context.profit_floor, 0, coverage_cells=coverage)
        return min(ceiling_choices, int(np.searchsorted(VOI_BID_GRID, max(0, cap), side='right')))

    for fold in range(n_folds):
        val_mask = folds == fold
        tr_mask = ~val_mask
        w_tr = weights * tr_mask
        w_val = weights * val_mask
        tr_sum = float(w_tr.sum())
        if tr_sum <= 0 or float(w_val.sum()) <= 0:
            continue
        before_choices = bid_choices(w_tr, full_outline.cells if full_outline is not None else 0)
        pooled_pnl = w_tr @ pnl[:, :before_choices]
        b0 = int(np.argmax(pooled_pnl))
        base_cv += float(w_val @ pnl[:, b0])
        for key, arr, probability in groups:
            g_tr = w_tr[arr] * probability
            g_val = w_val[arr] * probability
            if float(g_val.sum()) <= 0:
                continue
            bg = b0
            group_weight = float(g_tr.sum())
            if (not random_answers or key is not None) and group_weight >= tr_sum * 0.05:
                after_choices = before_choices
                if full_outline is not None:
                    post_weights = np.zeros_like(w_tr)
                    post_weights[arr] = g_tr
                    coverage = weighted_percentile(occupied, post_weights, 0.50)
                    # The hypothetical coverage changes while the supporting board stays frozen.
                    after_choices = max(before_choices, bid_choices(post_weights, coverage))
                group_pnl = g_tr @ pnl[arr, :after_choices]
                if pooled_bid_weight:
                    # 适度收缩品质数量、占格桶的经验收益，减少对相邻档位的过度拟合。
                    group_pnl[:before_choices] += pooled_bid_weight * group_weight / tr_sum * pooled_pnl
                bg = int(np.argmax(group_pnl))
            after_cv += float(g_val @ pnl[arr, bg])
    return round(max(0.0, (after_cv - base_cv) / total_w))


def _valuation_gain_cv(context: VoiContext, keys: list[object]) -> int:
    """Score the held-out absolute error of the prior and answer-conditioned scenario medians."""
    multiple_draws = isinstance(keys[0], list)
    # A shopper learns the answer, and the identity of the model's simulated draw remains latent.
    groups = _partition_groups(zip(*keys) if multiple_draws else keys, random_answers=multiple_draws)
    if len(groups) <= 1:
        return 0
    weights = context.weights
    values = context.values
    folds = np.arange(len(values)) % 4
    gain = tested_weight = 0.0
    for fold in range(4):
        valid = folds == fold
        train_weights = weights * ~valid
        test_weights = weights * valid
        train_mass = float(train_weights.sum())
        if train_mass <= 0 or float(test_weights.sum()) <= 0:
            continue
        prior = weighted_percentile(values, train_weights, 0.50)
        prior_errors = np.abs(values - prior)
        for answer, members, probability in groups:
            group_test = test_weights[members] * probability
            mass = float(group_test.sum())
            tested_weight += mass
            group_train = train_weights[members] * probability
            if answer is None or mass <= 0 or float(group_train.sum()) < train_mass * 0.05:
                continue
            updated = weighted_percentile(values[members], group_train, 0.50)
            gain += float(group_test @ (prior_errors[members] - np.abs(values[members] - updated)))
    return round(gain / tested_weight) if tested_weight else 0


def _eval_reveal_partition(
    context: VoiContext, keys: list[object], whole_box: ScenarioDistribution | None, *, outline: bool,
) -> int:
    base_voi = _eval_partition_cv(context, keys, bid_ceiling=context.bid_ceiling if whole_box is not None else None)
    if whole_box is None or not outline:
        return base_voi
    return max(base_voi, _eval_partition_cv(context, keys, full_outline=whole_box))


def _quantile_bins(vals: np.ndarray, weights: np.ndarray, max_bins: int = 8) -> list[int]:
    """按权重将连续/离散目标值切分为至多 max_bins 个分位桶，在唯一值中点切分以免众数塌缩。"""
    u = np.unique(vals)
    if u.size <= 1 or max_bins <= 1:
        return [0] * len(vals)
    if u.size <= max_bins:
        lut = {float(v): i for i, v in enumerate(u)}
        return [lut[float(v)] for v in vals]
    w = np.asarray(weights, dtype=float)
    total_w = float(w.sum())
    if total_w <= 0:
        edges = np.unique(np.quantile(u, np.linspace(0.0, 1.0, max_bins + 1)[1:-1]))
    else:
        w_by_u = np.array([float(w[vals == v].sum()) for v in u], dtype=float)
        cdf_hi = np.cumsum(w_by_u) / total_w
        targets = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
        cut_idxs = np.unique(np.clip(np.searchsorted(cdf_hi, targets, side='right'), 1, u.size - 1))
        edges = 0.5 * (u[cut_idxs - 1] + u[cut_idxs])
    if edges.size == 0:
        return [0] * len(vals)
    return [int(idx) for idx in np.searchsorted(edges, vals, side='right')]


def _quantile_bins_masked(vals: np.ndarray, weights: np.ndarray, mask: np.ndarray, max_bins: int) -> list[int]:
    idx = np.flatnonzero(mask)
    out = [0] * len(vals)
    if idx.size == 0 or max_bins <= 1:
        return out
    sub_bins = _quantile_bins(vals[idx], weights[idx], max_bins=max_bins)
    for pos, b in zip(idx, sub_bins):
        out[int(pos)] = b
    return out


def _material_quantile_bins(
    vals: np.ndarray, weights: np.ndarray, *, minimum_span: float, max_bins: int,
) -> list[int]:
    """Partition materially different supported values into compact quantile buckets."""
    vals = np.asarray(vals, dtype=float)
    supported = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not supported.any() or float(np.ptp(vals[supported])) < minimum_span:
        return [0] * len(vals)
    return _quantile_bins_masked(vals, weights, supported, max_bins)


def _adaptive_value_bins(
    vals: np.ndarray, weights: np.ndarray, *, total: bool = False, compact: bool = True,
) -> list[int]:
    vals = np.asarray(vals, dtype=float)
    if total and not compact:
        supported = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
        if supported.any() and float(np.ptp(vals[supported])) >= 3 * 450_000:
            return [round(float(v) / 450_000) for v in vals]
    return _material_quantile_bins(vals, weights, minimum_span=15_000.0, max_bins=5)


def _best_reveal_keys(
    sigs: list[tuple[int, str, str]], target_prices: np.ndarray, is_z_mask: np.ndarray,
    context: VoiContext, need_o: bool, need_g: bool, need_c: bool, complete: bool,
    *, extra_partitions: tuple[list[object], ...] = (),
) -> list[object]:
    """按观察到的目标单件属性构造紧凑分位分区并取 Blackwell 理性最优细分，保证多属性严格单调。"""
    weights = context.weights
    n = len(target_prices)
    cands: list[list[object]] = list(extra_partitions)
    has_z_split = bool(is_z_mask.any()) and not bool(is_z_mask.all())

    def _add_subset(use_o: bool, use_g: bool, use_c: bool) -> None:
        sub_sigs = [(s[0] if use_o else 0, s[1] if use_g else '', s[2] if use_c else '') for s in sigs]
        if use_g and not use_o and not use_c and has_z_split:
            cands.append([int(bool(x)) for x in is_z_mask])
        bsum: dict[tuple[int, str, str], float] = defaultdict(float)
        bw: dict[tuple[int, str, str], float] = defaultdict(float)
        for i, sg in enumerate(sub_sigs):
            w_s = float(weights[i])
            bsum[sg] += float(target_prices[i]) * w_s
            bw[sg] += w_s
        cond_vals = np.array([
            (bsum[sg] / bw[sg]) if bw[sg] > 0 else float(target_prices[i])
            for i, sg in enumerate(sub_sigs)
        ], dtype=float)
        for nb in (2, 3, 4):
            cands.append(_quantile_bins(cond_vals, weights, nb))
        if use_g and has_z_split and (use_o or use_c):
            for nz_b, z_b in ((1, 2), (2, 2)):
                bnz = _quantile_bins_masked(cond_vals, weights, ~is_z_mask, nz_b)
                bz = _quantile_bins_masked(cond_vals, weights, is_z_mask, z_b)
                cands.append([(bool(is_z_mask[i]), bz[i] if is_z_mask[i] else bnz[i]) for i in range(n)])

    for uo in ((False, True) if need_o else (False,)):
        for ug in ((False, True) if need_g else (False,)):
            for uc in ((False, True) if need_c else (False,)):
                if uo or ug or uc:
                    _add_subset(uo, ug, uc)

    if complete:
        for nb in (2, 3, 4, 6):
            cands.append(_quantile_bins(target_prices, weights, nb))
        if has_z_split:
            for nz_b, z_b in ((1, 2), (1, 3), (2, 2), (2, 3), (3, 3), (4, 4)):
                bnz = _quantile_bins_masked(target_prices, weights, ~is_z_mask, nz_b)
                bz = _quantile_bins_masked(target_prices, weights, is_z_mask, z_b)
                cands.append([(bool(is_z_mask[i]), bz[i] if is_z_mask[i] else bnz[i]) for i in range(n)])

    unique_cands: list[list[object]] = []
    seen_parts: set[tuple[object, ...]] = set()
    for ks in cands:
        if len(set(ks)) <= 1:
            continue
        sig_k = tuple(ks)
        if sig_k not in seen_parts:
            seen_parts.add(sig_k)
            unique_cands.append(ks)
    if not unique_cands:
        return [0] * n
    return max(unique_cands, key=lambda ks: _eval_partition_cv(context, ks))


def _seen_grade_stats(board: tuple[BoardItem, ...], dist: ScenarioDistribution, grade: str) -> tuple[tuple[BoardItem, ...], int]:
    items = tuple(
        item for item in board
        if item.grade == grade or (item.highest_quality and dist.top_grades == (grade,))
    )
    cells = sum(item.cells or len(item.visible_cells) for item in items)
    return items, cells


def _hidden_grade_count(
    board: tuple[BoardItem, ...], known_facts: tuple[Fact, ...], dist: ScenarioDistribution, grade: str,
) -> int:
    seen_items, seen_cells = _seen_grade_stats(board, dist, grade)
    scope_metrics = {f.metric: f.value for f in known_facts if f.scope == 'grade' and f.group == grade}
    hidden = 0
    if 'count' in scope_metrics:
        hidden = max(hidden, scope_metrics['count'] - len(seen_items))
    elif 'cells' in scope_metrics and scope_metrics['cells'] > seen_cells:
        hidden = max(hidden, 1)
    if grade == 'Z':
        if any(f.scope == 'grade' and f.group == 'Z' and f.metric == 'highest_grade' for f in known_facts) and not seen_items:
            hidden = max(hidden, 1)
        if scope_metrics.get('total', 0) > 0 and not seen_items:
            hidden = max(hidden, 1)
        if int((dist.unseen_z_count > 0).sum()) > 0:
            hidden = max(hidden, max(1, round(float(dist.unseen_z_count.mean()))))
    return hidden


def _synth_value_draws(
    context: VoiContext, sigma: float, n_bins: int = 6,
    min_resolved: float = 0.28, max_resolved: float = 0.85,
) -> list[list[int]] | None:
    """当高阶品质已被 accounted_grades 折算而 unseen_z_* 为 0 时，按预期消减方差构造多噪声分桶。"""
    std_v = float(np.std(context.values))
    if std_v <= 0 or sigma <= 0:
        return None
    resolved = max(min_resolved, min(max_resolved, (sigma ** 2) / max(std_v ** 2, 1.0)))
    scale = std_v * float(np.sqrt(max(0.0, (1.0 - resolved) / resolved)))
    draws: list[list[int]] = []
    for noise in context.reveal_noises:
        obs = context.values + noise * scale
        edges = np.unique(np.quantile(obs, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        draws.append([int(np.searchsorted(edges, x, side='right')) for x in obs])
    return draws


def _scoped_reveal_keys(
    axis: str, group: str, fields: frozenset[str], dist: ScenarioDistribution,
    board: tuple[BoardItem, ...], facts: tuple[Fact, ...], context: VoiContext,
) -> list[object] | None:
    metrics = {f.metric: f.value for f in facts if (f.scope, f.group) == (axis, group)}
    mask = np.ones_like(dist.item_cells, dtype=bool)
    z_slots = np.arange(dist.unseen_z_cats.shape[1]) < dist.unseen_z_count[:, None]
    z_average_size = np.rint(dist.unseen_z_cells / np.maximum(1, dist.unseen_z_count))
    category_complete = axis == 'category' and group in dist.complete_categories
    if axis == 'category':
        mask = dist.categories == group
        if category_complete:
            mask &= np.array([item.category == group for item in dist.sampled], dtype=bool)
        z_slots &= dist.unseen_z_cats == group
    elif axis == 'grade':
        mask = dist.qualities == group
        z_slots &= group == 'Z'
    elif axis == 'size':
        mask = dist.item_cells == int(group)
        z_slots &= (z_average_size == int(group))[:, None]

    z_count = z_slots.sum(axis=1)
    z_cells = z_count * z_average_size
    z_values = z_count * dist.unseen_z_price / np.maximum(1, dist.unseen_z_count)
    nz_cells = np.zeros_like(context.nz_cells_grade)
    nz_values = np.zeros_like(context.nz_grade_values)
    nz_counts = np.zeros_like(nz_cells)
    nz_large_cells = np.zeros_like(nz_cells)
    for gi, grade in enumerate(_NON_Z_GRADES):
        rows = [row for row in dist.non_z_catalog if row.grade == grade]
        cohort = [row for row in rows if matches(row, axis, group)]
        if not cohort:
            continue
        area = sum(row.cells for row in rows)
        nz_cells[:, gi] = context.nz_cells_grade[:, gi] * sum(row.cells for row in cohort) / area
        nz_counts[:, gi] = context.nz_cells_grade[:, gi] * len(cohort) / area
        nz_large_cells[:, gi] = context.nz_cells_grade[:, gi] * sum(row.cells for row in cohort if row.cells >= 6) / area
        nz_values[:, gi] = context.nz_grade_values[:, gi] * sum(row.price for row in cohort) / sum(row.price for row in rows)

    missing_cells = nz_cells.sum(axis=1) + z_cells
    if axis == 'all':
        missing_cells += dist.accounted_cells
    scope_complete = (
        bool(complete_scope_dimensions(board, axis, group, metrics, dist.top_grades))
        or category_complete
    )
    if scope_complete:
        missing_cells.fill(0)
        nz_counts.fill(0)
        nz_large_cells.fill(0)
        nz_values.fill(0)
        nz_cells.fill(0)
        z_count.fill(0)
        z_cells.fill(0)
        z_values.fill(0)

    relevant = board if axis == 'all' else [item for i, item in enumerate(dist.sampled) if mask[:, i].any()]
    missing = bool(np.any((missing_cells > 0.5) & (context.weights > 0)))
    if not missing and all(
        ('outline' not in fields or item.outline_confirmed)
        and ('grade' not in fields or item.grade is not None or 'attrs_revealed' in metrics)
        and ('category' not in fields or item.category is not None or 'attrs_revealed' in metrics)
        and ('price' not in fields or item.exact_price is not None)
        for item in relevant
    ):
        return None

    # Keep the observed summaries compact enough for held-out VOI evaluation.
    # An outline observes occupied area and size mix. It doesn't identify the item's value or grade.
    partitions: list[list[object]] = []
    if 'outline' in fields:
        cells = (dist.item_cells * mask).sum(axis=1) + missing_cells
        counts = mask.sum(axis=1) + nz_counts.sum(axis=1) + z_count
        large_cells = (dist.item_cells * mask * (dist.item_cells >= 6)).sum(axis=1)
        large_cells = large_cells + nz_large_cells.sum(axis=1) + z_cells * (z_average_size >= 6)
        if axis == 'category' and fields == frozenset({'outline'}) and not scope_complete:
            # A category is a random subset of the hidden non-Z population;
            # its area cannot reveal the total hidden area without sampling error.
            nz_total = np.maximum(0.0, dist.non_z_missing)
            cat_cells = nz_cells.sum(axis=1)
            share = np.divide(cat_cells, nz_total, out=np.zeros_like(cat_cells), where=nz_total > 0)
            sigma = 3.2 * np.sqrt(np.maximum(0.0, nz_total / 3.2 * share * (1.0 - share)))
            draws = []
            for noise in context.reveal_noises:
                sampled_cells = np.clip(cat_cells + sigma * noise, 0.0, nz_total)
                ratio = np.divide(sampled_cells, cat_cells, out=np.zeros_like(cat_cells), where=cat_cells > 0)
                sampled_counts = counts - nz_counts.sum(axis=1) + nz_counts.sum(axis=1) * ratio
                sampled_large = large_cells - nz_large_cells.sum(axis=1) + nz_large_cells.sum(axis=1) * ratio
                sampled_area = cells - cat_cells + sampled_cells
                candidates = [_quantile_bins(signal, context.weights, 5)
                              for signal in (sampled_area, sampled_counts, sampled_large)]
                candidates.append(list(zip(_quantile_bins(sampled_area, context.weights, 4),
                                           _quantile_bins(sampled_large, context.weights, 3))))
                draws.append(max(candidates, key=lambda keys: _eval_partition_cv(context, keys)))
            return draws
        partitions.extend(_quantile_bins(signal, context.weights, 5) for signal in (cells, counts, large_cells))
        partitions.append(list(zip(_quantile_bins(cells, context.weights, 4),
                                   _quantile_bins(large_cells, context.weights, 3))))
    if 'grade' in fields:
        grade_cells = (dist.item_cells * mask * (dist.qualities == 'S')).sum(axis=1) + nz_cells[:, -1]
        total_z = (mask & (dist.qualities == 'Z')).sum(axis=1) + z_count
        partitions.append(list(zip(np.minimum(total_z, 2), _quantile_bins(grade_cells, context.weights, 4))))
    if 'category' in fields:
        for category in CATEGORIES:
            cat_cells = (dist.item_cells * mask * (dist.categories == category)).sum(axis=1)
            if axis == 'category' and category == group:
                cat_cells = cat_cells + missing_cells
            elif axis != 'category':
                cat_cells = cat_cells + missing_cells * context.cat_cell_shares.get(category, 0.0) / max(1.0, context.total_cell_weight)
            partitions.append(_quantile_bins(cat_cells, context.weights, 4))
    if 'price' in fields:
        value = (dist.corrected * mask).sum(axis=1) + z_values + nz_values.sum(axis=1)
        partitions.append(_quantile_bins(value, context.weights, 7))
    whole_box = dist if axis == 'all' else None
    return max(partitions, key=lambda keys: _eval_reveal_partition(context, keys, whole_box, outline='outline' in fields))


def _max_cells_value_answers(dist: ScenarioDistribution) -> list[tuple[int | None, ...]]:
    """Possible price answers for a uniformly chosen largest item in each scenario."""
    answers = []
    for cells, prices, z_count, z_cells, z_price, non_z_cells in zip(
            dist.item_cells, dist.corrected, dist.unseen_z_count, dist.unseen_z_cells,
            dist.unseen_z_price, dist.non_z_missing):
        targets = [(int(size), round(float(price)) if price > 0 else None)
                   for size, price in zip(cells, prices) if size > 0]
        largest_visible = int(max(cells, default=0))
        if z_count > 0:
            size = round(float(z_cells / z_count))
            if size >= 6:
                targets.extend([(size, round(float(z_price / z_count)))] * max(1, round(float(z_count))))
        if largest_visible < 9 <= dist.max_cells and non_z_cells > 12:
            targets.append((9, round(dist.non_z_density * 9)))
        largest = max((size for size, _ in targets), default=0)
        prices = [price for size, price in targets if size == largest]
        answers.append(tuple(sorted(prices, key=lambda price: price or 0)) or (None,))
    return answers


def _partition_keys_for_clue(
    title: str, dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], context: VoiContext, revealed_hv_fields: frozenset[str] = frozenset(),
    *, round_no: int | None = None,
) -> tuple[list[object] | None, str, bool]:
    line = clue_title_key(title)
    scope = clue_scope(line)
    values = context.values

    if re.search(r'已揭示.+?品类下全部藏品的', line):
        return None, 'category_revealed_known', True
    if parse_fact_detail(title) is not None:
        return None, 'fact_already_known', True
    if grade_reveal := grade_reveal_details(line):
        grades, fields = grade_reveal
        if 'outline' in fields and fields <= {'outline', 'grade'} and dist.complete_grades.issuperset(grades):
            return None, f'grade_{"_".join(grades)}_outline_known', True

    if _is_highest_grade_query(line):
        if len(dist.top_grades) <= 1:
            return None, 'highest_grade_known', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        board_max = ranks.max(axis=1) if ranks.shape[1] else np.zeros(SCENARIOS, dtype=int)
        z_present = dist.unseen_z_count > 0
        ans = [GRADE_ORDER[max(int(bm), 4 if zp else 3)] if (bm >= 0 or zp) else 'S'
               for bm, zp in zip(board_max, z_present)]
        return ans, 'highest_grade', True

    if max_cells_match := match_max_cells_clue(line):
        if max_cells_match.group(1) is not None or dist.max_cells < 12:
            return None, 'max_cells_known', True
        board_max = dist.item_cells.max(axis=1) if dist.item_cells.shape[1] else np.zeros(SCENARIOS, dtype=int)
        ans = [int(max(int(bm), 6 if dist.non_z_missing[s] > 20 else 4, round(float(dist.unseen_z_cells[s]))))
               for s, bm in enumerate(board_max)]
        return ans, 'max_cells', True

    if is_highest_value_reveal_clue(line):
        fields = highest_value_reveal_fields(line) - revealed_hv_fields
        if not fields or dist.max_price is not None or any(item.highest_value and item.exact_price is not None for item in board):
            return None, 'highest_value_known', True
        complete = 'price' in fields
        need_g = 'grade' in fields
        need_c = 'category' in fields
        need_o = 'outline' in fields
        hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
        if hidden_z > 0 and float(dist.unseen_z_price.sum()) == 0.0:
            attr_factor = (
                1.0 if complete else
                min(0.92, max(0.35, float(np.sqrt(
                    (0.58 if need_o else 0.0) ** 2 + (0.42 if need_g else 0.0) ** 2 + (0.30 if need_c else 0.0) ** 2
                ))))
            )
            n_bins = 8 if complete else min(6, 2 + int(need_o) + int(need_g) + int(need_c))
            draws = _synth_value_draws(
                context, sigma=attr_factor * 950_000.0, n_bins=n_bins,
                max_resolved=0.84 if complete else 0.76,
            )
            if draws is not None:
                return draws, 'highest_value', True
        b_max = dist.corrected.max(axis=1) if dist.corrected.shape[1] else np.zeros(SCENARIOS)
        b_idx = dist.corrected.argmax(axis=1) if dist.corrected.shape[1] else np.zeros(SCENARIOS, dtype=int)
        sigs: list[tuple[int, str, str]] = []
        target_prices = np.zeros(SCENARIOS, dtype=float)
        is_z_mask = np.zeros(SCENARIOS, dtype=bool)
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0 and dist.unseen_z_price[s] / dist.unseen_z_count[s] > b_max[s]:
                target_prices[s] = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
                is_z_mask[s] = True
                o_c = round(float(dist.unseen_z_cells[s] / dist.unseen_z_count[s]))
                o_t = 0 if o_c <= 2 else (1 if o_c <= 4 else (2 if o_c <= 6 else 3))
                sigs.append((o_t, 'Z', str(dist.unseen_z_cats[s, 0])))
            else:
                j = int(b_idx[s]) if dist.corrected.shape[1] else -1
                if j >= 0:
                    target_prices[s] = float(b_max[s])
                    is_z_mask[s] = (str(dist.qualities[s, j]) == 'Z')
                    o_c = int(dist.item_cells[s, j])
                    o_t = 0 if o_c <= 2 else (1 if o_c <= 4 else (2 if o_c <= 6 else 3))
                    sigs.append((o_t, str(dist.qualities[s, j]), str(dist.categories[s, j])))
                else:
                    sigs.append((0, '', ''))
        return _best_reveal_keys(
            sigs, target_prices, is_z_mask, context, need_o, need_g, need_c, complete,
        ), 'highest_value', True

    if is_highest_shape_clue(title) or is_highest_complete_clue(line):
        complete = is_highest_complete_clue(line)
        need_category = '品类' in line
        top_g = dist.top_grades[0] if len(dist.top_grades) == 1 else None
        hidden_top = _hidden_grade_count(board, known_facts, dist, top_g) if top_g else 1
        top_metrics = {f.metric: f.value for f in known_facts if top_g and (f.scope, f.group) == ('grade', top_g)}
        dims_done = bool(top_g and complete_scope_dimensions(board, 'grade', top_g, top_metrics, dist.top_grades))
        seen_top, _ = _seen_grade_stats(board, dist, top_g) if top_g else ((), 0)
        if top_g is not None and top_g in dist.accounted_grades and dims_done and hidden_top == 0 and seen_top:
            if complete and all(item.exact_price is not None for item in seen_top):
                return None, 'highest_complete_known', True
            if not complete and all(item.outline_confirmed and item.cells is not None
                                    and (not need_category or item.category is not None) for item in seen_top):
                return None, 'highest_shape_known', True
        hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
        if (top_g == 'Z' or 'Z' in dist.top_grades) and hidden_z > 0 and float(dist.unseen_z_count.sum()) == 0.0:
            draws = _synth_value_draws(
                context, sigma=950_000.0 if complete else 720_000.0,
                n_bins=8 if complete else 6, max_resolved=0.84 if complete else 0.72,
            )
            if draws is not None:
                return draws, ('highest_complete' if complete else 'highest_shape'), True
        if top_g == 'S' and not seen_top and hidden_top > 0:
            gi_s = _NON_Z_GRADES.index('S')
            nz_s = context.nz_grade_values[:, gi_s]
            if complete and float(np.ptp(nz_s)) > 10_000.0 and 'S' not in dist.accounted_grades:
                s_cnt = np.maximum(1.0, context.nz_cells_grade[:, gi_s] / max(1.0, float(context.nz_avg_cells[gi_s])))
                return _quantile_bins(nz_s / s_cnt, context.weights, max_bins=8), 'highest_complete', True
            draws = _synth_value_draws(
                context, sigma=420_000.0 if complete else 320_000.0,
                n_bins=7 if complete else 6, max_resolved=0.72 if complete else 0.62,
            )
            if draws is not None:
                return draws, ('highest_complete' if complete else 'highest_shape'), True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        board_max_rank = ranks.max(axis=1) if ranks.shape[1] else np.zeros(SCENARIOS, dtype=int)
        shape_keys: list[object] = []
        target_prices = np.zeros(SCENARIOS, dtype=float)
        is_z_mask = np.zeros(SCENARIOS, dtype=bool)
        sigs_hc: list[tuple[int, str, str]] = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                g_s = 'Z'
                c_s = round(float(dist.unseen_z_cells[s] / dist.unseen_z_count[s]))
                target_prices[s] = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
                is_z_mask[s] = True
                cat_s = str(dist.unseen_z_cats[s, 0])
            else:
                idxs = np.flatnonzero(ranks[s] == board_max_rank[s]) if ranks.shape[1] else np.array([])
                if idxs.size:
                    best_pos = int(idxs[int(np.argmax(dist.corrected[s, idxs]))])
                    g_s = str(dist.qualities[s, best_pos])
                    c_s = int(dist.item_cells[s, best_pos])
                    target_prices[s] = float(dist.corrected[s, best_pos])
                    is_z_mask[s] = (g_s == 'Z')
                    cat_s = str(dist.categories[s, best_pos])
                else:
                    g_s, c_s, cat_s = 'S', 4, ''
            tier = 0 if c_s <= 2 else (1 if c_s <= 4 else (2 if c_s <= 6 else 3))
            shape_keys.append((g_s, tier))
            sigs_hc.append((tier, g_s, cat_s))
        if complete:
            best_hc = _best_reveal_keys(
                sigs_hc, target_prices, is_z_mask, context, True, True, True, True,
                extra_partitions=(shape_keys,),
            )
            return best_hc, 'highest_complete', True
        if need_category:
            shape_keys = _best_reveal_keys(
                sigs_hc, target_prices, is_z_mask, context, True, True, True, False,
                extra_partitions=(shape_keys,),
            )
        return shape_keys, 'highest_shape', True

    if m_hgc := re.search(r'(?:最高品质|品质最高|最高稀有度|稀有度最高).*占格数(?:为)?(\d+|\?)?', line):
        if m_hgc.group(1) and m_hgc.group(1).isdigit():
            return None, 'highest_grade_cells_known', True
        top_g = dist.top_grades[0] if len(dist.top_grades) == 1 else None
        hidden_top = _hidden_grade_count(board, known_facts, dist, top_g) if top_g else 1
        top_metrics = {f.metric: f.value for f in known_facts if top_g and (f.scope, f.group) == ('grade', top_g)}
        dims_done = bool(top_g and complete_scope_dimensions(board, 'grade', top_g, top_metrics, dist.top_grades))
        seen_top, _ = _seen_grade_stats(board, dist, top_g) if top_g else ((), 0)
        if (top_g is not None and top_g in dist.accounted_grades and dims_done and hidden_top == 0
                and seen_top and all(item.outline_confirmed and item.cells is not None for item in seen_top)):
            return None, 'highest_grade_cells_known', True
        hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
        if (top_g == 'Z' or 'Z' in dist.top_grades) and hidden_z > 0 and float(dist.unseen_z_count.sum()) == 0.0:
            draws = _synth_value_draws(context, sigma=560_000.0, n_bins=5, max_resolved=0.62)
            if draws is not None:
                return draws, 'highest_grade_cells', True
        if top_g == 'S' and not seen_top and hidden_top > 0:
            draws = _synth_value_draws(context, sigma=240_000.0, n_bins=5, max_resolved=0.50)
            if draws is not None:
                return draws, 'highest_grade_cells', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        board_max_rank = ranks.max(axis=1) if ranks.shape[1] else np.zeros(SCENARIOS, dtype=int)
        keys = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                c_v = round(float(dist.unseen_z_cells[s] / max(1, dist.unseen_z_count[s])))
            else:
                idxs = np.flatnonzero(ranks[s] == board_max_rank[s]) if ranks.shape[1] else np.array([])
                c_v = int(dist.item_cells[s, int(idxs[0])]) if idxs.size else 4
            keys.append(0 if c_v <= 2 else (1 if c_v <= 4 else 2))
        return keys, 'highest_grade_cells', True

    if reveal := scoped_reveal(line):
        (axis, group), fields = reveal
        # Retain the established single-attribute grade outline model.
        if axis != 'grade' or fields != {'outline'}:
            suffix = 'complete' if 'price' in fields else '_'.join(sorted(fields))
            kind = '_'.join(part for part in (axis, group, suffix) if part)
            if ((axis == 'category' and group in dist.closed_categories)
                    or (axis == 'grade' and group in dist.absent_grades)
                    or (axis == 'size' and not 0 < int(group) <= dist.max_cells)):
                return None, f'{kind}_known', True
            keys = _scoped_reveal_keys(axis, group, fields, dist, board, known_facts, context)
            return keys, kind if keys is not None else f'{kind}_known', True
        scope = axis, group

    if scope is not None and '随机' not in line:
        axis, group = scope
        metric = question_metric(line)
        already = {(fact.scope, fact.group, fact.metric) for fact in known_facts}
        scope_metrics = {fact.metric: fact.value for fact in known_facts if (fact.scope, fact.group) == (axis, group)}
        is_paired = metric in ('per_item', 'per_cell') and (
            (axis, group, COMPLEMENT.get(metric)) in already
            or (axis == 'grade' and (group in dist.complete_grades
                or bool(complete_scope_dimensions(board, axis, group, scope_metrics, dist.top_grades))))
            or (axis == 'size' and (
                ('size', group, 'count') in already
                or ('size', group, 'cells') in already
                or bool(complete_scope_dimensions(board, axis, group, scope_metrics))
            ))
        )
        if metric is not None and (axis, group, metric) in already:
            return None, f'{axis}_{group}_{metric}_known', True
        if axis == 'all':
            if metric == 'total':
                return [round(float(v) / 450_000) for v in values], 'all_total', True
            if metric in COMPLEMENT:
                # Price the answer actually displayed, not an oracle for total value.
                return _whole_valuation_answer_keys(metric, dist, context), f'all_{metric}', True
        elif axis == 'grade' and group in GRADE_ORDER:
            if group in dist.complete_grades and metric in ('count', 'cells'):
                return None, f'grade_{group}_{metric}_known', True
            if group in dist.absent_grades:
                return None, f'grade_{group}_absent', True
            if metric is None and '轮廓' in line:
                dims_done = bool(complete_scope_dimensions(board, axis, group, scope_metrics, dist.top_grades))
                all_outline_ok = all(
                    item.outline_confirmed for item in board
                    if item.grade == group or (item.grade is None and item.highest_quality and dist.top_grades == (group,))
                )
                hidden_z_by_fact = _hidden_grade_count(board, known_facts, dist, 'Z') if group == 'Z' else 0
                seen_g, _ = _seen_grade_stats(board, dist, group)
                z_unseen_clear = (group != 'Z' or (float(dist.unseen_z_count.sum()) == 0.0 and hidden_z_by_fact == 0))
                if group in dist.accounted_grades and dims_done and all_outline_ok and z_unseen_clear and (group != 'Z' or seen_g):
                    return None, f'grade_{group}_outline_known', True
                mask = dist.qualities == group
                if group == 'Z':
                    if hidden_z_by_fact > 0 and float(dist.unseen_z_price.sum()) == 0.0:
                        draws = _synth_value_draws(
                            context, sigma=float(np.sqrt(max(1, hidden_z_by_fact)) * 950_000.0),
                            n_bins=6, min_resolved=0.32, max_resolved=0.72,
                        )
                        if draws is not None:
                            return draws, 'grade_Z_outline', True
                    z_vals = np.array([
                        float((dist.corrected[s] * mask[s]).sum() + dist.unseen_z_price[s])
                        for s in range(SCENARIOS)
                    ], dtype=float)
                    z_cnts = [
                        min(2, int((mask[s].sum() if mask.shape[1] else 0) + dist.unseen_z_count[s]))
                        for s in range(SCENARIOS)
                    ]
                    z_cell_tiers = [
                        round(float(((dist.item_cells[s] * mask[s]).sum() if mask.shape[1] else 0) + dist.unseen_z_cells[s]) / 2.0)
                        for s in range(SCENARIOS)
                    ]
                    if (np.ptp(z_vals) <= 0 and len(set(z_cnts)) <= 1 and len(set(z_cell_tiers)) <= 1
                            and dims_done and z_unseen_clear and all_outline_ok):
                        return None, f'grade_{group}_outline_known', True
                    edges = np.quantile(z_vals, np.linspace(0, 1, 5))
                    ks = [(z_cnts[s], z_cell_tiers[s], int(np.searchsorted(edges[1:-1], z_vals[s]))) for s in range(SCENARIOS)]
                    return ks, 'grade_Z_outline', True
                gi = _NON_Z_GRADES.index(group)
                dens = context.nz_densities.get(group, 0.0)
                board_cells = (dist.item_cells * mask).sum(axis=1) if mask.shape[1] else np.zeros(SCENARIOS, dtype=float)
                board_val = (dist.corrected * mask).sum(axis=1) if mask.shape[1] else np.zeros(SCENARIOS, dtype=float)
                g_shape = (board_cells + context.nz_cells_grade[:, gi]) * dens
                g_val = board_val + context.nz_grade_values[:, gi]
                base_g = 0.35 * g_val + 0.65 * g_shape
                if float(np.std(base_g)) <= 0 and dims_done and all_outline_ok:
                    return None, f'grade_{group}_outline_known', True
                g_std = max(float(np.std(0.65 * (g_val - g_shape))), 150_000.0)
                draws = []
                for noise in context.reveal_noises:
                    obs = base_g + noise * g_std
                    edges = np.quantile(obs, np.linspace(0, 1, 5))
                    draws.append([int(np.searchsorted(edges[1:-1], x)) for x in obs])
                return draws, f'grade_{group}_outline', True
            if group == 'Z':
                mask = dist.qualities == 'Z'
                hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
                if metric == 'count':
                    dims_done_z = bool(complete_scope_dimensions(board, 'grade', 'Z', scope_metrics, dist.top_grades))
                    if ('grade', 'Z', 'count') in already or (dims_done_z and hidden_z == 0):
                        return None, 'grade_Z_count_known', True
                    return [int(mask[s].sum() + dist.unseen_z_count[s]) for s in range(SCENARIOS)], 'grade_Z_count', True
                if metric == 'cells':
                    if ('grade', 'Z', 'cells') in already:
                        return None, 'grade_Z_cells_known', True
                    if float(dist.unseen_z_cells.sum()) == 0.0 and hidden_z > 0:
                        draws = _synth_value_draws(context, sigma=float(np.sqrt(hidden_z)) * 580_000.0, n_bins=5, max_resolved=0.68)
                        if draws is not None:
                            return draws, 'grade_Z_cells', True
                    return [int((dist.item_cells[s] * mask[s]).sum() + round(float(dist.unseen_z_cells[s]))) // 2
                            for s in range(SCENARIOS)], 'grade_Z_cells', True
                if metric == 'total' or is_paired:
                    if float(dist.unseen_z_price.sum()) == 0.0 and hidden_z > 0:
                        draws = _synth_value_draws(context, sigma=float(np.sqrt(hidden_z)) * 950_000.0, n_bins=6, max_resolved=0.88)
                        if draws is not None:
                            return draws, f'grade_Z_{metric}', True
                    return [round(float(((dist.corrected[s] * mask[s]).sum() + dist.unseen_z_price[s]) / 450_000))
                            for s in range(SCENARIOS)], f'grade_Z_{metric}', True
                if metric in ('per_item', 'per_cell'):
                    if float(dist.unseen_z_price.sum()) == 0.0 and hidden_z > 0:
                        draws = _synth_value_draws(context, sigma=620_000.0, n_bins=5, max_resolved=0.68)
                        if draws is not None:
                            return draws, f'grade_Z_{metric}', True
                    step = 450_000 if metric == 'per_item' else 150_000
                    keys = []
                    for s in range(SCENARIOS):
                        cnt = float((mask[s].sum() if mask.shape[1] else 0) + dist.unseen_z_count[s])
                        cells = float(((dist.item_cells[s] * mask[s]).sum() if mask.shape[1] else 0) + dist.unseen_z_cells[s])
                        tot_v = float(((dist.corrected[s] * mask[s]).sum() if mask.shape[1] else 0) + dist.unseen_z_price[s])
                        denom = cnt if metric == 'per_item' else cells
                        rate = (tot_v / denom) if denom > 0.1 else 0.0
                        keys.append(round(rate / step))
                    return keys, f'grade_Z_{metric}', True
            elif group in _NON_Z_GRADES:
                if group in dist.accounted_grades and metric in ('count', 'cells'):
                    return None, f'grade_{group}_{metric}_known', True
                gi = _NON_Z_GRADES.index(group)
                mask = dist.qualities == group
                if metric in ('count', 'cells'):
                    avg_cells = context.nz_avg_cells[gi]
                    unseen_count = np.rint(context.nz_observed_cells[:, gi] / avg_cells)
                    if metric == 'count':
                        observation = mask.sum(axis=1) + unseen_count
                        min_span = 1.5
                    else:
                        observation = (dist.item_cells * mask).sum(axis=1) + unseen_count * avg_cells
                        min_span = 3.0
                    keys = _material_quantile_bins(observation, context.weights, minimum_span=min_span, max_bins=4)
                    return keys, f'grade_{group}_{metric}', True
                if metric == 'total' or is_paired:
                    totals = (dist.corrected * mask).sum(axis=1) + context.nz_grade_values[:, gi]
                    return _adaptive_value_bins(totals, context.weights, total=True), f'grade_{group}_{metric}', True
                if metric in ('per_item', 'per_cell'):
                    avg_c = max(1.0, float(context.nz_avg_cells[gi]))
                    rates = []
                    for s in range(SCENARIOS):
                        b_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                        b_c = float(mask[s].sum()) if mask.shape[1] else 0.0
                        b_cells = float((dist.item_cells[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                        uz_cells = float(context.nz_cells_grade[s, gi])
                        tot_v = b_v + float(context.nz_grade_values[s, gi])
                        denom = (b_c + uz_cells / avg_c) if metric == 'per_item' else (b_cells + uz_cells)
                        rate = (tot_v / denom) if denom > 0.1 else 0.0
                        rates.append(rate)
                    return _adaptive_value_bins(np.asarray(rates), context.weights), f'grade_{group}_{metric}', True
        elif axis == 'category':
            if group in dist.closed_categories:
                return None, f'category_{group}_closed', True
            if metric is None and '轮廓' in line:
                if group in dist.complete_categories:
                    return None, f'category_{group}_outline_complete', True
                mask = dist.categories == group
                dens_arr = np.array([context.nz_densities.get(g, 0.0) for g in _NON_Z_GRADES], dtype=float)
                open_cats = [c for c in CATEGORIES if c not in dist.complete_categories]
                tot_gv = np.array([
                    sum((context.cat_grade_vals.get(c) or (0.0,) * 4)[gi] for c in open_cats) or 1.0
                    for gi in range(len(_NON_Z_GRADES))
                ], dtype=float)
                cat_gv = np.asarray(context.cat_grade_vals.get(group) or (0.0,) * 4, dtype=float)
                gf = cat_gv / tot_gv
                board_g = (dist.corrected * mask).sum(axis=1) if mask.shape[1] else np.zeros(SCENARIOS, dtype=float)
                z_hits = np.array([
                    (int((dist.qualities[s][mask[s]] == 'Z').sum()) if mask.shape[1] else 0)
                    + sum(1 for sl in range(int(dist.unseen_z_count[s])) if dist.unseen_z_cats[s, sl] == group)
                    for s in range(SCENARIOS)
                ], dtype=int)
                z_g = np.array([
                    sum(
                        dist.unseen_z_price[s] / max(1, dist.unseen_z_count[s])
                        for sl in range(int(dist.unseen_z_count[s]))
                        if dist.unseen_z_cats[s, sl] == group
                    )
                    for s in range(SCENARIOS)
                ], dtype=float)
                nz_shape = (context.nz_cells_grade * dens_arr[None, :] * gf[None, :]).sum(axis=1)
                nz_full = (context.nz_grade_values * gf[None, :]).sum(axis=1)
                base_sig = board_g + z_g + 0.35 * nz_full + 0.65 * nz_shape
                if float(np.std(base_sig)) <= 0 and int((z_hits > 0).sum()) == 0:
                    return None, f'category_{group}_outline_known', True
                sig_std = max(float(np.std(0.65 * (nz_full - nz_shape))), 150_000.0)
                draws = []
                for noise in context.reveal_noises:
                    obs = base_sig + noise * sig_std
                    edges = np.quantile(obs, np.linspace(0, 1, 5))
                    draws.append([
                        (min(1, int(z_hits[s])), int(np.searchsorted(edges[1:-1], obs[s])))
                        for s in range(SCENARIOS)
                    ])
                return draws, f'category_{group}_outline', True
            mask = dist.categories == group
            is_complete = group in dist.complete_categories
            if is_complete:
                if metric in ('count', 'cells'):
                    return None, f'category_{group}_{metric}_complete', True
                if metric in ('total', 'per_item', 'per_cell'):
                    if all(item.exact_price is not None for item in board if item.category == group):
                        return None, f'category_{group}_{metric}_known', True
                    keys = [round(float((dist.corrected[s] * mask[s]).sum()) / 200_000) for s in range(SCENARIOS)]
                    return keys, f'category_{group}_{metric}', True

            open_cw = sum(context.cat_cell_shares.get(c, 0.0) for c in CATEGORIES if c not in dist.complete_categories)
            open_vw = sum(context.cat_val_shares.get(c, 0.0) for c in CATEGORIES if c not in dist.complete_categories)
            c_frac = context.cat_cell_shares.get(group, 0.0) / max(open_cw or context.total_cell_weight, 1.0)
            v_frac = context.cat_val_shares.get(group, 0.0) / max(open_vw or context.total_val_weight, 1.0)
            if metric == 'total' or is_paired:
                board_g = np.array([float((dist.corrected[s] * mask[s]).sum()) for s in range(SCENARIOS)], dtype=float)
                z_g = np.array([
                    sum(
                        dist.unseen_z_price[s] / max(1, dist.unseen_z_count[s])
                        for slot in range(int(dist.unseen_z_count[s]))
                        if dist.unseen_z_cats[s, slot] == group
                    )
                    for s in range(SCENARIOS)
                ], dtype=float)
                base_nz = 0.75 * (dist.non_z_missing * dist.non_z_density) + 0.25 * context.nz_grade_values.sum(axis=1)
                open_count = sum(1 for c in CATEGORIES if c not in dist.complete_categories and c not in dist.closed_categories)
                if open_count <= 1 or v_frac >= 0.99:
                    return _adaptive_value_bins(board_g + z_g + base_nz, context.weights, total=True, compact=False), f'category_{group}_{metric}', True
                rng = np.random.default_rng(9400 + (CATEGORIES.index(group) if group in CATEGORIES else 0))
                alpha_g = max(0.5, v_frac * 10.0)
                alpha_rest = max(0.5, (1.0 - v_frac) * 10.0)
                draws = []
                for _ in range(4):
                    share = rng.dirichlet((alpha_g, alpha_rest), size=SCENARIOS)[:, 0]
                    draws.append(_adaptive_value_bins(board_g + z_g + base_nz * share, context.weights, total=True, compact=False))
                return draws, f'category_{group}_{metric}', True
            if metric in ('per_item', 'per_cell'):
                board_g = np.array([float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0 for s in range(SCENARIOS)], dtype=float)
                board_c = np.array([float(mask[s].sum()) if mask.shape[1] else 0.0 for s in range(SCENARIOS)], dtype=float)
                board_cells = np.array([float((dist.item_cells[s] * mask[s]).sum()) if mask.shape[1] else 0.0 for s in range(SCENARIOS)], dtype=float)
                z_g = np.array([
                    sum(
                        dist.unseen_z_price[s] / max(1, dist.unseen_z_count[s])
                        for slot in range(int(dist.unseen_z_count[s]))
                        if dist.unseen_z_cats[s, slot] == group
                    )
                    for s in range(SCENARIOS)
                ], dtype=float)
                z_c = np.array([
                    float(sum(1 for slot in range(int(dist.unseen_z_count[s])) if dist.unseen_z_cats[s, slot] == group))
                    for s in range(SCENARIOS)
                ], dtype=float)
                z_cells = np.array([
                    sum(
                        float(dist.unseen_z_cells[s]) / max(1, dist.unseen_z_count[s])
                        for slot in range(int(dist.unseen_z_count[s]))
                        if dist.unseen_z_cats[s, slot] == group
                    )
                    for s in range(SCENARIOS)
                ], dtype=float)
                cat_rows = [
                    row for row in (dist.non_z_catalog or context.catalog)
                    if row.category == group and row.grade != 'Z'
                ]
                cat_avg_c = max(1.0, sum(row.cells for row in cat_rows) / len(cat_rows)) if cat_rows else 3.2
                base_nz = 0.75 * (dist.non_z_missing * dist.non_z_density) + 0.25 * context.nz_grade_values.sum(axis=1)
                open_count = sum(1 for c in CATEGORIES if c not in dist.complete_categories and c not in dist.closed_categories)
                if dist.cells < 40:
                    # C2: 未配对且未全亮裸均价在低覆盖率下软封顶未见 Z 单件均值，抑制极端样本膨胀。
                    z_g = np.minimum(z_g, 1_500_000.0 * z_c)
                rng = np.random.default_rng(9500 + (CATEGORIES.index(group) if group in CATEGORIES else 0))
                alpha_gv = max(0.5, v_frac * 5.0)
                alpha_rv = max(0.5, (1.0 - v_frac) * 5.0)
                alpha_gc = max(0.5, c_frac * 5.0)
                alpha_rc = max(0.5, (1.0 - c_frac) * 5.0)
                draws = []
                n_draws = 1 if (open_count <= 1 or v_frac >= 0.99) else len(context.reveal_noises)
                for _ in range(n_draws):
                    if open_count <= 1 or v_frac >= 0.99:
                        vs = np.ones(SCENARIOS, dtype=float)
                        cs = np.ones(SCENARIOS, dtype=float)
                    else:
                        vs = rng.dirichlet((alpha_gv, alpha_rv), size=SCENARIOS)[:, 0]
                        cs = rng.dirichlet((alpha_gc, alpha_rc), size=SCENARIOS)[:, 0]
                    rates = []
                    for s in range(SCENARIOS):
                        tot_v = float(board_g[s] + z_g[s] + base_nz[s] * vs[s])
                        nz_cells_s = float(dist.non_z_missing[s] * cs[s])
                        denom = (float(board_c[s] + z_c[s]) + nz_cells_s / cat_avg_c) if metric == 'per_item' else (
                            float(board_cells[s] + z_cells[s]) + nz_cells_s
                        )
                        rate = (tot_v / denom) if denom > 0.1 else 0.0
                        rates.append(rate)
                    draws.append(_adaptive_value_bins(np.asarray(rates), context.weights))
                return draws if len(draws) > 1 else draws[0], f'category_{group}_{metric}', True
            if metric in ('count', 'cells'):
                return [round(float((dist.item_cells[s] * mask[s]).sum() + dist.non_z_missing[s] * c_frac)) // 5
                        for s in range(SCENARIOS)], f'category_{group}_{metric}', True
        elif axis == 'size' and group.isdigit():
            target_size = int(group)
            if target_size <= 0 or target_size > dist.max_cells:
                return None, f'size_{target_size}_impossible', True
            mask = dist.item_cells == target_size
            size_cw = sum(w * row.cells for row, w in zip(dist.non_z_catalog, [1.0] * len(dist.non_z_catalog))
                          if row.cells == target_size) if dist.non_z_catalog else 0.0
            tot_cw = sum(row.cells for row in dist.non_z_catalog) or 1.0
            size_vw = sum(row.price for row in dist.non_z_catalog if row.cells == target_size) if dist.non_z_catalog else 0.0
            tot_vw = sum(row.price for row in dist.non_z_catalog) or 1.0
            s_cfrac = size_cw / tot_cw
            s_vfrac = size_vw / tot_vw
            if metric == 'total' or is_paired:
                z_sizes = np.rint(dist.unseen_z_cells / np.maximum(1, dist.unseen_z_count))
                z_value = np.where(z_sizes == target_size, dist.unseen_z_price, 0.0)
                unseen_value = dist.non_z_missing * dist.non_z_density * s_vfrac
                totals = (dist.corrected * mask).sum(axis=1) + z_value + unseen_value
                keys = _adaptive_value_bins(totals, context.weights, total=True)
                return keys, f'size_{target_size}_{metric}', True
            if metric in ('per_item', 'per_cell'):
                item_step = 650_000.0
                step = item_step if metric == 'per_item' else (item_step / max(1, target_size))
                has_unseen_sz = float(dist.non_z_missing.mean()) > 2.0 and 0.01 < s_cfrac < 0.99
                rng_sz = np.random.default_rng(9600 + target_size)
                alpha_sc = max(0.5, s_cfrac * 5.0)
                alpha_rc = max(0.5, (1.0 - s_cfrac) * 5.0)
                alpha_sv = max(0.5, s_vfrac * 5.0)
                alpha_rv = max(0.5, (1.0 - s_vfrac) * 5.0)
                draws = []
                n_draws = len(context.reveal_noises) if has_unseen_sz else 1
                for _ in range(n_draws):
                    if has_unseen_sz:
                        cs = rng_sz.dirichlet((alpha_sc, alpha_rc), size=SCENARIOS)[:, 0]
                        vs = rng_sz.dirichlet((alpha_sv, alpha_rv), size=SCENARIOS)[:, 0]
                    else:
                        cs = np.full(SCENARIOS, s_cfrac, dtype=float)
                        vs = np.full(SCENARIOS, s_vfrac, dtype=float)
                    row_keys = []
                    for s in range(SCENARIOS):
                        z_match = dist.unseen_z_count[s] > 0 and round(float(dist.unseen_z_cells[s] / dist.unseen_z_count[s])) == target_size
                        zv = float(dist.unseen_z_price[s]) if z_match else 0.0
                        zc = int(dist.unseen_z_count[s]) if z_match else 0
                        board_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                        board_c = int(mask[s].sum()) if mask.shape[1] else 0
                        unseen_v = float(dist.non_z_missing[s] * dist.non_z_density * vs[s])
                        unseen_c = float(dist.non_z_missing[s] * cs[s]) / max(1.0, float(target_size))
                        tot_c = float(board_c + zc) + unseen_c
                        denom = tot_c if metric == 'per_item' else tot_c * target_size
                        rate = ((board_v + zv + unseen_v) / denom) if denom > 0.1 else 0.0
                        row_keys.append(round(rate / step))
                    draws.append(row_keys)
                return draws if len(draws) > 1 else draws[0], f'size_{target_size}_{metric}', True
            if metric in ('count', 'cells'):
                return [round(float((dist.item_cells[s] * mask[s]).sum() + dist.non_z_missing[s] * s_cfrac)) // 4
                        for s in range(SCENARIOS)], f'size_{target_size}_{metric}', True

    if ('藏品' in line and any(tag in line for tag in ('占格最多', '占用格数最多', '最大占格'))
            and any(tag in line for tag in ('完整信息', '完整情报', '轮廓', '品质', '品类'))):
        max_board_c = int(dist.item_cells.max()) if dist.item_cells.shape[1] else 0
        complete = '完整信息' in line or '完整情报' in line
        need_o = '轮廓' in line or complete
        need_g = '品质' in line or complete
        need_c = '品类' in line or complete
        hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
        if (max_board_c > 0 and dist.max_cells <= max_board_c and float(dist.unseen_z_count.sum()) == 0.0
                and hidden_z == 0
                and all(
                    (not need_o or item.outline_confirmed)
                    and (not need_g or item.grade is not None)
                    and (not need_c or item.category is not None)
                    and (not complete or item.exact_price is not None)
                    for item in board if item.cells == max_board_c
                )):
            return None, 'max_cells_reveal_known', True
        sigs: list[tuple[int, str, str]] = []
        target_prices = np.zeros(SCENARIOS, dtype=float)
        is_z_mask = np.zeros(SCENARIOS, dtype=bool)
        for s in range(SCENARIOS):
            c_arr = dist.item_cells[s] if dist.item_cells.shape[1] else np.zeros(0, dtype=int)
            p_arr = dist.corrected[s] if dist.corrected.shape[1] else np.zeros(0)
            b_max_c = int(c_arr.max()) if c_arr.size else 0
            b_idxs = np.flatnonzero(c_arr == b_max_c) if b_max_c > 0 else np.zeros(0, dtype=int)
            j = int(b_idxs[int(np.argmax(p_arr[b_idxs]))]) if b_idxs.size else -1
            uz_c = round(float(dist.unseen_z_cells[s] / max(1, dist.unseen_z_count[s]))) if dist.unseen_z_count[s] > 0 else 0
            if dist.unseen_z_count[s] > 0 and uz_c >= b_max_c:
                target_prices[s] = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
                is_z_mask[s] = True
                o_t = 0 if uz_c <= 2 else (1 if uz_c <= 4 else (2 if uz_c <= 6 else 3))
                sigs.append((o_t, 'Z', str(dist.unseen_z_cats[s, 0])))
            elif j >= 0:
                target_prices[s] = float(p_arr[j])
                is_z_mask[s] = (str(dist.qualities[s, j]) == 'Z')
                o_c = int(dist.item_cells[s, j])
                o_t = 0 if o_c <= 2 else (1 if o_c <= 4 else (2 if o_c <= 6 else 3))
                sigs.append((o_t, str(dist.qualities[s, j]), str(dist.categories[s, j])))
            else:
                target_prices[s] = float(dist.non_z_density * 9.0)
                sigs.append((3, 'S', ''))
        return (
            _best_reveal_keys(sigs, target_prices, is_z_mask, context, need_o, need_g, need_c, complete),
            f'max_cells_reveal_{"P" if complete else ""}{"O" if need_o else ""}{"G" if need_g else ""}{"C" if need_c else ""}',
            True,
        )

    if cat_pick := re.search(r'随机选择([1-9])种品类.*(?:完整信息|完整情报|品质|轮廓)', line):
        k_cats = int(cat_pick[1])
        complete = '完整信息' in line or '完整情报' in line
        need_g = '品质' in line or complete
        need_o = '轮廓' in line or complete
        attrs_revealed_cats = {
            f.group for f in known_facts if f.scope == 'category' and f.metric == 'attrs_revealed'
        }
        unknown_cats = {
            item.category for item in board
            if item.category is not None and (
                (need_g and item.grade is None)
                or (need_o and not item.outline_confirmed)
                or (complete and item.exact_price is None)
            )
        }
        open_cats = tuple(
            cat for cat in CATEGORIES
            if (
                cat not in dist.closed_categories
                and (complete or cat not in dist.complete_categories)
                and (complete or need_o or cat not in attrs_revealed_cats)
            ) or cat in unknown_cats
        )
        has_unseen = float(dist.non_z_missing.mean() + dist.unseen_z_cells.mean()) >= 2.0
        if not open_cats or (not unknown_cats and not has_unseen):
            return None, f'select_{k_cats}_cat_reveal_known', True
        k_eff = min(k_cats, len(open_cats))
        combos = list(combinations(open_cats, k_eff))
        if len(combos) > 5:
            rng = np.random.default_rng(9401)
            chosen_indices = rng.choice(len(combos), size=5, replace=False)
            combos = [combos[int(idx)] for idx in chosen_indices]
        total_vw = max(context.total_val_weight, 1.0)
        cat_masks = {cat: (dist.categories == cat) for cat in open_cats}
        draws: list[list[object]] = []
        step = 450_000 if need_g else 600_000
        for combo in combos:
            combo_set = set(combo)
            v_frac = sum(context.cat_val_shares.get(c, 0.0) for c in combo_set) / total_vw
            mask = np.zeros_like(dist.categories, dtype=bool)
            for c in combo_set:
                mask |= cat_masks[c]
            row_keys: list[object] = []
            values = np.zeros(SCENARIOS, dtype=float)
            z_counts = np.zeros(SCENARIOS, dtype=int)
            for s in range(SCENARIOS):
                z_hits = int((dist.qualities[s][mask[s]] == 'Z').sum()) if mask.shape[1] else 0
                zv = 0.0
                for slot in range(int(dist.unseen_z_count[s])):
                    if dist.unseen_z_cats[s, slot] in combo_set:
                        z_hits += 1
                        zv += float(dist.unseen_z_price[s] / max(1, dist.unseen_z_count[s]))
                board_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                unseen_v = float(dist.non_z_missing[s] * dist.non_z_density * v_frac)
                values[s] = board_v + zv + unseen_v
                z_counts[s] = min(2, z_hits)
                if not complete:
                    row_keys.append((min(2, z_hits), round(values[s] / step)))
            if complete:
                candidates = (_quantile_bins(values, context.weights, 4), list(z_counts))
                draws.append(max(candidates, key=lambda keys: _eval_partition_cv(context, keys)))
            else:
                draws.append(row_keys)
        return draws, f'select_{k_cats}_cat_{"complete" if complete else ("grades" if need_g else "outlines")}', True

    if '随机显示' in line or ('轮廓' in line and '最高' not in line):
        n = clue_reveal_count(line)
        complete = '完整信息' in line or '完整情报' in line
        need_o = '轮廓' in line or complete
        need_g = '品质' in line or complete
        need_c = '品类' in line or complete
        need_p = complete
        batch_round = round_no if _is_unrestricted_batch_reveal(line) else None
        return _reveal_key_groups(n, need_o, need_g, need_c, need_p, dist, context, round_no=batch_round), (
            f'reveal_{n}_{"P" if need_p else ""}{"O" if need_o else ""}{"G" if need_g else ""}{"C" if need_c else ""}'
        ), True

    if re.search(r'(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?藏品(?:的)?价值', line):
        if any(item.exact_price is not None and item.highest_quality for item in board):
            return None, 'highest_grade_value_known', True
        top_g = dist.top_grades[0] if len(dist.top_grades) == 1 else None
        hidden_top = _hidden_grade_count(board, known_facts, dist, top_g) if top_g else 1
        top_metrics = {f.metric: f.value for f in known_facts if top_g and (f.scope, f.group) == ('grade', top_g)}
        dims_done = bool(top_g and complete_scope_dimensions(board, 'grade', top_g, top_metrics, dist.top_grades))
        seen_top, _ = _seen_grade_stats(board, dist, top_g) if top_g else ((), 0)
        no_ungraded_top = bool(top_g) and not any(
            item.grade is None and dist.qualities.shape[1] > idx and bool(np.any(dist.qualities[:, idx] == top_g))
            for idx, item in enumerate(dist.sampled)
        )
        no_hidden_top = (
            top_g is not None and hidden_top == 0 and no_ungraded_top
            and (float(dist.unseen_z_count.sum()) == 0.0 if top_g == 'Z'
                 else (dims_done or float(dist.non_z_missing.max()) <= 0.0))
        )
        if top_g is not None and seen_top and all(item.exact_price is not None for item in seen_top) and no_hidden_top:
            return None, 'highest_grade_value_known', True
        hidden_z = _hidden_grade_count(board, known_facts, dist, 'Z')
        if (top_g == 'Z' or 'Z' in dist.top_grades) and hidden_z > 0 and float(dist.unseen_z_count.sum()) == 0.0:
            draws = _synth_value_draws(context, sigma=920_000.0, n_bins=7, max_resolved=0.82)
            if draws is not None:
                return draws, 'highest_grade_value', True
        if top_g == 'S' and not seen_top and hidden_top > 0:
            draws = _synth_value_draws(context, sigma=380_000.0, n_bins=6, max_resolved=0.68)
            if draws is not None:
                return draws, 'highest_grade_value', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        vals = np.zeros(SCENARIOS, dtype=float)
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                vals[s] = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
            elif ranks.shape[1]:
                max_rank = int(ranks[s].max())
                idxs = np.flatnonzero(ranks[s] == max_rank)
                vals[s] = float(dist.corrected[s, idxs].max()) if idxs.size else 0.0
        return _quantile_bins(vals, context.weights, max_bins=7), 'highest_grade_value', True

    if re.search(r'(?:占格最多|占用格数最多|最大占格)(?:的)?藏品(?:的)?价值', line):
        answers = _max_cells_value_answers(dist)
        if all(price is None for row in answers for price in row):
            return None, 'max_cells_value_unknown', True
        keys = [tuple(None if price is None else round(price / 250_000) for price in row) for row in answers]
        return keys, 'max_cells_value', True

    return None, 'other', False


def _reveal_key_groups(
    n: int, need_o: bool, need_g: bool, need_c: bool, need_p: bool,
    dist: ScenarioDistribution, context: VoiContext, *, round_no: int | None = None,
) -> list[list[object]] | None:
    est_unseen_items = max(0, round(float(dist.non_z_missing.mean() + dist.unseen_z_cells.mean()) / 3.2))
    unpriced_board = [
        idx for idx, item in enumerate(dist.sampled)
        if not (
            (not need_o or item.outline_confirmed)
            and (not need_g or item.grade is not None)
            and (not need_c or item.category is not None)
            and (not need_p or item.exact_price is not None)
        )
    ]
    pool_n = len(unpriced_board) + est_unseen_items
    if pool_n <= 0:
        return None
    hit = min(n, pool_n)
    # Preserve the calibrated early-opening model; use actual subsets once the
    # board is sufficiently revealed for synthetic total-value noise to dominate.
    if need_p and dist.cells >= 55:
        # Sample the actual unknown items rather than adding noise to the total.
        # Each scenario can have a different number of hidden Z items.
        groups = []
        for draw in range(len(context.reveal_noises)):
            rng = np.random.default_rng(9600 + draw)
            observed = np.zeros(SCENARIOS, dtype=float)
            selected = rng.choice(pool_n, size=hit, replace=False)
            for s in range(SCENARIOS):
                hidden_z = min(est_unseen_items, int(dist.unseen_z_count[s]))
                hidden_nz = est_unseen_items - hidden_z
                unseen_nz_price = (float(dist.non_z_missing[s]) * dist.non_z_density / hidden_nz
                                   if hidden_nz else 0.0)
                unseen_z_price = (float(dist.unseen_z_price[s]) / hidden_z if hidden_z else 0.0)
                for index in selected:
                    index = int(index)
                    if index < len(unpriced_board):
                        observed[s] += float(dist.corrected[s, unpriced_board[index]])
                    elif index - len(unpriced_board) < hidden_z:
                        observed[s] += unseen_z_price
                    else:
                        observed[s] += unseen_nz_price
            groups.append(_quantile_bins(observed, context.weights, 5))
        return groups
    board_var = float(np.var(dist.corrected.sum(axis=1))) if dist.corrected.shape[1] else 0.0
    unseen_var = float(np.var(np.maximum(0.0, context.values - dist.corrected.sum(axis=1))))
    tot_var = board_var + unseen_var
    if tot_var <= 0:
        return None
    early_batch = round_no in (1, 2) and dist.cells < 55 and n >= 3
    o_w = (0.22 if (need_g or need_c or early_batch) else 0.12) if need_o else 0.0
    attr_r2 = 1.0 if need_p else min(0.84, o_w + (0.48 if need_g else 0.0) + (0.14 if need_c else 0.0))
    if unpriced_board:
        board_r2 = (len(unpriced_board) / pool_n) * (min(n, len(unpriced_board)) / len(unpriced_board)) * attr_r2 * (len(unpriced_board) / max(1, len(dist.sampled)))
    else:
        board_r2 = 0.0
    unseen_r2 = (hit * (est_unseen_items / pool_n) / max(1, est_unseen_items)) * attr_r2
    if early_batch and n >= 4 and need_o and need_p:
        # Exact prices also identify expensive unseen items in an early batch.
        unseen_r2 = min(1.0, unseen_r2 * 1.12)
    resolved = max(0.01, min(0.95, (board_var * board_r2 + unseen_var * unseen_r2) / tot_var))
    std_v = float(np.std(context.values))
    if std_v <= 0:
        return None
    scale = std_v * np.sqrt((1.0 - resolved) / resolved)
    groups: list[list[object]] = []
    for noise in context.reveal_noises:
        obs = context.values + noise * scale
        edges = np.quantile(obs, np.linspace(0, 1, 6))
        groups.append([int(np.searchsorted(edges[1:-1], x)) for x in obs])
    return groups


def _is_unrestricted_batch_reveal(line: str) -> bool:
    return bool(re.fullmatch(r'随机显示\d+件藏品的(?:轮廓|品质|品类|完整信息|完整情报|和|、|,|，)+', line))


def _early_coverage_option_bonus(title: str, kind: str, dist: ScenarioDistribution,
                                 context: VoiContext, round_no: int | None) -> int:
    """Bounded option value from coverage gained early in a match."""
    if (round_no == 1 and dist.cells < 20 and context.bid_ceiling >= STARTING_BID
            and kind.startswith('category_') and kind.endswith('_outline')):
        # An early category map also makes later clues useful. Value only the
        # expected coverage of that category, independently of total-value inference.
        category = kind.removeprefix('category_').removesuffix('_outline')
        share = context.cat_cell_shares.get(category, 0.0) / max(1.0, context.total_cell_weight)
        new_cells = float(dist.non_z_missing.mean()) * share
        return min(12_000, round(600 * new_cells))
    match = re.fullmatch(r'reveal_(\d+)_(P?O[G]?[C]?)', kind)
    if (match is None or not _is_unrestricted_batch_reveal(clue_title_key(title))
            or round_no not in (1, 2) or dist.cells >= 55
            or context.bid_ceiling < STARTING_BID):
        return 0
    n, fields = int(match[1]), match[2]
    if n < 4:
        return 0
    # Account only for still-unseen items, rather than rewarding already visible items.
    unseen_items = max(0.0, float(dist.non_z_missing.mean() + dist.unseen_z_cells.mean()) / 3.2)
    gain_cells = min(n * 3.0, unseen_items * 3.0, max(0.0, 75.0 - dist.cells))
    per_cell = 1_200 if 'P' in fields else 800 if 'G' in fields or 'C' in fields else 600
    return min(22_000, round(gain_cells * per_cell))


def _pairing_option_bonus(
    title: str, base_voi: int, dist: ScenarioDistribution, known_facts: tuple[Fact, ...],
    context: VoiContext, round_no: int | None, reach: float | None = None,
) -> int:
    """按剩余可达线索窗口折算配对机会，缺少阶段记录时沿用旧回放口径。"""
    if round_no not in (1, 2, 3, 4) or (reach is None and round_no > 2) or reach == 0:
        return 0
    line = clue_title_key(title)
    if '随机' in line:
        return 0
    scope = clue_scope(line)
    metric = question_metric(line)
    if scope not in (('all', ''), ('grade', 'S'), ('grade', 'Z')) or metric not in ('count', 'cells', 'per_item', 'per_cell'):
        return 0
    already = {(fact.scope, fact.group, fact.metric) for fact in known_facts}
    if {COMPLEMENT.get(metric), 'total', metric} & {m for sc, gr, m in already if (sc, gr) == scope}:
        return 0
    axis, group = scope
    if axis != 'all' and len(context.values) != len(dist.qualities):
        # A resampled decision matrix has no aligned per-item draws.
        return 0
    if axis == 'all':
        total_keys = [round(float(v) / 450_000) for v in context.values]
    elif group == 'Z':
        mask = dist.qualities == 'Z'
        total_keys = [
            round(float(((dist.corrected[s] * mask[s]).sum() + dist.unseen_z_price[s]) / 450_000))
            for s in range(SCENARIOS)
        ]
    else:
        gi = _NON_Z_GRADES.index('S')
        mask = dist.qualities == 'S'
        totals = (dist.corrected * mask).sum(axis=1) + context.nz_grade_values[:, gi]
        total_keys = _adaptive_value_bins(totals, context.weights, total=True)
    total_voi = _eval_partition_cv(context, total_keys)
    cap = (8_000, 4_500, 3_000, 1_500)[round_no - 1]
    weight = 1. if reach is None else min(1., reach / 4)
    return min(round(cap * weight), round(.09 * weight * max(0, total_voi - base_voi)))


def _whole_valuation_answer_keys(metric: str, dist: ScenarioDistribution, context: VoiContext) -> list[object]:
    """Model the card's units when the bidding proxy uses occupancy or whole-box value."""
    area = np.maximum(dist.used_cells, dist.cells) + dist.accounted_cells + dist.non_z_missing + dist.unseen_z_cells
    missing_non_z_count = np.rint((context.nz_cells_grade / context.nz_avg_cells).sum(axis=1))
    hidden_accounted_count = np.rint(dist.accounted_cells / 3.2)
    count = len(dist.sampled) + hidden_accounted_count + missing_non_z_count + dist.unseen_z_count
    cells = dist.whole.get('cells', area)
    count = dist.whole.get('count', count)
    if metric in ('per_cell', 'per_item'):
        denominator = np.broadcast_to(cells if metric == 'per_cell' else count, context.values.shape)
        rates = np.divide(context.values, denominator, out=np.zeros_like(context.values), where=denominator > 0)
        return _adaptive_value_bins(rates, context.weights)
    quantity = cells if metric == 'cells' else count
    return _material_quantile_bins(np.broadcast_to(quantity, context.values.shape), context.weights,
                                   minimum_span=2.0, max_bins=5)


def _numeric_answer_keys(
    scope: tuple[str, str], metric: str, keys: list[object] | None, kind: str, supported: bool,
) -> list[object] | None:
    if not supported:
        return None
    if keys is None:
        return []
    axis, group = scope
    expected_kind = '_'.join(part for part in (axis, group, metric) if part)
    if kind != expected_kind:
        return None
    if metric == 'count' and axis in ('category', 'size'):
        # Their current decision proxy exposes cells, so keep the count score unmodeled.
        return None
    if axis == 'grade' and group == 'Z' and isinstance(keys[0], list):
        # The fallbacks here observe simulated value with noise, without modeling an actual answer.
        return None
    return keys


def _later_opportunities(round_no: int | None, phase: str | None, available: int) -> int:
    """Count remaining buy/auction windows, limited by affordable 6k follow-ups."""
    if round_no not in (1, 2, 3, 4) or phase not in ('buy', 'clue'):
        return 0
    windows = 2 * (4 - round_no) + int(phase == 'buy')
    return min(windows, max(0, available) // 6_000)


def _expected_windows(round_no: int | None, phase: str | None, windows: int) -> float:
    """217 historical games reached rounds 1..4 in counts 217/217/135/105.

    Condition on this round being reached. A same-round auction precedes
    the next round, even when the game then ends early.
    """
    if not windows or round_no not in (1, 2, 3, 4):
        return 0.
    reached = (217, 217, 135, 105)
    stages = ([1.] if phase == 'buy' else [])
    for count in reached[round_no:]:
        stages.extend([count / reached[round_no - 1]] * 2)
    return sum(stages[:windows])


def _forward_value(ctx, dist, answers, gain, scope, metric, facts, reach):
    """Conservative decision-value floor, not a payout prediction.

    Compare the card with and without a later reading of board coverage.
    Subtract what that reading alone would tell us. Only use simulated
    observations, never the actual next board or settlement.
    """
    if not answers or not gain or gain <= 0 or isinstance(answers[0], list):
        return 0
    known = {f.metric for f in facts if (f.scope, f.group) == scope}
    if metric in known or 'total' in known:
        return 0
    whole = scope == ('all', '')
    paired = COMPLEMENT.get(metric) in known
    direct = whole and (metric in ('per_cell', 'per_item', 'total') or paired)
    # Don't pay for a second copy of known coverage. As outlines fill in,
    # less new information can arrive from a further coverage reading.
    dimension = 'count' if metric == 'per_item' else 'cells'
    unknown = max(0., min(1., float(np.mean(dist.non_z_missing + dist.unseen_z_cells)) / 90))
    if (reach and unknown and len(ctx.values) == len(dist.used_cells)
            and not paired and not (whole and metric == 'total') and metric != dimension
            and dimension not in dist.whole and not any(
                f.scope == 'all' and f.metric == dimension for f in facts)):
        later = _whole_valuation_answer_keys(dimension, dist, ctx)
        if len(set(later)) > 1:
            joint = _valuation_gain_cv(ctx, list(zip(answers, later)))
            marginal = max(0, joint - _valuation_gain_cv(ctx, later))
            # Discount for early termination, competing bidders and overlap.
            chance = unknown * (1 - .85 ** reach)
            gain += chance * (min(2 * gain, marginal) - gain)
    # Only a small part of a reduction in absolute error translates into
    # avoided overpayment. Cap any increase even for very uncertain boards.
    if direct:
        rate, cap = .04, 20_000
    elif paired or metric == 'total':
        rate, cap = .025, 14_000
    else:
        rate, cap = .016, 10_000
    return min(cap, round(rate * gain))


def evaluate_clue_voi(
    title: str, price: int, dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    cost: int = ENTRY_FEE + 12_000, context: VoiContext | None = None, *, round_no: int | None = None,
    revealed_hv_fields: frozenset[str] = frozenset(),
    phase: str | None = None, available: int = 100_000,
) -> VoiEvaluation:
    """估算单张候选线索对终拍决策的期望信息价值（金币）。"""
    if dist.whole_value is not None or not dist.priced:
        return VoiEvaluation(title, 'unready', 0, -price, '盘面未具备线索估值前提', supported=False)
    ctx = context or build_voi_context(dist, catalog, cost)
    line = clue_title_key(title)
    scope = clue_scope(line) if '随机' not in line else None
    metric = question_metric(line) if scope is not None else None
    can_gain_from_bidding = ctx.can_gain_from_bidding
    unavailable_reason = '可出价档位内无可改善的终拍动作'
    if not can_gain_from_bidding and metric is None:
        return VoiEvaluation(title, 'bid_unactionable', 0, -price, unavailable_reason)
    keys, kind, supported = _partition_keys_for_clue(title, dist, board, known_facts, ctx, revealed_hv_fields,
                                                    round_no=round_no)
    answers = _numeric_answer_keys(scope, metric, keys, kind, supported) if metric and scope else None
    valuation_gain = None if answers is None else (_valuation_gain_cv(ctx, answers) if answers else 0)
    if not can_gain_from_bidding:
        return VoiEvaluation(title, 'bid_unactionable', 0, -price, unavailable_reason,
                             valuation_error_reduction=valuation_gain)
    if not supported:
        return VoiEvaluation(title, kind, 0, -price, '暂未纳入 VOI 模型，沿用规则兜底', supported=False)
    if kind == 'max_cells_value_unknown':
        return VoiEvaluation(title, kind, 0, -price, '无法从当前盘面建立最大占格藏品价格分布', supported=True)
    if keys is None:
        return VoiEvaluation(title, kind, 0, -price, '该项信息已明确，VOI 为 0',
                             valuation_error_reduction=valuation_gain)
    if isinstance(keys[0], list):
        voi = round(sum(_eval_partition_cv(ctx, draw) for draw in keys) / len(keys))
    else:
        reveal = scoped_reveal(line)
        if reveal and reveal[0] == ('all', ''):
            voi = _eval_reveal_partition(ctx, keys, dist, outline='outline' in reveal[1])
        else:
            quantity_card = re.fullmatch(r'grade_[SABC]_(?:count|cells)', kind) is not None
            voi = _eval_partition_cv(ctx, keys, pooled_bid_weight=0.20 if quantity_card else 0.0,
                                     random_answers=kind == 'max_cells_value')
    windows = _later_opportunities(round_no, phase, available - price)
    reach = _expected_windows(round_no, phase, windows)
    pairing_bonus = _pairing_option_bonus(title, voi, dist, known_facts, ctx, round_no,
                                          reach if phase is not None else None)
    coverage_bonus = _early_coverage_option_bonus(title, kind, dist, ctx, round_no)
    voi += pairing_bonus + coverage_bonus
    forward = 0
    if phase in ('buy', 'clue') and round_no in (1, 2, 3, 4) and valuation_gain and voi < 20_000:
        floor = _forward_value(ctx, dist, answers, valuation_gain, scope, metric, known_facts, reach)
        forward = max(0, floor - voi)
        voi += forward
    net = voi - price
    components = []
    if pairing_bonus:
        components.append(f'配对期权 +{pairing_bonus:,}')
    if coverage_bonus:
        components.append(f'早期覆盖期权 +{coverage_bonus:,}')
    if forward:
        components.append(f'终拍估价保护 +{forward:,}，后续可负担线索窗口 {windows}')
    suffix = f'（含{"、".join(components)}）' if components else ''
    return VoiEvaluation(title, kind, voi, net, f'VOI {voi:,}{suffix}，净值 {net:+,}',
                         valuation_error_reduction=valuation_gain, forward_bonus=forward, later_opportunities=windows)


def rank_clues_by_voi(
    clues: tuple[Clue, ...], dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    cost: int = ENTRY_FEE + 12_000, *, round_no: int | None = None, revealed_hv_fields: frozenset[str] = frozenset(),
    profit_floor: int = 500_000, bid_ceiling: int = int(VOI_BID_GRID[-1]),
    bid_ceilings: Mapping[int, int] | None = None,
    phase: str | None = None, available: int = 100_000,
) -> dict[int, VoiEvaluation]:
    """批量评估一轮候选线索的 VOI 与净值，返回按 slot 索引的结果。"""
    if not clues or dist.whole_value is not None or not dist.priced:
        return {
            c.slot: VoiEvaluation(c.text, 'unready', 0, -c.price, '盘面未具备线索估值前提', supported=False)
            for c in clues
        }
    ctx = build_voi_context(dist, catalog, cost, profit_floor=profit_floor, bid_ceiling=bid_ceiling)
    return {
        c.slot: evaluate_clue_voi(c.text, c.price, dist, board, known_facts, catalog, cost,
                                 replace(ctx, bid_ceiling=bid_ceilings[c.slot]) if bid_ceilings else ctx, round_no=round_no,
                                 revealed_hv_fields=revealed_hv_fields, phase=phase, available=available)
        for c in clues
    }
