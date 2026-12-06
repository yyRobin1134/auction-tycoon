from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from itertools import combinations
import re

from .board import BoardItem
from .facts import (COMPLEMENT, Fact, clue_scope, clue_title_key, is_highest_complete_clue, is_highest_grade_question,
                    is_highest_shape_clue, is_highest_value_reveal_clue, match_max_cells_clue, question_metric)
from .strategy import BID_STEP, Clue, ENTRY_FEE, STARTING_BID, clue_reveal_count
from .screen import CATEGORIES
from .valuation import ARCHIVED_GRADE_COUNTS, GRADE_ORDER, SCENARIOS, Collectible, ScenarioDistribution, complete_scope_dimensions

# 18 局去重结算样本的对手获拍支出分位与 对手支出/盲盒实值 比例分位（兼顾溢价陷阱风险）。
RIVAL_SPEND_QUANTILES: tuple[float, ...] = (
    3_500_000.0, 3_800_000.0, 4_350_000.0, 5_550_000.0, 5_740_000.0, 6_050_000.0, 7_150_000.0,
)
RIVAL_RATIO_QUANTILES: tuple[float, ...] = (0.60, 0.69, 0.72, 0.84, 0.89, 1.15, 1.27)
VOI_LOSS_WEIGHT = 2.0
VOI_BID_GRID = np.concatenate(([0.0], np.arange(STARTING_BID, 12_600_000 + BID_STEP, BID_STEP, dtype=float)))
_NON_Z_GRADES = ('C', 'B', 'A', 'S')


@dataclass(frozen=True)
class VoiEvaluation:
    """单张候选线索的信息价值（VOI）评估结果。"""
    title: str
    kind: str
    voi: int
    net_value: int
    reason: str
    supported: bool = True


@dataclass(frozen=True)
class VoiContext:
    """单回合多张候选卡共用的场景收益矩阵与未见区分布缓存。"""
    values: np.ndarray
    weights: np.ndarray
    pnl: np.ndarray
    nz_cells_grade: np.ndarray
    nz_avg_cells: np.ndarray
    nz_densities: dict[str, float]
    nz_grade_values: np.ndarray
    cat_cell_shares: Mapping[str, float]
    total_cell_weight: float
    cat_val_shares: Mapping[str, float]
    total_val_weight: float
    cat_grade_vals: Mapping[str, tuple[float, ...]]
    reveal_noises: tuple[np.ndarray, ...]


def _is_highest_grade_query(line: str) -> bool:
    if '价值' in line or '占格' in line:
        return False
    clean = line.replace('?', '').replace('？', '').strip()
    return is_highest_grade_question(line) or ('最高品质' in clean and '为' in clean)


def _unclipped_values(dist: ScenarioDistribution) -> np.ndarray:
    """计算未做早盘覆盖率折减的场景全盘价值，准确反映首轮揭示线索消减的不确定度。"""
    if dist.whole_value is not None or not dist.priced or ('count' in dist.whole or 'cells' in dist.whole):
        return np.maximum(dist.floor, dist.projected)
    existing = np.maximum(dist.extra - dist.accounted_value, 0.0)
    unseen = np.maximum(dist.non_z_missing * dist.non_z_density + dist.unseen_z_price - existing, 0.0)
    return np.maximum(dist.floor, dist.modeled + unseen)


def _pnl_matrix(
    values: np.ndarray, cost: int,
    *, z_present: np.ndarray | None = None,
    rival_spends: tuple[float, ...] = RIVAL_SPEND_QUANTILES,
    rival_ratios: tuple[float, ...] = RIVAL_RATIO_QUANTILES,
) -> np.ndarray:
    """按整盒能否稳定跨过对手竞争上沿（5M–5.8M）评估期望收益矩阵，同时识别 Z 与高 S 右尾。"""
    ratios = np.asarray(rival_ratios, dtype=float)
    base_spends = np.asarray(rival_spends, dtype=float)
    r_cond = np.clip(values[:, None] * ratios[None, :], STARTING_BID, 12_500_000.0)
    # 高价值右尾（>5.5M，无论来自 Z 还是多 S/高 S）都会吸引对手跟进到更高竞价走廊。
    right_tail_pressure = 1.0 + 0.06 * np.tanh((values - 5_500_000.0) / 1_200_000.0)
    if z_present is not None:
        right_tail_pressure = np.where(z_present, np.maximum(right_tail_pressure, 1.03), right_tail_pressure)
    r_uncond = np.clip(base_spends[None, :] * right_tail_pressure[:, None], STARTING_BID, 10_000_000.0)
    rivals = np.concatenate([r_cond, r_uncond], axis=1)
    pass_comp = np.maximum(0.0, (rivals - values[:, None]) // 4.0)
    pay = np.maximum(STARTING_BID, rivals)
    win_raw = values[:, None] - pay - cost
    win_u = np.where(win_raw < -cost, -cost + VOI_LOSS_WEIGHT * (win_raw + cost), win_raw)
    lose_u = pass_comp - cost
    won = VOI_BID_GRID[:, None, None] >= rivals[None, :, :]
    return np.where(won, win_u[None, :, :], lose_u[None, :, :]).mean(axis=2).T


def _non_z_composition(
    dist: ScenarioDistribution, catalog: tuple[Collectible, ...],
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float], float, dict[str, float], float, dict[str, tuple[float, ...]], np.ndarray, np.ndarray]:
    """为未见非 Z 占格抽样品质构成与单品质量方差，识别无 Z 高 S 右尾行情。"""
    nz_cat = dist.non_z_catalog or tuple(row for row in catalog if row.grade != 'Z')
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
        g_weight = float(ARCHIVED_GRADE_COUNTS[grade])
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
    nz_cells = dist.non_z_missing[:, None] * mix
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
    return nz_cells, avg_cells_arr, full_densities, cat_cells, tot_cw, cat_vals, tot_vw, cat_grade_shares, delta_v, nz_grade_values


def build_voi_context(dist: ScenarioDistribution, catalog: tuple[Collectible, ...],
                      cost: int = ENTRY_FEE + 12_000) -> VoiContext:
    """构建本轮复用的 VOI 上下文，将多张线索的并行评估压缩到毫秒级。"""
    nz_cells, avg_cells, densities, cat_cells, tot_cw, cat_vals, tot_vw, cat_grade_vals, delta_v, nz_grade_values = _non_z_composition(dist, catalog)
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
        nz_avg_cells=avg_cells,
        nz_densities=densities,
        nz_grade_values=nz_grade_values,
        cat_cell_shares=cat_cells,
        total_cell_weight=tot_cw,
        cat_val_shares=cat_vals,
        total_val_weight=tot_vw,
        cat_grade_vals=cat_grade_vals,
        reveal_noises=reveal_noises,
    )


def _eval_partition_cv(context: VoiContext, keys: list[object], n_folds: int = 4) -> int:
    """采用分层 K 折交叉验证评估分组决策增益，消除小样本桶选档位造成的过拟合虚高。"""
    weights = context.weights
    total_w = float(weights.sum())
    if total_w <= 0:
        return 0
    buckets: dict[object, list[int]] = defaultdict(list)
    for idx, key in enumerate(keys):
        buckets[key].append(idx)
    if len(buckets) <= 1:
        return 0
    pnl = context.pnl
    folds = np.arange(len(context.values)) % n_folds
    base_cv = after_cv = 0.0
    for fold in range(n_folds):
        val_mask = folds == fold
        tr_mask = ~val_mask
        w_tr = weights * tr_mask
        w_val = weights * val_mask
        tr_sum = float(w_tr.sum())
        if tr_sum <= 0 or float(w_val.sum()) <= 0:
            continue
        b0 = int(np.argmax(w_tr @ pnl))
        base_cv += float(w_val @ pnl[:, b0])
        for idxs in buckets.values():
            arr = np.asarray(idxs, dtype=int)
            g_tr = w_tr[arr]
            g_val = w_val[arr]
            if float(g_val.sum()) <= 0:
                continue
            bg = int(np.argmax(g_tr @ pnl[arr])) if float(g_tr.sum()) >= tr_sum * 0.015 else b0
            after_cv += float(g_val @ pnl[arr, bg])
    return round(max(0.0, (after_cv - base_cv) / total_w))


def _partition_keys_for_clue(
    title: str, dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], context: VoiContext,
) -> tuple[list[object] | None, str, bool]:
    line = clue_title_key(title)
    scope = clue_scope(line)
    values = context.values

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
        if dist.max_price is not None or any(item.highest_value and item.exact_price is not None for item in board):
            return None, 'highest_value_known', True
        b_max = dist.corrected.max(axis=1) if dist.corrected.shape[1] else np.zeros(SCENARIOS)
        b_idx = dist.corrected.argmax(axis=1) if dist.corrected.shape[1] else np.zeros(SCENARIOS, dtype=int)
        complete = '完整' in line
        need_g = '品质' in line or complete
        need_c = '品类' in line or complete
        need_o = '轮廓' in line or complete
        keys: list[object] = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0 and dist.unseen_z_price[s] / dist.unseen_z_count[s] > b_max[s]:
                p_est = round(float(dist.unseen_z_price[s] / dist.unseen_z_count[s]) / 300_000)
                keys.append((
                    'Z' if need_g else '',
                    str(dist.unseen_z_cats[s, 0]) if need_c else '',
                    round(float(dist.unseen_z_cells[s] / dist.unseen_z_count[s])) if need_o else 0,
                    p_est if complete else 0,
                ))
            else:
                j = int(b_idx[s]) if dist.corrected.shape[1] else -1
                if j >= 0:
                    keys.append((
                        str(dist.qualities[s, j]) if need_g else '',
                        str(dist.categories[s, j]) if need_c else '',
                        int(dist.item_cells[s, j]) if need_o else 0,
                        round(float(b_max[s]) / 300_000) if complete else 0,
                    ))
                else:
                    keys.append(('none',))
        return keys, 'highest_value', True

    if is_highest_shape_clue(title) or is_highest_complete_clue(line):
        complete = is_highest_complete_clue(line)
        if complete and all(item.exact_price is not None for item in board if item.grade in dist.top_grades or item.highest_quality):
            if len(dist.top_grades) == 1 and dist.top_grades[0] in dist.accounted_grades:
                return None, 'highest_complete_known', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        board_max_rank = ranks.max(axis=1) if ranks.shape[1] else np.zeros(SCENARIOS, dtype=int)
        keys = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                keys.append(('Z', round(float(dist.unseen_z_cells[s])), round(float(dist.unseen_z_price[s]) / 300_000) if complete else 0))
            else:
                idxs = np.flatnonzero(ranks[s] == board_max_rank[s]) if ranks.shape[1] else np.array([])
                if idxs.size:
                    j = int(idxs[0])
                    keys.append((str(dist.qualities[s, j]), int(dist.item_cells[s, j]),
                                 round(float(dist.corrected[s, j]) / 300_000) if complete else 0))
                else:
                    keys.append(('S', 4, 0))
        return keys, ('highest_complete' if complete else 'highest_shape'), True

    if m_hgc := re.search(r'(?:最高品质|品质最高|最高稀有度|稀有度最高).*占格数(?:为)?(\d+|\?)?', line):
        if m_hgc.group(1) and m_hgc.group(1).isdigit():
            return None, 'highest_grade_cells_known', True
        if len(dist.top_grades) == 1 and dist.top_grades[0] in dist.accounted_grades:
            top_g = dist.top_grades[0]
            if all(item.outline_confirmed and item.cells is not None for item in board if item.grade == top_g):
                return None, 'highest_grade_cells_known', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        board_max_rank = ranks.max(axis=1) if ranks.shape[1] else np.zeros(SCENARIOS, dtype=int)
        keys = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                keys.append(('Z', round(float(dist.unseen_z_cells[s] / max(1, dist.unseen_z_count[s])))))
            else:
                idxs = np.flatnonzero(ranks[s] == board_max_rank[s]) if ranks.shape[1] else np.array([])
                if idxs.size:
                    j = int(idxs[0])
                    keys.append((str(dist.qualities[s, j]), int(dist.item_cells[s, j])))
                else:
                    keys.append(('S', 4))
        return keys, 'highest_grade_cells', True

    if scope is not None and '随机' not in line:
        axis, group = scope
        metric = question_metric(line)
        already = {(fact.scope, fact.group, fact.metric) for fact in known_facts}
        scope_metrics = {fact.metric: fact.value for fact in known_facts if (fact.scope, fact.group) == (axis, group)}
        is_paired = metric in ('per_item', 'per_cell') and (
            (axis, group, COMPLEMENT.get(metric)) in already
            or (axis == 'grade' and bool(complete_scope_dimensions(board, axis, group, scope_metrics)))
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
            if metric in ('per_item', 'per_cell'):
                paired = ('all', '', 'count' if metric == 'per_item' else 'cells') in already
                step = 450_000 if paired else 650_000
                return [round(float(v) / step) for v in values], f'all_{metric}', True
            if metric in ('count', 'cells'):
                ans = [round(float(dist.used_cells[s] + dist.non_z_missing[s] + dist.unseen_z_cells[s])) // 6
                       for s in range(SCENARIOS)]
                return ans, f'all_{metric}', True
        elif axis == 'grade' and group in GRADE_ORDER:
            if group in dist.absent_grades:
                return None, f'grade_{group}_absent', True
            if metric is None and '轮廓' in line:
                dims_done = bool(complete_scope_dimensions(board, axis, group, scope_metrics))
                all_outline_ok = all(item.outline_confirmed for item in board if item.grade == group)
                if group == 'Z':
                    seen_z_items = sum(1 for item in board if item.grade == 'Z')
                    seen_z_cells = sum(item.cells or len(item.visible_cells) for item in board if item.grade == 'Z')
                    if 'count' in scope_metrics:
                        hidden_z_by_fact = max(0, scope_metrics['count'] - seen_z_items)
                    elif 'cells' in scope_metrics:
                        hidden_z_by_fact = 1 if scope_metrics['cells'] > seen_z_cells else 0
                    else:
                        hidden_z_by_fact = 0
                else:
                    hidden_z_by_fact = 0
                z_unseen_clear = (group != 'Z' or (float(dist.unseen_z_count.sum()) == 0.0 and hidden_z_by_fact == 0))
                if group in dist.accounted_grades and dims_done and all_outline_ok and z_unseen_clear:
                    return None, f'grade_{group}_outline_known', True
                mask = dist.qualities == group
                if group == 'Z':
                    if hidden_z_by_fact > 0 and float(dist.unseen_z_price.sum()) == 0.0:
                        std_v = float(np.std(context.values))
                        if std_v > 0:
                            z_sigma = float(np.sqrt(max(1, hidden_z_by_fact)) * 950_000.0)
                            resolved = max(0.32, min(0.72, (z_sigma ** 2) / max(std_v ** 2, 1.0)))
                            scale = std_v * float(np.sqrt((1.0 - resolved) / resolved))
                            draws: list[list[object]] = []
                            for noise in context.reveal_noises:
                                obs = context.values + noise * scale
                                edges = np.quantile(obs, np.linspace(0, 1, 6))
                                draws.append([int(np.searchsorted(edges[1:-1], x)) for x in obs])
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
                if metric == 'count':
                    if ('grade', 'Z', 'count') in already:
                        return None, 'grade_Z_count_known', True
                    return [int(mask[s].sum() + dist.unseen_z_count[s]) for s in range(SCENARIOS)], 'grade_Z_count', True
                if metric == 'cells':
                    if ('grade', 'Z', 'cells') in already:
                        return None, 'grade_Z_cells_known', True
                    return [int((dist.item_cells[s] * mask[s]).sum() + round(float(dist.unseen_z_cells[s]))) // 2
                            for s in range(SCENARIOS)], 'grade_Z_cells', True
                if metric == 'total' or is_paired:
                    return [round(float(((dist.corrected[s] * mask[s]).sum() + dist.unseen_z_price[s]) / 450_000))
                            for s in range(SCENARIOS)], f'grade_Z_{metric}', True
                if metric in ('per_item', 'per_cell'):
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
                dens = context.nz_densities.get(group, 0.0)
                if metric == 'count':
                    return [int(mask[s].sum() + round(float(context.nz_cells_grade[s, gi] / context.nz_avg_cells[gi]))) // 3
                            for s in range(SCENARIOS)], f'grade_{group}_count', True
                if metric == 'cells':
                    return [int((dist.item_cells[s] * mask[s]).sum() + round(float(context.nz_cells_grade[s, gi]))) // 6
                            for s in range(SCENARIOS)], f'grade_{group}_cells', True
                if metric == 'total' or is_paired:
                    return [round(float(((dist.corrected[s] * mask[s]).sum() + context.nz_grade_values[s, gi]) / 450_000))
                            for s in range(SCENARIOS)], f'grade_{group}_{metric}', True
                if metric in ('per_item', 'per_cell'):
                    step = 220_000 if metric == 'per_item' else 70_000
                    avg_c = max(1.0, float(context.nz_avg_cells[gi]))
                    keys = []
                    for s in range(SCENARIOS):
                        b_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                        b_c = float(mask[s].sum()) if mask.shape[1] else 0.0
                        b_cells = float((dist.item_cells[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                        uz_cells = float(context.nz_cells_grade[s, gi])
                        tot_v = b_v + float(context.nz_grade_values[s, gi])
                        denom = (b_c + uz_cells / avg_c) if metric == 'per_item' else (b_cells + uz_cells)
                        rate = (tot_v / denom) if denom > 0.1 else 0.0
                        keys.append(round(rate / step))
                    return keys, f'grade_{group}_{metric}', True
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
                    return [round(float(board_g[s] + z_g[s] + base_nz[s]) / 450_000) for s in range(SCENARIOS)], f'category_{group}_{metric}', True
                rng = np.random.default_rng(9400 + (CATEGORIES.index(group) if group in CATEGORIES else 0))
                alpha_g = max(0.5, v_frac * 10.0)
                alpha_rest = max(0.5, (1.0 - v_frac) * 10.0)
                draws = []
                for _ in range(4):
                    share = rng.dirichlet((alpha_g, alpha_rest), size=SCENARIOS)[:, 0]
                    draws.append([round(float(board_g[s] + z_g[s] + base_nz[s] * share[s]) / 450_000) for s in range(SCENARIOS)])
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
                cat_rows = [row for row in (dist.non_z_catalog or catalog) if row.category == group and row.grade != 'Z']
                cat_avg_c = max(1.0, sum(row.cells for row in cat_rows) / len(cat_rows)) if cat_rows else 3.2
                base_nz = 0.75 * (dist.non_z_missing * dist.non_z_density) + 0.25 * context.nz_grade_values.sum(axis=1)
                open_count = sum(1 for c in CATEGORIES if c not in dist.complete_categories and c not in dist.closed_categories)
                if dist.cells < 40:
                    # C2: 未配对且未全亮裸均价在低覆盖率下软封顶未见 Z 单件均值，抑制极端样本膨胀。
                    z_g = np.minimum(z_g, 1_500_000.0 * z_c)
                step = 450_000 if metric == 'per_item' else 140_000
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
                    row_keys = []
                    for s in range(SCENARIOS):
                        tot_v = float(board_g[s] + z_g[s] + base_nz[s] * vs[s])
                        nz_cells_s = float(dist.non_z_missing[s] * cs[s])
                        denom = (float(board_c[s] + z_c[s]) + nz_cells_s / cat_avg_c) if metric == 'per_item' else (
                            float(board_cells[s] + z_cells[s]) + nz_cells_s
                        )
                        rate = (tot_v / denom) if denom > 0.1 else 0.0
                        row_keys.append(round(rate / step))
                    draws.append(row_keys)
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
                keys = []
                for s in range(SCENARIOS):
                    zv = (float(dist.unseen_z_price[s])
                          if dist.unseen_z_count[s] > 0 and round(float(dist.unseen_z_cells[s] / dist.unseen_z_count[s])) == target_size
                          else 0.0)
                    board_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                    unseen_v = float(dist.non_z_missing[s] * dist.non_z_density * s_vfrac)
                    keys.append(round((board_v + zv + unseen_v) / 450_000))
                return keys, f'size_{target_size}_{metric}', True
            if metric in ('per_item', 'per_cell'):
                item_step = 550_000.0
                step = item_step if metric == 'per_item' else (item_step / max(1, target_size))
                has_unseen_sz = float(dist.non_z_missing.mean()) > 2.0 and 0.01 < s_cfrac < 0.99
                rng_sz = np.random.default_rng(9600 + target_size)
                alpha_sc = max(0.5, s_cfrac * 6.0)
                alpha_rc = max(0.5, (1.0 - s_cfrac) * 6.0)
                alpha_sv = max(0.5, s_vfrac * 6.0)
                alpha_rv = max(0.5, (1.0 - s_vfrac) * 6.0)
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
        if (max_board_c > 0 and dist.max_cells <= max_board_c and float(dist.unseen_z_count.sum()) == 0.0
                and all(
                    (not need_o or item.outline_confirmed)
                    and (not need_g or item.grade is not None)
                    and (not need_c or item.category is not None)
                    and (not complete or item.exact_price is not None)
                    for item in board if item.cells == max_board_c
                )):
            return None, 'max_cells_reveal_known', True
        keys = []
        for s in range(SCENARIOS):
            c_arr = dist.item_cells[s] if dist.item_cells.shape[1] else np.zeros(0, dtype=int)
            p_arr = dist.corrected[s] if dist.corrected.shape[1] else np.zeros(0)
            b_max_c = int(c_arr.max()) if c_arr.size else 0
            b_idxs = np.flatnonzero(c_arr == b_max_c) if b_max_c > 0 else np.zeros(0, dtype=int)
            j = int(b_idxs[int(np.argmax(p_arr[b_idxs]))]) if b_idxs.size else -1
            uz_c = round(float(dist.unseen_z_cells[s] / max(1, dist.unseen_z_count[s]))) if dist.unseen_z_count[s] > 0 else 0
            if dist.unseen_z_count[s] > 0 and uz_c >= b_max_c:
                p_est = round(float(dist.unseen_z_price[s] / dist.unseen_z_count[s]) / 300_000)
                keys.append((
                    'Z' if need_g else '',
                    str(dist.unseen_z_cats[s, 0]) if need_c else '',
                    uz_c if need_o else 0,
                    p_est if complete else 0,
                ))
            elif j >= 0:
                keys.append((
                    str(dist.qualities[s, j]) if need_g else '',
                    str(dist.categories[s, j]) if need_c else '',
                    int(dist.item_cells[s, j]) if need_o else 0,
                    round(float(p_arr[j]) / 300_000) if complete else 0,
                ))
            else:
                keys.append(('unseen', round(float(dist.non_z_density * 9.0) / 300_000) if complete else 0))
        return keys, f'max_cells_reveal_{"P" if complete else ""}{"O" if need_o else ""}{"G" if need_g else ""}{"C" if need_c else ""}', True

    if cat_pick := re.search(r'随机选择([1-9])种品类.*(?:完整信息|完整情报|品质|轮廓)', line):
        k_cats = int(cat_pick[1])
        complete = '完整信息' in line or '完整情报' in line
        need_g = '品质' in line or complete
        need_o = '轮廓' in line or complete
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
            if (cat not in dist.closed_categories and (complete or cat not in dist.complete_categories))
            or cat in unknown_cats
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
        step = 300_000 if complete else (450_000 if need_g else 600_000)
        for combo in combos:
            combo_set = set(combo)
            v_frac = sum(context.cat_val_shares.get(c, 0.0) for c in combo_set) / total_vw
            mask = np.zeros_like(dist.categories, dtype=bool)
            for c in combo_set:
                mask |= cat_masks[c]
            row_keys: list[object] = []
            for s in range(SCENARIOS):
                z_hits = int((dist.qualities[s][mask[s]] == 'Z').sum()) if mask.shape[1] else 0
                zv = 0.0
                for slot in range(int(dist.unseen_z_count[s])):
                    if dist.unseen_z_cats[s, slot] in combo_set:
                        z_hits += 1
                        zv += float(dist.unseen_z_price[s] / max(1, dist.unseen_z_count[s]))
                board_v = float((dist.corrected[s] * mask[s]).sum()) if mask.shape[1] else 0.0
                unseen_v = float(dist.non_z_missing[s] * dist.non_z_density * v_frac)
                row_keys.append((min(2, z_hits), round((board_v + zv + unseen_v) / step)))
            draws.append(row_keys)
        return draws, f'select_{k_cats}_cat_{"complete" if complete else ("grades" if need_g else "outlines")}', True

    if '随机显示' in line or ('轮廓' in line and '最高' not in line):
        n = clue_reveal_count(line)
        complete = '完整信息' in line or '完整情报' in line
        need_o = '轮廓' in line or complete
        need_g = '品质' in line or complete
        need_c = '品类' in line or complete
        need_p = complete
        return _reveal_key_groups(n, need_o, need_g, need_c, need_p, dist, context), (
            f'reveal_{n}_{"P" if need_p else ""}{"O" if need_o else ""}{"G" if need_g else ""}{"C" if need_c else ""}'
        ), True

    if re.search(r'(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?藏品(?:的)?价值', line):
        if any(item.exact_price is not None and item.highest_quality for item in board):
            return None, 'highest_grade_value_known', True
        ranks = np.select([dist.qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)), default=-1)
        keys = []
        for s in range(SCENARIOS):
            if dist.unseen_z_count[s] > 0:
                val = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
            elif ranks.shape[1]:
                max_rank = int(ranks[s].max())
                idxs = np.flatnonzero(ranks[s] == max_rank)
                val = float(dist.corrected[s, idxs].max()) if idxs.size else 0.0
            else:
                val = 0.0
            keys.append(round(val / 250_000))
        return keys, 'highest_grade_value', True

    if re.search(r'(?:占格最多|占用格数最多|最大占格)(?:的)?藏品(?:的)?价值', line):
        max_board_c = int(dist.item_cells.max()) if dist.item_cells.shape[1] else 0
        if (all(item.exact_price is not None for item in board if item.cells == max_board_c)
                and dist.max_cells <= max_board_c and float(dist.unseen_z_count.sum()) == 0.0
                and max_board_c > 0):
            return None, 'max_cells_value_known', True
        keys = []
        for s in range(SCENARIOS):
            c_arr = dist.item_cells[s] if dist.item_cells.shape[1] else np.zeros(0, dtype=int)
            p_arr = dist.corrected[s] if dist.corrected.shape[1] else np.zeros(0)
            b_max_c = int(c_arr.max()) if c_arr.size else 0
            b_idxs = np.flatnonzero(c_arr == b_max_c) if b_max_c > 0 else np.zeros(0, dtype=int)
            b_val = float(p_arr[b_idxs[0]]) if b_idxs.size else 0.0
            uz_c = round(float(dist.unseen_z_cells[s] / max(1, dist.unseen_z_count[s]))) if dist.unseen_z_count[s] > 0 else 0
            if uz_c >= max(b_max_c, 6) and dist.unseen_z_count[s] > 0:
                val = float(dist.unseen_z_price[s] / dist.unseen_z_count[s])
            elif b_max_c < 9 and dist.non_z_missing[s] > 12:
                val = float(dist.non_z_density * 9.0)
            else:
                val = b_val
            keys.append(round(val / 250_000))
        return keys, 'max_cells_value', True

    return None, 'other', False


def _reveal_key_groups(
    n: int, need_o: bool, need_g: bool, need_c: bool, need_p: bool,
    dist: ScenarioDistribution, context: VoiContext,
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
    board_var = float(np.var(dist.corrected.sum(axis=1))) if dist.corrected.shape[1] else 0.0
    unseen_var = float(np.var(np.maximum(0.0, context.values - dist.corrected.sum(axis=1))))
    tot_var = board_var + unseen_var
    if tot_var <= 0:
        return None
    o_w = (0.22 if (need_g or need_c) else 0.12) if need_o else 0.0
    attr_r2 = 1.0 if need_p else min(0.84, o_w + (0.48 if need_g else 0.0) + (0.14 if need_c else 0.0))
    if unpriced_board:
        board_r2 = (len(unpriced_board) / pool_n) * (min(n, len(unpriced_board)) / len(unpriced_board)) * attr_r2 * (len(unpriced_board) / max(1, len(dist.sampled)))
    else:
        board_r2 = 0.0
    unseen_r2 = (hit * (est_unseen_items / pool_n) / max(1, est_unseen_items)) * attr_r2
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


def _pairing_option_bonus(
    title: str, base_voi: int, dist: ScenarioDistribution, known_facts: tuple[Fact, ...],
    context: VoiContext, round_no: int | None,
) -> int:
    """首二回合抽到可两步凑整总价的计数/均价卡时，附加前瞻配对期权 VOI。"""
    if round_no is None or round_no > 2:
        return 0
    line = clue_title_key(title)
    if '随机' in line:
        return 0
    scope = clue_scope(line)
    metric = question_metric(line)
    if scope not in (('all', ''), ('grade', 'S'), ('grade', 'Z')) or metric not in ('count', 'cells', 'per_item', 'per_cell'):
        return 0
    already = {(fact.scope, fact.group, fact.metric) for fact in known_facts}
    if COMPLEMENT.get(metric) in {m for sc, gr, m in already if (sc, gr) == scope}:
        return 0
    axis, group = scope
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
        total_keys = [
            round(float(((dist.corrected[s] * mask[s]).sum() + context.nz_grade_values[s, gi]) / 450_000))
            for s in range(SCENARIOS)
        ]
    total_voi = _eval_partition_cv(context, total_keys)
    cap = 8_000 if round_no == 1 else 4_500
    return min(cap, round(0.09 * max(0, total_voi - base_voi)))


def evaluate_clue_voi(
    title: str, price: int, dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    cost: int = ENTRY_FEE + 12_000, context: VoiContext | None = None, *, round_no: int | None = None,
) -> VoiEvaluation:
    """估算单张候选线索对终拍决策的期望信息价值（金币）。"""
    if dist.whole_value is not None or not dist.priced:
        return VoiEvaluation(title, 'unready', 0, -price, '盘面未具备线索估值前提', supported=False)
    ctx = context or build_voi_context(dist, catalog, cost)
    keys, kind, supported = _partition_keys_for_clue(title, dist, board, known_facts, ctx)
    if not supported:
        return VoiEvaluation(title, kind, 0, -price, '暂未纳入 VOI 模型，沿用规则兜底', supported=False)
    if keys is None:
        return VoiEvaluation(title, kind, 0, -price, '该项信息已明确，VOI 为 0', supported=True)
    if isinstance(keys[0], list):
        voi = round(sum(_eval_partition_cv(ctx, draw) for draw in keys) / len(keys))
    else:
        voi = _eval_partition_cv(ctx, keys)
    bonus = _pairing_option_bonus(title, voi, dist, known_facts, ctx, round_no)
    voi += bonus
    net = voi - price
    suffix = f'（含配对期权 +{bonus:,}）' if bonus > 0 else ''
    return VoiEvaluation(title, kind, voi, net, f'VOI {voi:,}{suffix}，净值 {net:+,}', supported=True)


def rank_clues_by_voi(
    clues: tuple[Clue, ...], dist: ScenarioDistribution, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    cost: int = ENTRY_FEE + 12_000, *, round_no: int | None = None,
) -> dict[int, VoiEvaluation]:
    """批量评估一轮候选线索的 VOI 与净值，返回按 slot 索引的结果。"""
    if not clues or dist.whole_value is not None or not dist.priced:
        return {
            c.slot: VoiEvaluation(c.text, 'unready', 0, -c.price, '盘面未具备线索估值前提', supported=False)
            for c in clues
        }
    ctx = build_voi_context(dist, catalog, cost)
    return {
        c.slot: evaluate_clue_voi(c.text, c.price, dist, board, known_facts, catalog, cost, ctx, round_no=round_no)
        for c in clues
    }
