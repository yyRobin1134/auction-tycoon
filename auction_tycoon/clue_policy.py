from collections.abc import Mapping
from dataclasses import dataclass

from .board import BoardItem
from .clue_model import tie_score
from .facts import (COMPLEMENT, METRIC_NAMES, Fact, assessed_clue, clue_scope, clue_title_key,
                    highest_value_reveal_fields, is_all_grade_outlines,
                    is_highest_complete_clue, is_highest_grade_question, is_highest_shape_clue,
                    is_highest_value_reveal_clue, match_highest_item_cells, match_max_cells_clue, question_metric,
                    scoped_reveal)
from .strategy import BID_STEP, BOARD_CAPACITY, ENTRY_FEE, STARTING_BID, Clue, Phase, choose_clue, clue_reveal_count, clue_sort_key
from .valuation import (BoardValue, Collectible, ScenarioDistribution, catalog_rates, complete_scope_dimensions,
                        highest_outline_candidates, highest_outline_information, highest_value_information,
                        known_scope_amount, max_price_limit, possible_highest_grades, weighted_percentile)
from .voi import VOI_BID_GRID, VoiEvaluation, rank_clues_by_voi


SINGLE_HIGHEST_CELLS_LIMIT = 5_000
SINGLE_ATTRIBUTE_LIMIT = 10_000
MULTIPLE_ATTRIBUTES_LIMIT = 15_000


def qualifies_for_final_bid_buffer(board: BoardValue) -> bool:
    """盘面覆盖充分且高品质价差可控时，可计入一小部分有依据的估值。"""
    known_grade_cells = sum(cells for _, cells in board.grade_cells)
    if (board.cells < 70 or known_grade_cells * 10 < board.cells * 9
            or board.whole_total is not None or board.supported_prediction is None):
        return False
    single = board.premium_range[3] - board.premium_range[2] if board.premium_range else 0
    joint = board.premium_joint_range[1] - board.premium_joint_range[0] if board.premium_joint_range else 0
    return max(single, joint) < 2 * BID_STEP


def board_z_spread(board_value: BoardValue | None) -> int:
    if board_value is None:
        return 0
    premium_range = getattr(board_value, 'premium_range', None)
    premium_joint = getattr(board_value, 'premium_joint_range', None)
    single = premium_range[3] - premium_range[2] if premium_range else 0
    joint = premium_joint[1] - premium_joint[0] if premium_joint else 0
    return max(single, joint)


def limit_partial_reveal(priority: int, reason: str, fields: int, clue_budget: int) -> tuple[int, str, int]:
    if fields >= 2:
        limit = min(MULTIPLE_ATTRIBUTES_LIMIT, clue_budget // 4)
    else:
        limit = min(SINGLE_ATTRIBUTE_LIMIT, clue_budget // 5)
    return priority, f'{reason}，规则参考限价 {limit:,}', limit


def assess_highest_complete(
    board: tuple[BoardItem, ...], known_facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    scoped_metrics: Mapping[tuple[str, str], Mapping[str, int]],
) -> tuple[int, str, None]:
    grades = possible_highest_grades(board, known_facts)
    open_grades = tuple(grade for grade in grades
                        if known_scope_amount(dict(scoped_metrics.get(('grade', grade), {}))) is None)
    if not open_grades:
        return 0, '可能的最高品质已有小计，估价所需价格已确认', None
    items = tuple(item for item in board if item.grade in open_grades or item.highest_quality)
    unresolved = tuple(item for item in items if item.exact_price is None)
    if len(grades) == 1 and not unresolved:
        grade = grades[0]
        if complete_scope_dimensions(board, 'grade', grade, dict(scoped_metrics.get(('grade', grade), {})), grades):
            return 0, f'最高品质已读齐并完成定价（{grade}级）', None
    gap = 0
    for item in unresolved:
        prices = tuple(row.price for row in highest_outline_candidates(item, open_grades, catalog))
        if prices:
            gap = max(gap, max(prices) - min(prices))
    suffix = f'，最大已见候选价差 {gap:,}' if gap else f'，已见未定价 {len(unresolved)} 件'
    return 5, f'揭示一件最高品质藏品的完整信息，可能为 {"/".join(grades)} 级{suffix}', None


def assess_highest_value_clue(
    line: str, priority: int, reason: str, board: tuple[BoardItem, ...],
    known_facts: tuple[Fact, ...], board_value: BoardValue | None,
    catalog: tuple[Collectible, ...], clue_budget: int,
) -> tuple[int, str, int | None]:
    if max_price_limit(board, known_facts) is not None or any(item.highest_value and item.exact_price is not None for item in board):
        return 0, '最高价值藏品的价格已确认', None
    complete = '完整信息' in line or '完整情报' in line
    fields: list[str] = []
    if '轮廓' in line or complete:
        fields.append('outline')
    if '品质' in line or complete:
        fields.append('grade')
    if '品类' in line or complete:
        fields.append('category')
    if complete:
        fields.append('price')
    reveal_fields = tuple(fields)
    if not reveal_fields:
        return limit_partial_reveal(priority, reason, 1, clue_budget)
    gain = highest_value_information(board, known_facts, catalog, reveal_fields)
    z_spread = board_z_spread(board_value)
    if not gain and not z_spread:
        return 0, '最高价值藏品的该项信息已无额外收益', None
    if complete:
        limit = min(clue_budget * 3 // 5, max(gain // 4, z_spread // 10, MULTIPLE_ATTRIBUTES_LIMIT))
        return max(priority, 5), f'{reason}（预计缩小单件误差 {gain:,}，规则参考限价 {limit:,}）', limit
    if 'outline' in reveal_fields:
        limit = min(clue_budget * 2 // 5, max(gain // 4, z_spread // 10))
        if limit < MULTIPLE_ATTRIBUTES_LIMIT and gain > 0:
            limit = min(clue_budget // 4, max(limit, MULTIPLE_ATTRIBUTES_LIMIT))
        return max(priority, 4), f'锁定最高价值藏品轮廓与属性（预计缩小单件误差 {gain:,}，规则参考限价 {limit:,}）', limit
    limit = min(clue_budget // 4, max(gain // 4, z_spread // 16))
    return (priority if limit else 0), f'缩小最高价值藏品范围（预计缩小误差 {gain:,}，规则参考限价 {limit:,}）', limit


def assess_random_reveal(
    line: str, priority: int, reason: str, board: tuple[BoardItem, ...],
    whole: Mapping[str, int], visible: int, clue_budget: int,
) -> tuple[int, str, int | None]:
    solid = tuple(item for item in board if item.outline_confirmed and item.cells is not None)
    complete = '完整信息' in line or '完整情报' in line
    fields = [label for label in ('轮廓', '品质', '品类') if label in line or complete]
    if not fields:
        return priority, reason, None
    total_cells = whole.get('cells', BOARD_CAPACITY)
    missing_cells = max(0, total_cells - visible)
    closed = complete_scope_dimensions(board, 'all', '', dict(whole))
    known = {'轮廓': len(solid), '品质': sum(item.grade is not None for item in solid),
             '品类': sum(item.category is not None for item in solid)}
    if complete:
        fields.append('图案')
        known['图案'] = sum(item.revealed for item in solid)
    if closed:
        fields = [field for field in fields if known[field] < closed['count']]
        if not fields:
            return 0, '这张卡所揭示的盘面属性已读齐', None
    elif not missing_cells and not any(not item.outline_confirmed for item in board):
        fields = [field for field in fields if field != '轮廓']
        if not fields:
            return 0, '盘面上的轮廓已读齐', None
    rating = min(priority, 2) if len(fields) < 2 else priority
    if len(fields) >= 2 and (missing_cells >= 20 or any(known[field] * 2 < len(solid) for field in fields)):
        rating = max(rating, 3)
    limit = None
    if '图案' in fields and known['图案'] * 2 < len(solid):
        if visible * 2 >= total_cells:
            rating = max(rating, 4)
            reason = '已读过半盘面，优先补足仍少的实物图案'
        elif (visible * 4 >= total_cells and clue_reveal_count(line) >= 3
              and sum(item.grade is not None and item.category is not None for item in solid) * 4 >= len(solid) * 3
              and not any(item.exact_price is not None for item in solid)):
            rating = max(rating, 4)
            limit = min(MULTIPLE_ATTRIBUTES_LIMIT, clue_budget // 4)
            reason = f'已见藏品多有品质和品类，尚无单件定价，优先揭示实物图案，规则参考限价 {limit:,}'
    detail = '、'.join(f'{field}已确认 {known[field]} 件' for field in fields)
    reason = f'{reason}（{detail}）' if detail else reason
    if complete:
        return rating, reason, limit
    return limit_partial_reveal(rating, reason, len(fields), clue_budget)


def assess_clue(
    title: str, visible: int, board: tuple[BoardItem, ...], known_facts: tuple[Fact, ...],
    board_value: BoardValue | None, catalog: tuple[Collectible, ...], clue_budget: int,
    *, revealed_hv_fields: frozenset[str] = frozenset(),
) -> tuple[int, str, int | None]:
    line = clue_title_key(title)
    scope = clue_scope(line)
    whole = ('all', '')
    scoped_metrics: dict[tuple[str, str], dict[str, int]] = {}
    for fact in known_facts:
        scoped_metrics.setdefault((fact.scope, fact.group), {})[fact.metric] = fact.value
    derived: list[Fact] = []
    if scope is not None and scope[0] == 'category' and board_value is not None:
        for mean in board_value.category_means:
            if mean.category == scope[1] and mean.subtotal_confirmed:
                derived.append(Fact(*scope, 'count', mean.visible_count))
    top_grades = possible_highest_grades(board, known_facts)
    for axis, group in dict.fromkeys((whole, scope) if scope is not None else (whole,)):
        metrics = scoped_metrics.setdefault((axis, group), {})
        for metric, value in complete_scope_dimensions(board, axis, group, metrics, top_grades).items():
            if metric not in metrics:
                derived.append(Fact(axis, group, metric, value))
                metrics[metric] = value
    all_facts = known_facts + tuple(derived)
    priority, reason = assessed_clue(title, all_facts, visible)
    if not priority:
        return priority, reason, None
    highest_fields = highest_value_reveal_fields(line)
    if highest_fields and highest_fields <= revealed_hv_fields:
        return 0, '最高价值藏品的这些属性已揭示', None
    reveal = scoped_reveal(line)
    if reveal is not None and reveal[0] == whole:
        fields = reveal[1]
        return (5 if 'price' in fields or len(fields) > 1 else 4), '揭示整盒藏品属性', None
    if is_highest_grade_question(line):
        grades = possible_highest_grades(board, all_facts)
        if len(grades) == 1:
            return 0, f'最高品质已确定为 {grades[0]} 级', None
        z_spread = board_z_spread(board_value)
        limit = min(clue_budget // 5, max(SINGLE_ATTRIBUTE_LIMIT, z_spread // 25))
        return priority, f'{reason}，规则参考限价 {limit:,}', limit
    if max_cells_match := match_max_cells_clue(line):
        if max_cells_match[1] is not None:
            return 0, f'卡面已显示最大占格 {max_cells_match[1]} 格', None
    if is_highest_shape_clue(title):
        gain = highest_outline_information(board, known_facts, catalog)
        limit = gain // 4
        return priority if limit else 0, f'预计缩小单件估价误差 {gain:,}，规则参考限价 {limit:,}', limit
    if is_highest_complete_clue(line):
        return assess_highest_complete(board, known_facts, catalog, scoped_metrics)
    if single_cells := match_highest_item_cells(line):
        if single_cells[1] is not None:
            return 0, f'卡面已显示单件占格 {single_cells[1]} 格', None
        limit = min(SINGLE_HIGHEST_CELLS_LIMIT, clue_budget // 10)
        return 1, f'仅确认随机单件的占格，无法定位藏品，规则参考限价 {limit:,}', limit
    if '最高价值' in line:
        return assess_highest_value_clue(line, priority, reason, board, known_facts, board_value, catalog, clue_budget)
    metric = question_metric(line)
    z_spread = board_z_spread(board_value)
    if scope is not None and '随机' not in line:
        axis, group = scope
        known = scoped_metrics[scope]
        if is_all_grade_outlines(line) and complete_scope_dimensions(board, axis, group, known, top_grades):
            return 0, f'{group}级的完整轮廓已读齐', None
        complement = COMPLEMENT.get(metric)
        if complement in known:
            return (7 if scope == whole else 6), f'{reason}（{known[complement]:,}）', None
        if metric == 'total':
            return (7 if scope == whole else 6 if group in ('S', 'Z') else 5 if axis == 'category' else 4), reason, None
        if metric in ('count', 'cells'):
            other = 'cells' if metric == 'count' else 'count'
            high_grade = axis == 'grade' and group in ('S', 'Z')
            typical, _ = catalog_rates(catalog, axis, group)
            if other in known:
                limit = min(int(typical) // 20 if high_grade else clue_budget // 20, clue_budget // 10)
                return 1, f'已有{METRIC_NAMES[other]} {known[other]}，仅补{METRIC_NAMES[metric]}，规则参考限价 {limit:,}', limit
            limit = clue_budget // (4 if high_grade else 10)
            if high_grade:
                limit = min(limit, int(typical) // 20)
            if group == 'Z' and z_spread > 0:
                limit = min(clue_budget // 3, max(limit, z_spread // 16))
            return (3 if high_grade or scope == whole else 2), f'仅确认{METRIC_NAMES[metric]}，规则参考限价 {limit:,}', limit
    if scope in (('grade', 'S'), ('grade', 'Z')) and '轮廓' in line:
        return priority, reason, None
    if '随机显示' in line:
        return assess_random_reveal(line, priority, reason, board, scoped_metrics[whole], visible, clue_budget)
    if '轮廓' in line and '最高' not in line:
        fields = sum(label in line for label in ('轮廓', '品质', '品类'))
        return limit_partial_reveal(priority, reason, fields, clue_budget)
    fallback_limit = min(SINGLE_ATTRIBUTE_LIMIT, clue_budget // 10)
    return priority, f'{reason}，规则参考限价 {fallback_limit:,}', fallback_limit


@dataclass(frozen=True)
class ClueSelectionPlan:
    """结合信息价值（VOI）与规则兜底的线索评估及双排序方案。"""
    chosen: Clue | None
    assessments: dict[str, tuple[int, str, int | None]]
    voi_evals: dict[int, VoiEvaluation]
    priorities: dict[str, int]
    price_limits: dict[str, int]
    sort_keys: dict[int, tuple[int, ...]] | None
    voi_ranking: tuple[dict[str, object], ...]
    legacy_ranking: tuple[dict[str, object], ...]
    used_voi: bool


def _is_opening_map_clue(title: str, priority: int, ev: VoiEvaluation | None) -> bool:
    """判断是否为第 1 回合极低覆盖下可购的非冗余开图卡（全品类/全品质轮廓或 >=3 件多件揭示卡）。"""
    if priority < 2:
        return False
    if ev is not None and any(ev.kind.endswith(s) for s in ('_known', '_absent', '_complete', '_closed', '_impossible')):
        return False
    line = clue_title_key(title)
    if '随机显示' in line:
        return clue_reveal_count(line) >= 3
    reveal = scoped_reveal(line)
    return reveal is not None and 'outline' in reveal[1]


def expected_opening_unknowns(title: str, board: tuple[BoardItem, ...],
                              dist: ScenarioDistribution) -> float | None:
    """Expected count of targets with a missing requested field in a random opening card."""
    line = clue_title_key(title)
    if '随机显示' not in line:
        return None
    complete = '完整信息' in line or '完整情报' in line
    fields = {'轮廓': 'outline_confirmed', '品质': 'grade', '品类': 'category'}
    requested = tuple(field for label, field in fields.items() if complete or label in line)
    if complete:
        requested += ('revealed', 'exact_price')
    if not requested:
        return 0.0
    if 'count' in dist.whole:
        hidden = max(0, dist.whole['count'] - len(board))
    else:
        weights = dist.weights
        hidden = float((dist.non_z_missing / 3.2 + dist.unseen_z_count) @ weights) / (float(weights.sum()) or 1)
    unknown = hidden + sum(any(not getattr(item, field) for field in requested) for item in board)
    total = len(board) + hidden
    return min(total, clue_reveal_count(line)) * unknown / total if total else 0.0


def select_clue_plan(
    clues: tuple[Clue, ...], eligible: tuple[Clue, ...], visible: int,
    board: tuple[BoardItem, ...], known_facts: tuple[Fact, ...], board_value: BoardValue | None,
    scenario_dist: ScenarioDistribution | None, catalog: tuple[Collectible, ...],
    remaining: int, clue_budget: int, tracked_slot: int | None = None, reserved: int = 0,
    decision_cost: int = ENTRY_FEE + 12_000, *, round_no: int | None = None, phase: Phase | None = None,
    revealed_hv_fields: frozenset[str] = frozenset(),
    active_slots: frozenset[int] | None = None,
    profit_floor: int = 500_000, bid_ceiling: int = int(VOI_BID_GRID[-1]),
    bid_balance: int | None = None,
) -> ClueSelectionPlan:
    """同时生成 VOI 排序与旧规则排序；优先采用 VOI > 报价 并按净值排序，缺失情景时回退旧规则。"""
    assessments = {
        row.text: assess_clue(row.text, visible, board, known_facts, board_value, catalog, clue_budget,
                              revealed_hv_fields=revealed_hv_fields)
        for row in clues
    }
    legacy_ordered = sorted(clues, key=lambda row: clue_sort_key(row, assessments[row.text][0]), reverse=True)
    bid_ceilings = None
    if bid_balance is not None:
        bid_ceilings = {}
        for row in clues:
            existing_offer = reserved if row.slot == tracked_slot else 0
            bid_ceilings[row.slot] = min(bid_ceiling, max(0, bid_balance - max(0, row.price - existing_offer)))
        eligible = tuple(row for row in eligible if bid_ceilings[row.slot] >= STARTING_BID)
    voi_evals = (
        rank_clues_by_voi(clues, scenario_dist, board, known_facts, catalog, cost=decision_cost, round_no=round_no,
                         revealed_hv_fields=revealed_hv_fields, profit_floor=profit_floor, bid_ceiling=bid_ceiling,
                         bid_ceilings=bid_ceilings, phase=phase, available=remaining + reserved)
        if scenario_dist is not None and scenario_dist.priced and scenario_dist.whole_value is None
        else {}
    )
    if voi_evals:
        eligible = tuple(row for row in eligible if voi_evals[row.slot].kind != 'bid_unactionable')
    has_s_highest = any(f.scope == 'grade' and f.group == 'S' and f.metric == 'highest_grade' for f in known_facts)
    confirmed_no_z = (
        scenario_dist is not None and scenario_dist.whole_value is None
        and ('Z' in scenario_dist.absent_grades or (tuple(scenario_dist.top_grades) == ('S',) and has_s_highest))
    )
    p80_val = (
        board_value.upper
        if (board_value is not None and board_value.upper is not None)
        else (weighted_percentile(scenario_dist.projected, scenario_dist.weights, 0.80)
              if scenario_dist is not None else 0)
    )
    low_value_late_stop = bool(
        round_no is not None and round_no >= 3 and confirmed_no_z
        and scenario_dist is not None and scenario_dist.cells >= 65 and 0 < p80_val < 5_500_000
    )
    no_unseen_z = confirmed_no_z or (
        scenario_dist is not None and float(scenario_dist.unseen_z_count.sum()) == 0.0
    )
    r4_rational_cap = bool(
        phase == 'clue' and round_no == 4 and (
            (visible >= 65 and no_unseen_z)
            or (0 < p80_val < 6_000_000)
        )
    )
    late_stop_cap = min(3_000, clue_budget // 20)
    voi_ordered = sorted(
        clues,
        key=lambda row: (
            voi_evals[row.slot].supported,
            voi_evals[row.slot].net_value > 0,
            voi_evals[row.slot].net_value,
            voi_evals[row.slot].voi,
            -row.price,
            -row.slot,
        ),
        reverse=True,
    ) if voi_evals else []
    used_voi = bool(voi_evals) and any(ev.supported for ev in voi_evals.values())
    adjustments: dict[int, list[str]] = {row.slot: [] for row in clues}
    reasons = {row.text: assessments[row.text][1] for row in clues}

    def finish(chosen: Clue | None, priorities: dict[str, int], price_limits: dict[str, int],
               sort_keys: dict[int, tuple[int, ...]] | None = None) -> ClueSelectionPlan:
        details: dict[int, dict[str, object]] = {}
        enriched = {}
        execution_reasons = {}
        for row in clues:
            priority = priorities[row.text]
            reference_limit = assessments[row.text][2]
            policy_limit = price_limits.get(row.text)
            budget_limit = max(0, min(clue_budget * min(priority, 5) // 5, remaining + reserved))
            execution_limit = min(policy_limit, budget_limit) if policy_limit is not None else budget_limit
            ev = voi_evals.get(row.slot)
            if ((bid_ceilings is not None and bid_ceilings[row.slot] < STARTING_BID)
                    or (ev is not None and ev.kind == 'bid_unactionable')):
                execution_limit = 0
            valuation_gain = ev.valuation_error_reduction if ev is not None else None
            parts = [reasons[row.text], *adjustments[row.slot]]
            if valuation_gain is not None:
                parts.append(f'预计绝对估价误差改善 {valuation_gain:+,}')
            parts.append(f'执行限价 {execution_limit:,}（预算限价 {budget_limit:,}）')
            execution_reasons[row.slot] = '｜'.join(parts)
            enriched[row.text] = (priority, execution_reasons[row.slot], policy_limit)
            details[row.slot] = {
                'slot': row.slot,
                'text': row.text,
                'price': row.price,
                'legacy_reference_limit': reference_limit,
                'policy_limit': policy_limit,
                'budget_limit': budget_limit,
                'execution_limit': execution_limit,
                'strategy_adjustments': adjustments[row.slot],
                'valuation_error_reduction': valuation_gain,
                'forward_bonus': ev.forward_bonus if ev else 0,
                'later_opportunities': ev.later_opportunities if ev else 0,
            }
        voi_ranking = tuple(
            {
                **details[row.slot],
                'kind': voi_evals[row.slot].kind,
                'voi': voi_evals[row.slot].voi,
                'net_value': voi_evals[row.slot].net_value,
                'supported': voi_evals[row.slot].supported,
                'reason': execution_reasons[row.slot],
            }
            for row in voi_ordered
        )
        legacy_ranking = tuple(
            {
                **details[row.slot],
                'priority': assessments[row.text][0],
                'limit': assessments[row.text][2],
                'reason': assessments[row.text][1],
            }
            for row in legacy_ordered
        )
        return ClueSelectionPlan(chosen, enriched, voi_evals, priorities, price_limits,
                                 sort_keys, voi_ranking, legacy_ranking, used_voi)

    if (scenario_dist is not None and scenario_dist.whole_value is not None
            and scenario_dist.whole_value.prediction is not None):
        blocked = {row.text: 0 for row in clues}
        reasons = {row.text: '已有整盒价值' for row in clues}
        return finish(None, blocked, blocked)
    if bid_ceiling < STARTING_BID or (voi_evals and all(ev.kind == 'bid_unactionable' for ev in voi_evals.values())):
        for row in clues:
            reasons[row.text] = f'可出价档位内无可改善的终拍动作｜{reasons[row.text]}'
        blocked = {row.text: 0 for row in clues}
        return finish(None, blocked, blocked)
    if not used_voi:
        fallback_limit = min(SINGLE_ATTRIBUTE_LIMIT, clue_budget // 10)
        priorities = {title: rating for title, (rating, _, _) in assessments.items()}
        price_limits = {}
        for row in clues:
            l_prio, _, l_limit = assessments[row.text]
            ev = voi_evals.get(row.slot)
            if ev is not None and not ev.supported and l_prio > 0:
                capped = min(l_limit, fallback_limit) if l_limit is not None else fallback_limit
                price_limits[row.text] = capped
                adjustments[row.slot].append('VOI 不可建模，按兜底限价执行')
            elif l_limit is not None:
                price_limits[row.text] = l_limit
            if low_value_late_stop and l_prio > 0:
                prev_lim = price_limits.get(row.text)
                price_limits[row.text] = min(prev_lim, late_stop_cap) if prev_lim is not None else late_stop_cap
                adjustments[row.slot].append(f'确认无Z低值盒第{round_no}轮早停省预算')
        chosen = choose_clue(eligible, remaining, clue_budget, tracked_slot, reserved,
                             priorities=priorities, price_limits=price_limits)
        return finish(chosen, priorities, price_limits)

    priorities = {}
    price_limits = {}
    sort_keys: dict[int, tuple[int, ...]] = {}
    fallback_limit = min(SINGLE_ATTRIBUTE_LIMIT, clue_budget // 10)
    all_modeled_negative = used_voi and not any(ev.supported and ev.net_value > 0 for ev in voi_evals.values())
    opening_blind_floor = bool(round_no == 1 and visible < 20 and all_modeled_negative and not low_value_late_stop)
    opening_floor_cap = min(6_000, clue_budget)
    if active_slots is None:
        active_slots = frozenset(c.slot for c in clues if c.highest)
    for row in clues:
        l_prio, l_reason, l_limit = assessments[row.text]
        ev = voi_evals[row.slot]
        opening_eligible = opening_blind_floor and row.price <= opening_floor_cap and _is_opening_map_clue(row.text, l_prio, ev)
        novelty = expected_opening_unknowns(row.text, board, scenario_dist) if opening_eligible else None
        opening_eligible = opening_eligible and (novelty is None or novelty >= 1.0)
        novelty_reason = f'，预计补到 {novelty:.1f} 件未知属性' if novelty is not None else ''
        if l_prio == 0:
            priorities[row.text] = 0
            sort_keys[row.slot] = (0, 0, -row.price, -row.slot)
        elif ev.supported:
            priorities[row.text] = min(5, max(l_prio, 1 + ev.voi // 20_000)) if ev.net_value > 0 else max(1, l_prio)
            lim = min(clue_budget, ev.voi)
            reasons[row.text] = f'{ev.reason}｜{l_reason}'
            if (phase == 'clue' and round_no is not None and round_no <= 2 and visible < 45
                    and ev.voi - ev.forward_bonus >= 15_000 and not low_value_late_stop):
                margin = min(6_000, ev.voi // 4)
                boosted = min(clue_budget, ev.voi + margin)
                if boosted > lim:
                    delta = boosted - lim
                    lim = boosted
                    adjustments[row.slot].append(f'第{round_no}轮核心竞拍防抢 +{delta:,}')
            if (phase == 'clue' and round_no in (3, 4) and not low_value_late_stop
                    and not r4_rational_cap and not confirmed_no_z and p80_val >= 6_000_000
                    and ev.kind in ('grade_Z_count', 'grade_Z_cells', 'grade_Z_total')
                    and ev.voi - ev.forward_bonus >= 15_000 and remaining >= row.price + 15_000):
                margin = min(6_000, ev.voi // 4)
                boosted = min(clue_budget, ev.voi + margin)
                if boosted > lim:
                    delta = boosted - lim
                    lim = boosted
                    adjustments[row.slot].append(f'第{round_no}轮决胜核心防抢 +{delta:,}')
            if opening_eligible:
                floor_lim = min(l_limit, opening_floor_cap) if l_limit is not None else opening_floor_cap
                if floor_lim > lim:
                    delta = floor_lim - lim
                    lim = floor_lim
                    priorities[row.text] = max(priorities[row.text], l_prio)
                    adjustments[row.slot].append(f'第1回合极低覆盖开图保底 +{delta:,}{novelty_reason}')
            if r4_rational_cap and lim > min(ev.voi, 12_000):
                capped = min(ev.voi, 12_000)
                delta = lim - capped
                lim = capped
                adjustments[row.slot].append(f'第4轮常规盒竞拍理性封顶 -{delta:,}')
            if low_value_late_stop and ev.net_value < 20_000:
                lim = min(lim, late_stop_cap)
                adjustments[row.slot].append(f'确认无Z低值盒第{round_no}轮早停省预算')
            price_limits[row.text] = lim
            sort_keys[row.slot] = (
                2, ev.net_value, ev.voi,
                1 if '随机' not in row.text else 0,
                tie_score(row.text, row.price, round_no, row.highest, len(active_slots - {row.slot}))
                if phase == 'clue' and ev.net_value > 0 else 0,
                clue_reveal_count(row.text), l_prio, -row.price, -row.slot,
            )
        else:
            # 消除兜底逆向淘汰：若同轮已建模卡片净值全为负，低优先级未建模冷门卡不再放行高额兜底。
            if opening_eligible:
                capped = min(l_limit, opening_floor_cap) if l_limit is not None else opening_floor_cap
            elif low_value_late_stop or (all_modeled_negative and l_prio <= 2):
                cap_base = late_stop_cap
                capped = min(l_limit, cap_base) if l_limit is not None else cap_base
            else:
                capped = min(l_limit, fallback_limit) if l_limit is not None else fallback_limit
            priorities[row.text] = l_prio
            price_limits[row.text] = capped
            if opening_eligible:
                adjustments[row.slot].append(f'第1回合极低覆盖开图保底{novelty_reason}')
            elif low_value_late_stop:
                adjustments[row.slot].append(f'确认无Z低值盒第{round_no}轮早停省预算')
            else:
                adjustments[row.slot].append('VOI 不可建模，按兜底限价执行')
            sort_keys[row.slot] = (1, *clue_sort_key(row, l_prio))

    chosen = choose_clue(eligible, remaining, clue_budget, tracked_slot, reserved,
                         priorities=priorities, price_limits=price_limits, sort_keys=sort_keys)
    return finish(chosen, priorities, price_limits, sort_keys)
