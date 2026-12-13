import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial, log
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .facts import Fact
from .item_priors import ItemPriors
from .strategy import BID_STEP, BOARD_CAPACITY

if TYPE_CHECKING:
    from .board import BoardItem


GRADE_WEIGHTS: dict[str, float] = {'C': 6, 'B': 5, 'A': 4, 'S': 2, 'Z': 1}
GRADE_ORDER = tuple(GRADE_WEIGHTS)
GRADE_PRESENCE_METRICS = ('count', 'cells', 'total', 'per_item', 'per_cell')
# 67 局实盘零残差结算（2,290 件）。
ARCHIVED_GRADE_COUNTS = {'C': 360, 'B': 324, 'A': 853, 'S': 651, 'Z': 102}
# Blend the new frequencies into the prior and retain its per-box concentration.
_GRADE_PRIOR_ANCHOR = {'C': 217, 'B': 192, 'A': 463, 'S': 379, 'Z': 43}
_PRIOR_REFRESH_WEIGHT = 0.25
GRADE_PRIOR_COUNTS = {
    grade: (1 - _PRIOR_REFRESH_WEIGHT) * old_count
    + _PRIOR_REFRESH_WEIGHT * sum(_GRADE_PRIOR_ANCHOR.values()) * ARCHIVED_GRADE_COUNTS[grade]
    / sum(ARCHIVED_GRADE_COUNTS.values())
    for grade, old_count in _GRADE_PRIOR_ANCHOR.items()
}
Z_COUNT_PRIOR: tuple[float, ...] = tuple(
    (1 - _PRIOR_REFRESH_WEIGHT) * old + _PRIOR_REFRESH_WEIGHT * count / 67
    for old, count in zip((0.375, 0.205, 0.325, 0.075, 0.020), (18, 15, 20, 9, 5))
)
EXPECTED_GRADE_CELLS = {'C': 13.1, 'B': 13.1, 'A': 37.3, 'S': 33.3}
UNSEEN_PRIOR_STRENGTH = 48.0
UNSEEN_SATURATION_WEIGHT = 0.75
UNSEEN_PLACEMENT_POWER = 0.25
HIGH_COVERAGE_BOOST = 6.0
OCCUPANCY_QUANTILE_POWER = 1.55
GEOMETRY_DENSITY_SOFT_LIMIT = 72_000.0
PARTIAL_ITEM_PRIOR_SHARE = 0.25
VISIBLE_ITEM_PRIOR_SHARE = 0.85
UNKNOWN_GRADE_WEIGHTS = {
    grade: GRADE_WEIGHTS[grade] * 0.55 + count * sum(GRADE_WEIGHTS.values()) * 0.45 / sum(GRADE_PRIOR_COUNTS.values())
    for grade, count in GRADE_PRIOR_COUNTS.items()
}
# 未见非 Z 藏品使用历史真实品质频次；Z 级改由离散情景单独抽取，避免把大奖稀缺性抹平进每格均价。
UNSEEN_GRADE_WEIGHTS = GRADE_PRIOR_COUNTS.copy()
SCENARIOS = 384
BOARD_ROWS = 10
BOARD_COLUMNS = 12
SCENARIO_QUANTILES = (np.arange(SCENARIOS) + .5) / SCENARIOS
# 18 局去重结算样本的实际占格分布为 91–118（均 103.3、中位数 102.5），下限取 88 给偏瘦盘面留余量。
OCCUPANCY_PRIOR = np.linspace(88, BOARD_CAPACITY, SCENARIOS)


@dataclass(frozen=True)
class Collectible:
    grade: str
    category: str
    width: int
    height: int
    cells: int
    price: int


@dataclass(frozen=True)
class CompletedCategoryMean:
    category: str
    average: int
    visible_count: int
    subtotal_confirmed: bool


@dataclass(frozen=True)
class BoardValue:
    items: int
    cells: int
    priced: int
    grade_cells: tuple[tuple[str, int], ...]
    low: int
    prediction: int | None
    whole_total: int | None
    bid_value: int | None = None
    upper: int | None = None
    inferred: int = 0
    supported_prediction: int | None = None
    category_means: tuple[CompletedCategoryMean, ...] = ()
    premium_range: tuple[int, int, int, int] | None = None
    unseen_cell_value_median: int | None = None
    premium_joint_range: tuple[int, int] | None = None


@lru_cache(maxsize=1)
def load_catalog() -> tuple[Collectible, ...]:
    rows = json.loads(Path(__file__).with_name('catalog.json').read_text(encoding='utf-8'))
    return tuple(Collectible(**row) for row in rows)


def matches(row: Collectible, scope: str, group: str) -> bool:
    if scope == 'grade':
        return row.grade == group
    if scope == 'category':
        return row.category == group
    if scope == 'size':
        return row.cells == int(group)
    return True


def candidates(item: 'BoardItem', catalog: tuple[Collectible, ...]) -> tuple[Collectible, ...]:
    if item.cells is None:
        return ()
    possible = tuple(row for row in catalog if row.cells == item.cells
                     and (item.grade is None or row.grade == item.grade)
                     and (item.category is None or row.category == item.category))
    shape = tuple(row for row in possible if (row.width, row.height) == (item.width, item.height))
    rotated = tuple(row for row in possible if (row.width, row.height) == (item.height, item.width))
    return shape or rotated or possible


def weighted_rows(rows: tuple[Collectible, ...], grade_weights: dict[str, float] = GRADE_WEIGHTS,
                  *, item_priors: ItemPriors | None = None, empirical_share: float = 1.0,
                  ) -> tuple[tuple[Collectible, float], ...]:
    grouped: dict[str, list[Collectible]] = defaultdict(list)
    for row in rows:
        grouped[row.grade].append(row)
    total = sum(grade_weights[grade] for grade in grouped)
    if item_priors is None:
        return tuple((row, grade_weights[grade] / total / len(items))
                     for grade, items in grouped.items() for row in items)
    weighted = []
    for grade, items in grouped.items():
        item_weights = [item_priors.weight(row.grade, row.category, row.width, row.height, row.price) for row in items]
        grade_share = grade_weights[grade] / total
        scale = empirical_share / sum(item_weights)
        uniform = (1 - empirical_share) / len(items)
        weighted.extend((row, grade_share * (uniform + count * scale)) for row, count in zip(items, item_weights))
    return tuple(weighted)


def highest_grade_limit(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> str | None:
    grades = [fact.group for fact in facts
              if fact.scope == 'grade' and fact.metric == 'highest_grade' and fact.group in GRADE_ORDER]
    if not grades:
        return None
    limit = min(grades, key=GRADE_ORDER.index)
    known, _ = _grade_presence(board, facts)
    if any(GRADE_ORDER.index(grade) > GRADE_ORDER.index(limit) for grade in known):
        return None
    return limit


def max_cells_limit(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> int:
    limits = [fact.value for fact in facts if fact.scope == 'all' and fact.metric == 'max_cells' and fact.value > 0]
    if not limits:
        return BOARD_CAPACITY
    limit = min(limits)
    observed = max((item.cells for item in board if item.cells is not None), default=0)
    return limit if limit >= observed else BOARD_CAPACITY


def max_price_limit(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> int | None:
    limits = [fact.value for fact in facts if fact.scope == 'all' and fact.metric == 'max_price' and fact.value > 0]
    if not limits:
        return None
    limit = min(limits)
    observed = max((item.exact_price for item in board if item.exact_price is not None), default=0)
    return limit if limit >= observed else None


def _grade_presence(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> tuple[set[str], set[str]]:
    known = {item.grade for item in board if item.grade in GRADE_ORDER}
    absent: set[str] = set()
    for fact in facts:
        if fact.scope == 'grade' and fact.group in GRADE_ORDER and fact.metric in GRADE_PRESENCE_METRICS:
            if fact.value > 0:
                known.add(fact.group)
            elif fact.value == 0:
                absent.add(fact.group)
    return known, absent - known


def possible_highest_grades(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> tuple[str, ...]:
    known, absent = _grade_presence(board, facts)
    floor_idx = max((GRADE_ORDER.index(grade) for grade in known), default=0)
    limit = highest_grade_limit(board, facts)
    if limit is not None and limit not in absent:
        known.add(limit)
        floor_idx = max(floor_idx, GRADE_ORDER.index(limit))
    ceiling = max(floor_idx, GRADE_ORDER.index(limit)) if limit is not None else len(GRADE_ORDER) - 1
    return tuple(grade for grade in GRADE_ORDER[floor_idx:ceiling + 1] if grade not in absent or grade in known)


def highest_outline_candidates(item: 'BoardItem', grades: tuple[str, ...],
                               catalog: tuple[Collectible, ...]) -> tuple[Collectible, ...]:
    shape = (item.width, item.height)
    rows = tuple(row for row in catalog if row.grade in grades and (item.grade is None or row.grade == item.grade)
                 and (item.category is None or row.category == item.category) and row.cells == item.cells)
    exact = tuple(row for row in rows if (row.width, row.height) == shape)
    return exact or tuple(row for row in rows if (row.width, row.height) == shape[::-1])


def highest_value_candidates(
    item: 'BoardItem', board: tuple['BoardItem', ...], facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
) -> tuple[Collectible, ...]:
    """结合最高品质、禁止品质、单件上限与已定价保底，筛出最高价值藏品的候选列表。"""
    occupied = {cell for row in board for cell in row.visible_cells}
    max_cells = max_cells_limit(board, facts)
    max_price = max_price_limit(board, facts)
    _, absent = _grade_presence(board, facts)
    hg = highest_grade_limit(board, facts)
    if hg is not None:
        higher = {g for g in GRADE_ORDER[GRADE_ORDER.index(hg) + 1:] if not any(row.grade == g for row in board)}
        absent |= higher
    rows = outline_candidates(item, catalog, occupied, max_cells=max_cells)
    if not rows:
        return ()
    if item.grade is None:
        filtered = tuple(row for row in rows if row.grade not in absent)
        rows = filtered or rows
    exact_floor = max((row.exact_price for row in board if row.exact_price is not None), default=0)
    if exact_floor > 0:
        floored = tuple(row for row in rows if row.price >= exact_floor)
        rows = floored or rows
    if max_price is not None:
        capped = tuple(row for row in rows if row.price <= max_price)
        rows = capped or rows
    return rows


def weighted_absolute_error(rows: list[tuple[int, float]]) -> float:
    points = sorted(rows)
    midpoint = sum(weight for _, weight in points) / 2
    cumulative = 0.0
    for price, weight in points:
        cumulative += weight
        if cumulative >= midpoint:
            return sum(abs(value - price) * probability for value, probability in points)
    return 0.0


@lru_cache(maxsize=96)
def highest_outline_information(board: tuple['BoardItem', ...], facts: tuple[Fact, ...],
                                catalog: tuple[Collectible, ...]) -> int:
    """估算看到一个最高品质藏品的轮廓后，单件绝对估价误差能减少多少。"""
    grades = possible_highest_grades(board, facts)
    if not grades or all(known_scope_amount({fact.metric: fact.value for fact in facts
                                             if fact.scope == 'grade' and fact.group == grade}) is not None
                         for grade in grades):
        return 0
    solid = tuple(item for item in board if item.outline_confirmed)
    occupied = {cell for item in solid for cell in item.visible_cells}
    occupied_limit = next((fact.value for fact in facts if fact.scope == 'all' and fact.metric == 'cells'),
                          BOARD_CAPACITY)
    count = next((fact.value for fact in facts if fact.scope == 'all' and fact.metric == 'count'), None)
    if count is not None and len(solid) >= count:
        return 0
    located = sum(item.highest_quality or (len(grades) == 1 and item.grade == grades[0]) for item in solid)
    highest_count = next((fact.value for fact in facts if len(grades) == 1 and fact.scope == 'grade'
                          and fact.group == grades[0] and fact.metric == 'count'), None)
    if highest_count is not None and located >= highest_count:
        return 0

    @lru_cache(maxsize=None)
    def fits(width: int, height: int) -> bool:
        return any(all((r, c) not in occupied for r in range(top, top + height)
                       for c in range(left, left + width))
                   for top in range(BOARD_ROWS - height + 1) for left in range(BOARD_COLUMNS - width + 1))

    options = tuple(row for row in catalog if row.grade in grades and row.cells <= occupied_limit - len(occupied)
                    and row.cells <= max_cells_limit(board, facts)
                    and (fits(row.width, row.height) or fits(row.height, row.width)))
    by_shape: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    points = []
    for row, weight in weighted_rows(options):
        point = row.price, weight
        points.append(point)
        by_shape[row.width, row.height].append(point)
    gain = max(0, weighted_absolute_error(points) - sum(map(weighted_absolute_error, by_shape.values())))
    # 随机线索可能再次点到已定位的最高品质藏品。
    new_fraction = (highest_count - located) / highest_count if highest_count else 1 / (1 + located)
    return round(gain * new_fraction)


@lru_cache(maxsize=96)
def highest_value_information(board: tuple['BoardItem', ...], facts: tuple[Fact, ...],
                              catalog: tuple[Collectible, ...], reveal_fields: tuple[str, ...]) -> int:
    """估算最高价值藏品线索揭示指定属性后，单件绝对估价误差能减少多少。"""
    if max_price_limit(board, facts) is not None:
        return 0
    hv_items = tuple(item for item in board if item.highest_value)
    if any(item.exact_price is not None for item in hv_items):
        return 0
    occupied = {cell for item in board if item.outline_confirmed for cell in item.visible_cells}
    max_cells = max_cells_limit(board, facts)
    occupied_limit = next((fact.value for fact in facts if fact.scope == 'all' and fact.metric == 'cells'),
                          BOARD_CAPACITY)
    max_grade = highest_grade_limit(board, facts)
    max_rank = GRADE_ORDER.index(max_grade) if max_grade is not None else len(GRADE_ORDER) - 1
    _, absent = _grade_presence(board, facts)

    def group_key(row: Collectible):
        if 'price' in reveal_fields:
            return row.price
        parts = []
        if 'grade' in reveal_fields:
            parts.append(row.grade)
        if 'category' in reveal_fields:
            parts.append(row.category)
        if 'outline' in reveal_fields:
            parts.append(tuple(sorted((row.width, row.height))))
        return tuple(parts)

    if hv_items:
        item = hv_items[0]
        known_fields = {'outline': item.outline_confirmed, 'grade': item.grade is not None,
                        'category': item.category is not None, 'price': item.exact_price is not None}
        if all(known_fields.get(field, False) for field in reveal_fields):
            return 0
        options = outline_candidates(item, catalog, occupied, max_cells=max_cells)
        options = tuple(row for row in options if GRADE_ORDER.index(row.grade) <= max_rank
                        and (item.grade is not None or row.grade not in absent)) or options
    else:
        @lru_cache(maxsize=None)
        def fits(width: int, height: int) -> bool:
            return any(all((r, c) not in occupied for r in range(top, top + height)
                           for c in range(left, left + width))
                       for top in range(BOARD_ROWS - height + 1) for left in range(BOARD_COLUMNS - width + 1))

        top_grades = set(possible_highest_grades(board, facts))
        board_options = []
        for item in board:
            if item.exact_price is not None:
                continue
            for row in outline_candidates(item, catalog, occupied, max_cells=max_cells):
                if GRADE_ORDER.index(row.grade) <= max_rank and (
                        item.grade is not None or row.grade not in absent) and (
                        row.grade in top_grades or row.price >= 500_000):
                    board_options.append(row)
        unseen_options = [
            row for row in catalog
            if row.grade in top_grades and GRADE_ORDER.index(row.grade) <= max_rank and row.grade not in absent
            and row.cells <= min(max_cells, occupied_limit - len(occupied))
            and (fits(row.width, row.height) or fits(row.height, row.width))
        ]
        options = tuple(dict.fromkeys([*board_options, *unseen_options]))

    if not options:
        return 0
    by_attr: dict[object, list[tuple[int, float]]] = defaultdict(list)
    points = []
    for row, weight in weighted_rows(options):
        point = row.price, weight
        points.append(point)
        by_attr[group_key(row)].append(point)
    return round(max(0.0, weighted_absolute_error(points) - sum(map(weighted_absolute_error, by_attr.values()))))


def outline_candidates(item: 'BoardItem', catalog: tuple[Collectible, ...], occupied: set[tuple[int, int]],
                       max_cells: int = BOARD_CAPACITY) -> tuple[Collectible, ...]:
    if item.cells is not None:
        return candidates(item, catalog)
    if item.grade is None and item.category is None:
        return ()
    blocked = occupied.difference(item.visible_cells)

    @lru_cache(maxsize=None)
    def fits(width: int, height: int) -> bool:
        for top in range(max(0, item.row - height + 1), min(item.row, BOARD_ROWS - height) + 1):
            for left in range(max(0, item.col - width + 1), min(item.col, BOARD_COLUMNS - width) + 1):
                if all((r, c) not in blocked for r in range(top, top + height) for c in range(left, left + width)):
                    return True
        return False

    return tuple(row for row in catalog
                 if row.cells <= max_cells
                 and (item.grade is None or row.grade == item.grade)
                 and (item.category is None or row.category == item.category)
                 and (fits(row.width, row.height) or fits(row.height, row.width)))


def price_scenarios(
    board: tuple['BoardItem', ...], catalog: tuple[Collectible, ...], top_grades: tuple[str, ...],
    complete_categories: frozenset[str], absent_grades: frozenset[str],
    max_cells: int = BOARD_CAPACITY, max_price: int | None = None, *,
    complete_grades: frozenset[str] = frozenset(), item_priors: ItemPriors | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, tuple['BoardItem', ...], int | None]:
    occupied = {cell for item in board for cell in item.visible_cells}
    exact_floor = max((item.exact_price for item in board if item.exact_price is not None), default=0)
    priced = 0
    inferred = 0
    columns = []
    fixed = []
    linked = []
    highest_val = []
    sampled = []
    raw_rows: list[tuple['BoardItem', bool, bool, tuple[Collectible, ...], dict[int, float]]] = []
    hv_ceiling: int | None = None
    for item in board:
        exact = item.exact_price is not None and item.cells is not None and item.grade is not None
        highest = highest_outline_candidates(item, top_grades, catalog) if item.highest_quality and not exact else ()
        rows = ((Collectible(item.grade, item.category or '', item.width, item.height, item.cells, item.exact_price),)
                if exact else highest or outline_candidates(item, catalog, occupied, max_cells=max_cells))
        if not rows:
            continue
        if item.grade is None:
            linked_grade = top_grades[0] if highest and len(top_grades) == 1 else None
            blocked_grades = absent_grades | (complete_grades - {linked_grade})
            compatible = tuple(row for row in rows if row.grade not in blocked_grades)
            # 图鉴或识别有缺项时保留原候选，不能漏算这个轮廓。
            rows = compatible or rows
        cat_weights: dict[int, float] = {}
        if not exact and item.category is None and item.outline_confirmed and complete_categories:
            if any(row.category not in complete_categories for row in rows):
                # 已完成品类已展现全部图标；确认无品类图标的轮廓以 0.05 软权重兜底偶发漏检。
                cat_weights = {id(row): (0.05 if row.category in complete_categories else 1.0) for row in rows}
        if not exact:
            constrained = tuple(
                row for row in rows
                if row.cells <= max_cells and (max_price is None or row.price <= max_price)
            )
            rows = constrained or rows
        if item.highest_value and exact_floor > 0 and not exact:
            floored = tuple(row for row in rows if row.price >= exact_floor)
            rows = floored or rows
        if item.highest_value:
            item_max = max(row.price for row in rows)
            hv_ceiling = item_max if hv_ceiling is None else min(hv_ceiling, item_max)
        raw_rows.append((item, exact, bool(highest), rows, cat_weights))

    for item, exact, is_linked, rows, cat_weights in raw_rows:
        if not exact and not item.highest_value and hv_ceiling is not None:
            capped = tuple(row for row in rows if row.price <= hv_ceiling)
            rows = capped or rows
        priced += item.cells is not None
        inferred += item.cells is None
        fixed.append(exact)
        linked.append(is_linked)
        highest_val.append(item.highest_value)
        sampled.append(item)
        grade_weights = UNKNOWN_GRADE_WEIGHTS if item.grade is None and not is_linked else GRADE_WEIGHTS
        full_cohort = item.grade is not None and item.category is not None and item.cells is not None
        weighted = weighted_rows(rows, grade_weights, item_priors=item_priors,
                                 empirical_share=VISIBLE_ITEM_PRIOR_SHARE if full_cohort else PARTIAL_ITEM_PRIOR_SHARE)
        if cat_weights:
            adjusted = tuple((row, weight * cat_weights.get(id(row), 1.0)) for row, weight in weighted)
            total_w = sum(weight for _, weight in adjusted)
            if total_w > 0:
                weighted = tuple((row, weight / total_w) for row, weight in adjusted)
        variants, chances = zip(*weighted)
        # 分层采样保持每个候选的概率，例如两个等概率价档各取一半。
        rng = np.random.default_rng(8001 + item.row * BOARD_COLUMNS + item.col)
        selected = np.searchsorted(np.cumsum(chances), rng.permutation(SCENARIO_QUANTILES))
        columns.append(tuple(np.asarray(values)[selected] for values in zip(*(
            (row.price, row.grade, row.category, row.cells) for row in variants
        ))))
    if columns:
        price, grade, category, cells = (np.column_stack(field) for field in zip(*columns))
    else:
        price = cells = np.zeros((SCENARIOS, 0), dtype=int)
        grade = category = np.empty((SCENARIOS, 0), dtype=str)
    item_ceiling = hv_ceiling if max_price is None else (min(max_price, hv_ceiling) if hv_ceiling is not None else max_price)
    return (price.astype(float), grade, category, cells, np.asarray(fixed, dtype=bool),
            np.asarray(linked, dtype=bool), np.asarray(highest_val, dtype=bool),
            priced, inferred, tuple(sampled), item_ceiling)


def weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> int:
    order = np.argsort(values)
    totals = np.cumsum(weights[order])
    index = np.searchsorted(totals, percentile * totals[-1])
    return round(float(values[order[index]]))


def known_scope_amount(metrics: dict[str, int]) -> int | None:
    if 'total' in metrics:
        return metrics['total']
    if 'per_item' in metrics and 'count' in metrics:
        return metrics['per_item'] * metrics['count']
    if 'per_cell' in metrics and 'cells' in metrics:
        return metrics['per_cell'] * metrics['cells']
    return None


def complete_scope_dimensions(
    board: tuple['BoardItem', ...], scope: str, group: str,
    metrics: dict[str, int], top_grades: tuple[str, ...] = (), *, complete: bool = False,
) -> dict[str, int]:
    """从完整轮廓推算件数和占格，并与数值线索核对。"""
    if not complete and not metrics.keys() & {'count', 'cells'}:
        return {}
    if scope == 'grade':
        unique_top = top_grades[0] if len(top_grades) == 1 else None
        items = tuple(
            item for item in board
            if item.grade == group or (item.grade is None and item.highest_quality and unique_top == group)
        )
    elif scope == 'category':
        items = tuple(item for item in board if item.category == group)
    elif scope == 'size':
        items = tuple(item for item in board if item.cells is None or item.cells == int(group))
    else:
        items = board
    if any(item.cells is None or (not complete and not item.outline_confirmed) for item in items):
        return {}
    count, cells = len(items), sum(item.cells for item in items)
    if any(metrics[key] != value for key, value in (('count', count), ('cells', cells)) if key in metrics):
        return {}
    return {'count': count, 'cells': cells}


def _revealed_grade_dimensions(
    board: tuple['BoardItem', ...], facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    top_grades: tuple[str, ...], by_group: dict[tuple[str, str], dict[str, int]],
) -> dict[str, dict[str, int]]:
    if not board:
        return {}
    known_grades, absent_grades = _grade_presence(board, facts)
    if (highest := highest_grade_limit(board, facts)) is not None:
        known_grades.add(highest)
        absent_grades.update(GRADE_ORDER[GRADE_ORDER.index(highest) + 1:])
    dimensions: dict[str, dict[str, int]] = {}
    for grade in {f.group for f in facts if f.scope == 'grade' and f.metric == 'complete'
                  and f.value > 0 and f.group in GRADE_ORDER}:
        metrics = by_group.get(('grade', grade), {})
        dims = complete_scope_dimensions(board, 'grade', grade, metrics, top_grades, complete=True)
        if dims and (dims['count'] or grade not in known_grades):
            dimensions[grade] = dims
    if not dimensions:
        return dimensions

    # 保留只能匹配已揭示品质的未识别轮廓，等盘面或后续线索确认后再闭环。
    occupied = {cell for item in board for cell in item.visible_cells}
    for item in board:
        if item.grade is not None or (item.highest_quality and len(top_grades) == 1):
            continue
        candidates = highest_outline_candidates(item, top_grades, catalog) if item.highest_quality else ()
        candidates = candidates or outline_candidates(item, catalog, occupied)
        possible_grades = {row.grade for row in candidates} - absent_grades
        if not possible_grades and item.highest_quality:
            possible_grades = set(top_grades)
        if possible_grades and possible_grades <= dimensions.keys():
            for grade in possible_grades:
                dimensions.pop(grade)
    return dimensions


@lru_cache(maxsize=128)
def catalog_rates(catalog: tuple[Collectible, ...], scope: str, group: str,
                  item_priors: ItemPriors | None = None) -> tuple[float, float]:
    cohort = tuple(row for row in catalog if matches(row, scope, group))
    weights = weighted_rows(cohort, item_priors=item_priors)
    expected_price = sum(row.price * weight for row, weight in weights)
    expected_cells = sum(row.cells * weight for row, weight in weights)
    return expected_price, expected_price / expected_cells if expected_cells else 0


@lru_cache(maxsize=128)
def catalog_median_rates(catalog: tuple[Collectible, ...], scope: str, group: str,
                         item_priors: ItemPriors | None = None) -> tuple[int, int]:
    cohort = tuple(row for row in catalog if matches(row, scope, group))
    samples = weighted_rows(cohort, item_priors=item_priors)
    if not samples:
        return 0, 0
    weights = np.array([weight for _, weight in samples])
    prices = np.array([row.price for row, _ in samples])
    densities = np.array([row.price / row.cells for row, _ in samples])
    return weighted_percentile(prices, weights, .5), weighted_percentile(densities, weights, .5)


@lru_cache(maxsize=128)
def _open_scope_rates(
    catalog: tuple[Collectible, ...], complete_categories: frozenset[str], absent_grades: frozenset[str],
    scope: str, group: str, max_cells: int, max_price: int | None,
    item_priors: ItemPriors | None = None,
) -> tuple[int, int]:
    """剔除已完成品类与禁用品质后，按面积加权计算剩余暗处藏品的典型单件价与单格密度。"""
    excluded = complete_categories
    cohort = tuple(
        row for row in catalog
        if matches(row, scope, group)
        and row.category not in excluded
        and row.grade not in absent_grades
        and row.cells <= max_cells
        and (max_price is None or row.price <= max_price)
    )
    if not cohort:
        return catalog_median_rates(catalog, scope, group, item_priors)
    samples = weighted_rows(cohort, UNSEEN_GRADE_WEIGHTS, item_priors=item_priors)
    weights = np.array([weight for _, weight in samples], dtype=float)
    prices = np.array([row.price for row, _ in samples], dtype=float)
    cell_arr = np.array([row.cells for row, _ in samples], dtype=float)
    return weighted_percentile(prices, weights, .5), weighted_percentile(prices / cell_arr, weights, .5)


def empty_board_mask(occupied: frozenset[tuple[int, int]]) -> np.ndarray:
    """生成 10x12 盘面上尚未被遮挡的空闲格布尔掩码。"""
    free = np.ones((BOARD_ROWS, BOARD_COLUMNS), dtype=bool)
    for row, column in occupied:
        if 0 <= row < BOARD_ROWS and 0 <= column < BOARD_COLUMNS:
            free[row, column] = False
    return free


def count_placements(free: np.ndarray, width: int, height: int) -> int:
    """统计给定矩形朝向在空闲盘面上可摆放的位置数量。"""
    if width > BOARD_COLUMNS or height > BOARD_ROWS:
        return 0
    footprints = np.lib.stride_tricks.sliding_window_view(free, (height, width))
    return int(footprints.all(axis=(2, 3)).sum())


def placement_score(free: np.ndarray, width: int, height: int) -> float:
    """计算支持旋转时的平均可放位置权重。"""
    return (count_placements(free, width, height) + count_placements(free, height, width)) / 2


@lru_cache(maxsize=128)
def _cavity_geometry(free_bytes: bytes, shapes: tuple[tuple[int, int], ...], min_cell: int) -> tuple[int, float]:
    free = np.frombuffer(free_bytes, dtype=bool).reshape(BOARD_ROWS, BOARD_COLUMNS)
    total_free = int(free.sum())
    if total_free == 0 or not shapes:
        return 0, 0.0
    visited = np.zeros_like(free, dtype=bool)
    packable = 0
    compact_weighted = 0.0
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLUMNS):
            if not free[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            comp: list[tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLUMNS and free[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            area = len(comp)
            if area < min_cell:
                continue
            comp_mask = np.zeros_like(free, dtype=bool)
            for cr, cc in comp:
                comp_mask[cr, cc] = True
            if not any(w <= BOARD_COLUMNS and h <= BOARD_ROWS and count_placements(comp_mask, w, h) > 0
                       for w, h in shapes):
                continue
            packable += area
            rs = [p[0] for p in comp]
            cs = [p[1] for p in comp]
            bbox = (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1)
            fill = area / max(1, bbox)
            compact_weighted += area * min(1.0, 0.45 + 0.55 * fill)
    return packable, (compact_weighted / packable if packable else 0.0)


def empty_cavity_stats(free: np.ndarray, remaining_catalog: tuple[Collectible, ...]) -> tuple[int, float]:
    """计算未揭示空闲格连通块的可摆放剩余面积上界与几何紧致度。"""
    if not remaining_catalog:
        return 0, 0.0
    shapes = tuple(sorted({(r.width, r.height) for r in remaining_catalog}
                          | {(r.height, r.width) for r in remaining_catalog}))
    min_cell = min(r.cells for r in remaining_catalog)
    return _cavity_geometry(np.ascontiguousarray(free, dtype=bool).tobytes(), shapes, min_cell)


@lru_cache(maxsize=128)
def _non_z_placement_weights(
    catalog: tuple[Collectible, ...], occupied: frozenset[tuple[int, int]],
    grade_counts: tuple[tuple[str, int], ...], seen_grade_cells: tuple[tuple[str, int], ...] = (),
    item_priors: ItemPriors | None = None,
) -> tuple[tuple[Collectible, ...], np.ndarray]:
    """Estimate the remaining quality mix and rank feasible unseen items."""
    free = empty_board_mask(occupied)
    placements = {(row.width, row.height): 0.0 for row in catalog}
    for dims in placements:
        placements[dims] = placement_score(free, *dims)
    feasible = tuple(row for row in catalog if placements[row.width, row.height] > 0)
    if not feasible:
        return (), np.zeros(0, dtype=float)
    counts = dict(grade_counts)
    if item_priors is None:
        observed = sum(counts.values())
        prior_total = sum(UNSEEN_GRADE_WEIGHTS[g] for g in {row.grade for row in feasible})
        weights = np.zeros(len(feasible), dtype=float)
        for idx, (row, weight) in enumerate(weighted_rows(feasible, UNSEEN_GRADE_WEIGHTS)):
            if observed and prior_total:
                prior_p = UNSEEN_GRADE_WEIGHTS[row.grade] / prior_total
                post_p = (UNSEEN_PRIOR_STRENGTH * prior_p + counts.get(row.grade, 0)) / (UNSEEN_PRIOR_STRENGTH + observed)
                weight *= post_p / prior_p
            weights[idx] = weight * placements[row.width, row.height]
        return feasible, weights
    seen_area = dict(seen_grade_cells)
    transition = float(np.clip((len(occupied) - 40) / 14, 0.0, 1.0))
    power = 1 - transition * (1 - UNSEEN_PLACEMENT_POWER)
    prior = {}
    present_grades = {row.grade for row in feasible}
    prior_total = sum(UNSEEN_GRADE_WEIGHTS[g] for g in present_grades)
    for grade in present_grades:
        expected = EXPECTED_GRADE_CELLS[grade]
        remaining = max(0.25, 1 - seen_area.get(grade, 3 * counts.get(grade, 0)) / expected)
        historical = UNSEEN_GRADE_WEIGHTS[grade] / prior_total
        observed_mix = historical + counts.get(grade, 0) / UNSEEN_PRIOR_STRENGTH
        residual = historical * (1 - UNSEEN_SATURATION_WEIGHT + UNSEEN_SATURATION_WEIGHT * remaining)
        prior[grade] = observed_mix * (1 - transition) + residual * transition
    weights = np.zeros(len(feasible), dtype=float)
    rows = weighted_rows(feasible, prior, item_priors=item_priors, empirical_share=0.25 + 0.50 * transition)
    for idx, (row, weight) in enumerate(rows):
        weights[idx] = weight * placements[row.width, row.height] ** power
    return tuple(row for row, _ in rows), weights


def _apply_observed_means(
    feasible: tuple[Collectible, ...],
    weights: np.ndarray,
    observed_means: tuple[tuple[str, str, str, int], ...],
    shrink: float,
) -> np.ndarray:
    """用局内已确认的品质/品类均价线索，对未见区可摆放候选价做贝叶斯收缩。"""
    prices = np.array([row.price for row in feasible], dtype=float)
    if not observed_means or shrink <= 0 or not feasible:
        return prices
    cells = np.array([row.cells for row in feasible], dtype=float)
    grades = np.array([row.grade for row in feasible], dtype=object)
    cats = np.array([row.category for row in feasible], dtype=object)
    # 品类先收、品质后收或按给定顺序融合；各自比对同范围加权均值后做有界收缩。
    scale_by_item = np.ones(len(feasible), dtype=float)
    for scope, group, metric, obs_val in observed_means:
        if obs_val <= 0:
            continue
        mask = (grades == group) if scope == 'grade' else (cats == group) if scope == 'category' else None
        if mask is None or not mask.any():
            continue
        w_sub = weights[mask]
        w_sum = float(w_sub.sum())
        if w_sum <= 0:
            continue
        if metric == 'per_item':
            prior_mean = float((prices[mask] * w_sub).sum() / w_sum)
            denom = prior_mean
        elif metric == 'per_cell':
            area_sub = float((cells[mask] * w_sub).sum())
            denom = float((prices[mask] * w_sub).sum() / area_sub) if area_sub > 0 else 0.0
        else:
            denom = 0.0
        if denom > 0:
            ratio = max(0.25, min(2.8, obs_val / denom))
            factor = 1.0 + shrink * (ratio - 1.0)
            scale_by_item[mask] *= factor
    return prices * scale_by_item


def _unseen_prices(
    feasible: tuple[Collectible, ...], weights: np.ndarray, observed_means: tuple[tuple[str, str, str, int], ...],
    shrink: float, item_priors: ItemPriors | None, limit_density: bool,
) -> np.ndarray:
    prices = _apply_observed_means(feasible, weights, observed_means, shrink)
    if item_priors is None or not feasible:
        return prices
    area = sum(row.cells * weight for row, weight in zip(feasible, weights))
    density = float(prices @ weights) / area if area > 0 else 0.0
    if limit_density and density > 68_000:
        excess = density - 68_000
        limited = 68_000 + 7_000 * excess / (7_000 + excess)
        return prices * (limited / density)
    if density > GEOMETRY_DENSITY_SOFT_LIMIT and not any(mean > 0 for _, _, _, mean in observed_means):
        # Sparse geometry alone is weak evidence for an unusually expensive remaining mix.
        limited = GEOMETRY_DENSITY_SOFT_LIMIT + 0.30 * (density - GEOMETRY_DENSITY_SOFT_LIMIT)
        return prices * (limited / density)
    return prices


@lru_cache(maxsize=128)
def remaining_density(
    catalog: tuple[Collectible, ...], occupied: frozenset[tuple[int, int]],
    grade_counts: tuple[tuple[str, int], ...],
    observed_means: tuple[tuple[str, str, str, int], ...] = (),
    shrink: float = 0.0,
    *, seen_grade_cells: tuple[tuple[str, int], ...] = (), item_priors: ItemPriors | None = None,
    limit_density: bool = False,
) -> float:
    """只在尚能放下该轮廓的位置上补值，用已确认品质与品质/品类均价作贝叶斯修正。"""
    feasible, weights = _non_z_placement_weights(catalog, occupied, grade_counts, seen_grade_cells, item_priors)
    if not feasible:
        return 0.0
    cells = np.array([row.cells for row in feasible], dtype=float)
    prices = _unseen_prices(feasible, weights, observed_means, shrink, item_priors, limit_density)
    area = float((cells * weights).sum())
    return float((prices * weights).sum()) / area if area else 0.0


def sample_unseen_non_z_items(
    non_z_catalog: tuple[Collectible, ...], occupied: frozenset[tuple[int, int]],
    grade_counts: tuple[tuple[str, int], ...], missing_counts: np.ndarray,
    hard_room: np.ndarray, target_cells: int | None = None, used_plus_accounted_z: np.ndarray | None = None,
    observed_means: tuple[tuple[str, str, str, int], ...] = (), shrink: float = 0.0,
    *, seen_grade_cells: tuple[tuple[str, int], ...] = (), item_priors: ItemPriors | None = None,
    limit_density: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """已知整盒总件数时，按经验品质频率与盘面可放形状抽取未见非 Z 藏品。"""
    out_price = np.zeros(SCENARIOS)
    out_cells = np.zeros(SCENARIOS)
    feasible, raw_weights = _non_z_placement_weights(non_z_catalog, occupied, grade_counts, seen_grade_cells, item_priors)
    if not feasible or float(raw_weights.sum()) <= 0:
        return out_price, out_cells

    probs = raw_weights / raw_weights.sum()
    cat_prices = _unseen_prices(feasible, raw_weights, observed_means, shrink, item_priors, limit_density)
    cat_cells = np.array([row.cells for row in feasible], dtype=int)
    min_cell = int(cat_cells.min())
    rng = np.random.default_rng(9103)

    for scenario in range(SCENARIOS):
        room = int(round(float(hard_room[scenario])))
        k = int(missing_counts[scenario])
        if k <= 0 or room < min_cell:
            continue
        k = min(k, room // min_cell)
        target_rem = (
            max(k * min_cell, int(round(float(target_cells - used_plus_accounted_z[scenario]))))
            if target_cells is not None and used_plus_accounted_z is not None else None
        )
        rem_room = room
        rem_k = k
        rem_target = target_rem
        total_p = 0.0
        total_c = 0
        while rem_k > 0:
            max_allowed = rem_room - (rem_k - 1) * min_cell
            valid = np.flatnonzero(cat_cells <= max_allowed)
            if not valid.size:
                break
            sub_p = probs[valid]
            if rem_target is not None:
                desired = max(float(min_cell), float(rem_target) / rem_k)
                cell_diff = cat_cells[valid] - desired
                sub_p = sub_p * np.exp(-0.5 * (cell_diff / 1.5) ** 2)
            sub_sum = float(sub_p.sum())
            if sub_sum <= 0:
                sub_p = probs[valid]
                sub_sum = float(sub_p.sum())
            pick = int(rng.choice(valid, p=sub_p / sub_sum))
            c = int(cat_cells[pick])
            total_p += float(cat_prices[pick])
            total_c += c
            rem_room -= c
            rem_k -= 1
            if rem_target is not None:
                rem_target = max(rem_k * min_cell, rem_target - c)
        out_price[scenario] = total_p
        out_cells[scenario] = float(total_c)
    return out_price, out_cells


def sample_unseen_z(
    z_catalog: tuple[Collectible, ...], free: np.ndarray, qualities: np.ndarray,
    used_cells: np.ndarray, accounted_cells: np.ndarray, visible_cells: int,
    *, target_items: int | None = None, seen_items: int = 0, target_cells: int | None = None,
    accounted_non_z_items: np.ndarray | None = None, min_total_z: int = 0,
    mean_per_item: int = 0, mean_per_cell: int = 0,
    item_priors: ItemPriors | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按 0–4 件 Z 二项后验与剩余空间/件数约束，为各情景单独抽取未见 Z 藏品。"""
    max_slots = max(2, len(Z_COUNT_PRIOR) - 1)
    z_price = np.zeros(SCENARIOS)
    z_cells = np.zeros(SCENARIOS)
    z_count = np.zeros(SCENARIOS, dtype=int)
    z_cats = np.full((SCENARIOS, max_slots), '', dtype=object)
    catalog_weights = weighted_rows(z_catalog, item_priors=item_priors) if item_priors is not None else ((r, 1.0) for r in z_catalog)
    weighted = [(row, placement_score(free, row.width, row.height), weight) for row, weight in catalog_weights]
    feasible = [(row, score, weight) for row, score, weight in weighted if score > 0]
    if not feasible:
        return z_price, z_cells, z_count, z_cats

    rows = tuple(row for row, _, _ in feasible)
    power = 1.0 if item_priors is None or visible_cells < 70 else UNSEEN_PLACEMENT_POWER
    probs = np.array([weight * score ** power for _, score, weight in feasible], dtype=float)
    cat_prices = np.array([row.price for row in rows], dtype=float)
    cat_cells = np.array([row.cells for row in rows], dtype=int)
    cat_names = np.array([row.category for row in rows], dtype=object)
    for numerator, target in ((cat_prices, mean_per_item), (cat_prices / cat_cells, mean_per_cell)):
        if target > 0:
            probs *= np.exp(-0.65 * np.abs(np.log(numerator / target)))
    probs /= probs.sum()
    remaining_shape_likelihood = 1.0
    if item_priors is not None and visible_cells >= 70:
        usable_large = sum(weight for row, _, weight in feasible if row.cells > 2)
        large = sum(weight for row, _, weight in weighted if row.cells > 2)
        if large:
            fragment_penalty = min(1.0, (visible_cells - 65) / 20)
            remaining_shape_likelihood -= 0.85 * fragment_penalty * (1 - 0.75 * usable_large / large)
    min_cells = int(cat_cells.min())

    seen_z = (qualities == 'Z').sum(axis=1)
    cap_cells = min(BOARD_CAPACITY, target_cells) if target_cells is not None else BOARD_CAPACITY
    hard_room = np.maximum(0, cap_cells - np.maximum(used_cells, visible_cells) - accounted_cells)
    if target_items is not None and target_items > 0:
        visible_fraction = np.full(SCENARIOS, float(np.clip(max(0, seen_items) / target_items, 0.0, 1.0)))
    elif target_cells is not None and target_cells > 0:
        visible_fraction = np.clip(np.maximum(used_cells, visible_cells) / max(1, target_cells), 0.0, 1.0)
    else:
        visible_fraction = np.clip(
            np.maximum(used_cells, visible_cells) / np.maximum(OCCUPANCY_PRIOR, max(1, visible_cells)),
            0.0,
            1.0,
        )
    acct_nz = accounted_non_z_items if accounted_non_z_items is not None else np.zeros(SCENARIOS)
    max_extra_by_items = (
        np.maximum(0, target_items - seen_items - np.floor(acct_nz).astype(int))
        if target_items is not None else None
    )
    rng = np.random.default_rng(9101)
    draws = rng.choice(len(rows), size=(SCENARIOS, max_slots), p=probs)
    k_values = np.arange(len(Z_COUNT_PRIOR))

    def draw_fitting(room: float, count: int, cand_indices: np.ndarray) -> list[int]:
        picked: list[int] = []
        rem_room = room
        for slot in range(min(max(0, count), max_slots)):
            idx = int(cand_indices[slot])
            if cat_cells[idx] <= rem_room:
                picked.append(idx)
                rem_room -= cat_cells[idx]
                continue
            fit = np.flatnonzero(cat_cells <= rem_room)
            if not fit.size:
                break
            fit_probs = probs[fit]
            fit_probs = fit_probs / fit_probs.sum()
            chosen = int(rng.choice(fit, p=fit_probs))
            picked.append(chosen)
            rem_room -= cat_cells[chosen]
        return picked

    for scenario in range(SCENARIOS):
        sz = int(seen_z[scenario])
        q_obs = float(visible_fraction[scenario])
        room = float(hard_room[scenario])
        rem_items = int(max_extra_by_items[scenario]) if max_extra_by_items is not None else None
        posterior = np.zeros(len(Z_COUNT_PRIOR), dtype=float)
        for total_z, prior in enumerate(Z_COUNT_PRIOR):
            if total_z < max(sz, min_total_z):
                continue
            extra_z = total_z - sz
            if rem_items is not None and extra_z > rem_items:
                continue
            min_needed = extra_z * min_cells + (max(0, rem_items - extra_z) if rem_items is not None else 0)
            if min_needed > room:
                continue
            c_factor = float(comb(total_z, sz))
            likelihood = (q_obs ** sz if sz else 1.0) * ((1.0 - q_obs) ** extra_z if extra_z else 1.0)
            posterior[total_z] = prior * c_factor * likelihood * remaining_shape_likelihood ** extra_z
        total_post = float(posterior.sum())
        if total_post <= 0:
            continue
        posterior /= total_post
        chosen_total = int(rng.choice(k_values, p=posterior))
        picked = draw_fitting(room, chosen_total - sz, draws[scenario])
        z_count[scenario] = len(picked)
        for slot, idx in enumerate(picked[:max_slots]):
            z_price[scenario] += cat_prices[idx]
            z_cells[scenario] += cat_cells[idx]
            z_cats[scenario, slot] = cat_names[idx]
        if sz == 0 and len(picked) == 1 and (mean_per_item or mean_per_cell):
            area = cat_cells[picked[0]]
            same_category = cat_names == cat_names[picked[0]]
            feasible_prices = cat_prices[(cat_cells == area) & same_category]
            target = mean_per_item or mean_per_cell * area
            z_price[scenario] = np.clip(target, feasible_prices.min(), feasible_prices.max())
    return z_price, z_cells, z_count, z_cats


def _sample_z_cells_value(
    z_catalog: tuple[Collectible, ...],
    free_geom: np.ndarray,
    seen_count: np.ndarray,
    dark_occupied: np.ndarray,
    fallback_rate: float,
    exact_count: int | None = None,
    *, item_priors: ItemPriors | None = None,
) -> np.ndarray:
    """按 Z 图鉴尺寸组合后验分布为暗处 Z 总占格抽样非线性情景价值，避免小件每格均价对大件虚高倍乘。"""
    values = np.zeros(SCENARIOS, dtype=float)
    if not float(dark_occupied.max()) > 0:
        return values
    by_sz_scores: dict[int, list[tuple[Collectible, float]]] = defaultdict(list)
    catalog_weights = weighted_rows(z_catalog, item_priors=item_priors) if item_priors is not None else ((r, 1.0) for r in z_catalog)
    for row, weight in catalog_weights:
        score = placement_score(free_geom, row.width, row.height)
        if score > 0:
            by_sz_scores[row.cells].append((row, score * weight))
    if not by_sz_scores:
        return dark_occupied * fallback_rate

    sz_prices: dict[int, np.ndarray] = {}
    sz_probs: dict[int, np.ndarray] = {}
    sz_weights: dict[int, float] = {}
    total_w = 0.0
    for sz, pairs in by_sz_scores.items():
        ws = np.array([s for _, s in pairs], dtype=float)
        sw = float(ws.sum())
        sz_weights[sz] = sw
        sz_prices[sz] = np.array([r.price for r, _ in pairs], dtype=float)
        sz_probs[sz] = ws / sw
        total_w += sw
    avail_sizes = tuple(sorted(sz_weights))
    sz_rel = {sz: sz_weights[sz] / total_w for sz in avail_sizes}

    def solve_combos(rem: int, seen_z: int, max_k: int) -> tuple[tuple[tuple[int, ...], ...], np.ndarray] | None:
        raw_combos: list[tuple[int, ...]] = []
        req_k = max(0, exact_count - seen_z) if exact_count is not None else None
        limit_k = req_k if req_k is not None else max_k
        if limit_k <= 0 or rem <= 0:
            return None

        def _dfs(left: int, min_idx: int, chosen: list[int]) -> None:
            if left == 0:
                if req_k is None or len(chosen) == req_k:
                    raw_combos.append(tuple(chosen))
                return
            if len(chosen) >= limit_k:
                return
            for i in range(min_idx, len(avail_sizes)):
                sz = avail_sizes[i]
                if sz > left:
                    break
                chosen.append(sz)
                _dfs(left - sz, i, chosen)
                chosen.pop()

        _dfs(rem, 0, [])
        if not raw_combos:
            return None
        ws = np.zeros(len(raw_combos), dtype=float)
        for idx, combo in enumerate(raw_combos):
            k = len(combo)
            tz = seen_z + k
            prior = (
                Z_COUNT_PRIOR[tz] if tz < len(Z_COUNT_PRIOR)
                else Z_COUNT_PRIOR[-1] * (0.20 ** (tz - (len(Z_COUNT_PRIOR) - 1)))
            )
            counts = Counter(combo)
            mult = factorial(k)
            for m in counts.values():
                mult //= factorial(m)
            w = prior * mult
            for sz in combo:
                w *= sz_rel[sz]
            ws[idx] = w
        wsum = float(ws.sum())
        if wsum <= 0:
            return None
        return tuple(raw_combos), ws / wsum

    rng = np.random.default_rng(9107)
    combo_cache: dict[tuple[int, int], tuple[tuple[tuple[int, ...], ...], np.ndarray] | None] = {}
    for s in range(SCENARIOS):
        rem = int(round(float(dark_occupied[s])))
        if rem <= 0:
            continue
        seen_z = int(seen_count[s])
        key = (seen_z, rem)
        if key not in combo_cache:
            base_k = max(1, (len(Z_COUNT_PRIOR) - 1) - seen_z)
            solved = solve_combos(rem, seen_z, min(base_k, rem))
            if solved is None and exact_count is None and base_k < min(6, rem):
                solved = solve_combos(rem, seen_z, min(6, rem))
            combo_cache[key] = solved
        else:
            solved = combo_cache[key]
        if solved is None:
            values[s] = dark_occupied[s] * fallback_rate
            continue
        combos, probs = solved
        combo = combos[int(rng.choice(len(combos), p=probs))]
        total_v = 0.0
        for sz in combo:
            ps = sz_prices[sz]
            total_v += float(rng.choice(ps, p=sz_probs[sz]))
        values[s] = total_v
    return values


def completed_category_means(
    board: tuple['BoardItem', ...], facts: tuple[Fact, ...], catalog: tuple[Collectible, ...],
    complete_categories: frozenset[str] = frozenset(),
) -> tuple[CompletedCategoryMean, ...]:
    """全品类均价只有在件数可以确定时才能换算小计。"""
    completed = {fact.group for fact in facts if fact.scope == 'category' and fact.metric == 'complete'}
    means = {fact.group: fact.value for fact in facts
             if fact.scope == 'category' and fact.metric == 'per_item' and fact.group in completed}
    explicit = {fact.group for fact in facts
                if fact.scope == 'category' and fact.metric in ('count', 'total')}
    if not means:
        return ()
    unknown = tuple(item for item in board if item.category is None)
    # 标签没读到时，以品质和面积的图鉴候选判断是否仍可能属于该品类；确认无图标轮廓优先排除已完成品类。
    possible_list: list[set[str]] = []
    for item in unknown:
        matched = {row.category for row in catalog if row.cells == item.cells
                   and (item.grade is None or item.grade == row.grade)}
        if item.outline_confirmed and complete_categories:
            matched = (matched - complete_categories) or matched
        possible_list.append(matched)
    possible = tuple(possible_list)
    unresolved = {category for types in possible for category in types}
    results = []
    for category, average in sorted(means.items()):
        if category in explicit:
            continue
        tagged = tuple(item for item in board if item.category == category and item.outline_confirmed)
        unconfirmed_outline = any(item.category == category and not item.outline_confirmed for item in board)
        exact_prices = sum(item.exact_price or 0 for item in tagged)
        known_count = len(tagged)
        closed = (known_count > 0 and not unconfirmed_outline and all(possible) and category not in unresolved
                  and exact_prices <= known_count * average)
        results.append(CompletedCategoryMean(category, average, known_count, closed))
    return tuple(results)


@dataclass(frozen=True)
class ScenarioDistribution:
    """盘面 384 个蒙特卡洛情景及未见区拆解，供估价、对手信号与信息价值共用。"""
    items: int
    cells: int
    priced: int
    grade_cells: tuple[tuple[str, int], ...]
    inferred: int
    category_means: tuple[CompletedCategoryMean, ...]
    whole_value: BoardValue | None
    visible_footprint: frozenset[tuple[int, int]]
    solid_count: int
    sampled: tuple['BoardItem', ...]
    corrected: np.ndarray
    raw_prices: np.ndarray
    qualities: np.ndarray
    categories: np.ndarray
    item_cells: np.ndarray
    fixed: np.ndarray
    weights: np.ndarray
    supported: np.ndarray
    modeled: np.ndarray
    projected: np.ndarray
    extra: np.ndarray
    floor: int
    used_cells: np.ndarray
    accounted_grades: frozenset[str]
    absent_grades: frozenset[str]
    closed_categories: frozenset[str]
    complete_categories: frozenset[str]
    accounted_cells: np.ndarray
    accounted_value: np.ndarray
    unseen_z_price: np.ndarray
    unseen_z_cells: np.ndarray
    unseen_z_count: np.ndarray
    unseen_z_cats: np.ndarray
    non_z_missing: np.ndarray
    non_z_density: float
    non_z_catalog: tuple[Collectible, ...]
    non_z_grade_counts: tuple[tuple[str, int], ...]
    coverage_weight: float
    whole: dict[str, int]
    max_cells: int
    max_price: int | None
    item_ceiling: int | None
    top_grades: tuple[str, ...]
    groups: tuple[tuple[str, str, dict[str, int], np.ndarray, np.ndarray, np.ndarray, int | None], ...]
    premium_range: tuple[int, int, int, int] | None
    premium_joint_range: tuple[int, int] | None
    complete_grades: frozenset[str] = frozenset()


def locked_size_total(board, catalog, size, average, footprint):
    """Infer a rounded subtotal only when no other matching rectangle can fit."""
    items = [j for j in board if j.cells == size]
    if not items or size <= 0 or average <= 0 or not all(j.outline_confirmed for j in items):
        return None
    shapes = {(r.width, r.height) for r in catalog if r.cells == size}
    free = empty_board_mask(footprint)
    if not shapes or any(placement_score(free, w, h) for w, h in shapes):
        return None
    occupied = set(footprint)
    for item in board:
        if item.cells is None:
            rows = outline_candidates(item, catalog, occupied)
            if not rows or any(r.cells == size for r in rows):
                return None
    # Reject inconsistent OCR, ambiguous rounded sums and expensive searches.
    n = len(items)
    target = average * n
    sums = {0}
    for item in items:
        choices = {r.price for r in candidates(item, catalog)}
        if item.exact_price is not None:
            choices &= {item.exact_price}
        if not choices or len(sums) * len(choices) > 16384:
            return None
        sums = {v + p for v in sums for p in choices if v + p <= target + n // 2}
    feasible = [v for v in sums if 2 * abs(v - target) <= n]
    return feasible[0] if len(feasible) == 1 else None


def missing_z_display_floor(dist, catalog):
    """Preserve the lower quartile when the clue requires multiple unlocated Z items."""
    if not isinstance(dist, ScenarioDistribution) or dist.whole_value is not None or 'Z' in dist.absent_grades:
        return None
    metrics = next((m for scope, group, m, *_ in dist.groups if scope == 'grade' and group == 'Z'), {})
    if set(metrics) != {'cells'} or 'Z' in dist.complete_grades:
        return None
    if any(not j.grade or (j.grade == 'Z' and not j.outline_confirmed) for j in dist.sampled):
        return None
    known = sum(j.cells or 0 for j in dist.sampled if j.grade == 'Z')
    gap = metrics['cells'] - known
    if not known or not 2 <= gap <= BOARD_CAPACITY - len(dist.visible_footprint):
        return None
    # Even allowing all categories and ignoring layout, can one item fill the gap?
    sizes = {r.cells for r in catalog if r.grade == 'Z' and 0 < r.cells <= gap}
    if gap in sizes or not any(gap - n in sizes for n in sizes):
        return None
    return weighted_percentile(dist.projected, dist.weights, .25)


def repeat_price_guard(dist):
    """Return display and bid ceilings for repeated, unresolved high-variance cohorts."""
    if not isinstance(dist, ScenarioDistribution) or dist.whole_value is not None or not dist.sampled:
        return None
    groups = defaultdict(list)
    for i, item in enumerate(dist.sampled):
        if (item.category and item.outline_confirmed and item.cells and item.width and item.height
                and item.exact_price is None):
            groups[item.category, min(item.width, item.height), max(item.width, item.height)].append(i)
    repeated = [idx for idx in groups.values() if len(idx) >= 2]
    if not repeated or dist.weights.sum() <= 0:
        return None
    weights = dist.weights / dist.weights.sum()
    projected_mean = float(weights @ dist.projected)
    for idx in repeated:
        prices = dist.corrected[:, idx]
        spreads = np.sqrt(weights @ ((prices - weights @ prices) ** 2))
        # Two or more volatile slots can dominate the entire error budget.
        wide = spreads[spreads >= 0.8 * BID_STEP]
        if len(wide) >= 2 and np.linalg.norm(wide) > 0.10 * projected_mean:
            return (max(dist.floor, weighted_percentile(dist.projected, weights, .25)),
                    max(dist.floor, weighted_percentile(dist.supported, weights, .05)))
    return None


def simulate_board_scenarios(board: tuple['BoardItem', ...], facts: tuple[Fact, ...],
                             catalog: tuple[Collectible, ...], *,
                             item_priors: ItemPriors | None = None) -> ScenarioDistribution:
    """Build bid-risk scenarios by default, or forecast scenarios with explicit item priors."""
    facts = tuple(fact for fact in facts if fact.value >= 0)
    by_group: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    known_item = 0
    for fact in facts:
        if fact.metric in ('known_item', 'max_price'):
            known_item = max(known_item, fact.value)
        elif fact.metric not in ('complete', 'attrs_revealed', 'highest_grade', 'max_cells'):
            by_group[fact.scope, fact.group][fact.metric] = fact.value
    top_grades = possible_highest_grades(board, facts)
    revealed_dimensions = _revealed_grade_dimensions(board, facts, catalog, top_grades, by_group)
    complete_grades = frozenset(revealed_dimensions)
    revealed_absent = frozenset(grade for grade, dims in revealed_dimensions.items() if not dims['count'])
    top_grades = tuple(grade for grade in top_grades if grade not in revealed_absent)
    for grade, dims in revealed_dimensions.items():
        by_group['grade', grade].update(dims)
    for (scope, group), metrics in by_group.items():
        if (('per_cell' in metrics and 'cells' not in metrics) or ('per_item' in metrics and 'count' not in metrics)
                or (('count' in metrics) != ('cells' in metrics))):
            metrics.update(complete_scope_dimensions(board, scope, group, metrics, top_grades))
    complete_categories = frozenset(fact.group for fact in facts if fact.scope == 'category' and fact.metric == 'complete'
                                    and bool(board)
                                    and all(item.grade is not None and item.outline_confirmed
                                            for item in board if item.category == fact.group))
    visible_categories = {item.category for item in board}
    attrs_revealed_categories = frozenset(
        f.group for f in facts if f.scope == 'category' and f.metric == 'attrs_revealed'
        and f.value > 0 and f.group in visible_categories and item_priors is not None
    )
    empty_complete_categories = frozenset(
        cat for cat in complete_categories if not any(item.category == cat for item in board)
    )
    category_means = completed_category_means(board, facts, catalog, complete_categories)
    closed_categories = frozenset(line.category for line in category_means if line.subtotal_confirmed) | empty_complete_categories
    visible_means = {line.category: line for line in category_means if not line.subtotal_confirmed}
    for line in category_means:
        metrics = by_group['category', line.category]
        if line.subtotal_confirmed and known_scope_amount(metrics) is None:
            metrics['count'] = line.visible_count

    solid = tuple(item for item in board if item.cells is not None)
    visible_footprint = frozenset(cell for item in board for cell in item.visible_cells)
    visible_cells = len(visible_footprint)
    grade_cells: dict[str, int] = defaultdict(int)
    grade_counts: dict[str, int] = defaultdict(int)
    unique_top = top_grades[0] if len(top_grades) == 1 else None
    for item in solid:
        grade = item.grade or (unique_top if item.highest_quality else None)
        if grade:
            grade_cells[grade] += item.cells
            grade_counts[grade] += 1
    grades = tuple(sorted(grade_cells.items()))
    whole = dict(by_group.get(('all', ''), {}))
    hg_limit = highest_grade_limit(board, facts)
    higher_grades = set(GRADE_ORDER[GRADE_ORDER.index(hg_limit) + 1:]) if hg_limit is not None else set()
    known_grades, empty_grades = _grade_presence(board, facts)
    absent_grades = revealed_absent | empty_grades | (higher_grades - known_grades)
    max_cells = max_cells_limit(board, facts)
    max_price = max_price_limit(board, facts)
    prices, qualities, categories, cells, fixed, linked, highest_val, priced, inferred, sampled, item_ceiling = price_scenarios(
        board, catalog, top_grades, complete_categories, absent_grades, max_cells=max_cells, max_price=max_price,
        complete_grades=complete_grades, item_priors=item_priors,
    )

    def make_empty(whole_value: BoardValue) -> ScenarioDistribution:
        zeros = np.zeros(SCENARIOS)
        z_zeros = np.zeros(SCENARIOS, dtype=int)
        return ScenarioDistribution(
            len(solid), visible_cells, priced, grades, inferred, category_means, whole_value,
            visible_footprint, len(solid), sampled, prices, prices, qualities, categories, cells, fixed,
            np.ones(SCENARIOS), zeros, zeros, zeros, zeros, 0, np.zeros(SCENARIOS, dtype=int),
            complete_grades, absent_grades, closed_categories, complete_categories, zeros, zeros,
            zeros, zeros, z_zeros, np.full((SCENARIOS, 2), '', dtype=object), zeros, 0.0, (), (), 0.0,
            whole, max_cells, max_price, item_ceiling, top_grades, (), None, None, complete_grades,
        )

    if (amount := known_scope_amount(whole)) is not None:
        exact = whole.get('total')
        if exact is not None:
            rounding = 0
        elif 'per_item' in whole and 'count' in whole:
            rounding = whole['count']
        else:
            rounding = whole['cells']
        low = max(0, amount - rounding)
        return make_empty(BoardValue(len(solid), visible_cells, priced, grades, low, amount, exact, low,
                                     amount + rounding, inferred, category_means=category_means))

    groups = []
    penalties = np.zeros(SCENARIOS)
    if linked.any():
        ranks = np.select([qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)))
        penalties += (ranks[:, linked] < ranks.max(axis=1)[:, None]).sum(axis=1) * 4
    if max_price is not None and prices.shape[1]:
        excess_max = np.maximum(prices - max_price, 0).max(axis=1)
        penalties += np.where(excess_max > 0, 10.0 + excess_max / 50_000, 0.0)
    if highest_val.any() and prices.shape[1] > 1:
        for hv_idx in np.flatnonzero(highest_val):
            hv_prices = prices[:, hv_idx:hv_idx + 1]
            viol = np.maximum(prices - hv_prices, 0).max(axis=1)
            penalties += np.where(viol > 0, 10.0 + viol / 50_000, 0.0)
    used_cells = cells.sum(axis=1)
    whole_cells = whole.get('cells')
    whole_count = whole.get('count')
    capacity_limit = min(BOARD_CAPACITY, whole_cells) if whole_cells is not None else BOARD_CAPACITY
    penalties += np.maximum(used_cells - capacity_limit, 0) / 2
    z_metrics = by_group.get(('grade', 'Z'), {})
    z_confirmed_present = hg_limit == 'Z' or any(z_metrics.get(m, 0) > 0 for m in GRADE_PRESENCE_METRICS)
    z_per_item = z_per_cell = 0
    if known_scope_amount(z_metrics) is None and z_confirmed_present and 'Z' not in absent_grades:
        z_per_item = z_metrics.get('per_item', 0)
        z_per_cell = z_metrics.get('per_cell', 0)
    z_mask = qualities == 'Z'
    seen_z_count = z_mask.sum(axis=1)
    if 'Z' in absent_grades:
        penalties += seen_z_count * 10.0
    elif not z_confirmed_present:
        # 结算样本每局 0–2 件 Z。未揭示的额外 Z 可以出现，但置信度随件数降低。
        likely_z = max(2, sum(item.grade == 'Z' or (item.highest_quality and top_grades == ('Z',)) for item in sampled))
        penalties += np.maximum(seen_z_count - likely_z, 0) * log(2)
    for (scope, group), metrics in sorted(by_group.items()):
        if scope == 'grade':
            mask = qualities == group
        elif scope == 'category':
            mask = categories == group
        elif scope == 'size':
            mask = cells == int(group)
        else:
            mask = np.ones_like(cells, dtype=bool)
        count = mask.sum(axis=1)
        area = (cells * mask).sum(axis=1)
        if scope == 'all':
            count = np.maximum(count, len(solid) + inferred)
            area = np.maximum(area, visible_cells)
        if 'count' in metrics:
            penalties += np.maximum(count - metrics['count'], 0) * 1.8
        if 'cells' in metrics:
            penalties += np.maximum(area - metrics['cells'], 0) * 0.65
        amount = known_scope_amount(metrics)
        if (scope == 'size' and set(metrics) == {'per_item'} and len(sampled) == len(board)
                and len(visible_footprint) == sum(len(item.visible_cells) for item in board)):
            amount = locked_size_total(board, catalog, int(group), metrics['per_item'], visible_footprint)
        if amount is not None and np.any((prices * mask * fixed).sum(axis=1) > amount):
            # A conflicting subtotal cannot reduce confirmed individual prices.
            amount = None
        if amount is not None:
            subtotal = (prices * mask).sum(axis=1)
            excess = np.maximum(subtotal - amount, 0)
            penalties += excess / max(50_000, amount * 0.18)
        groups.append((scope, group, metrics, mask, count, area, amount))

    # Sample weights use all known scopes. Keep a fallback when the catalog and clues disagree.
    weights = np.exp(-np.minimum(40, penalties - penalties.min()))
    corrected = prices.copy()
    if z_per_item or z_per_cell:
        # Use the reported average as the price estimate for the sole located Z, bounded by its candidates.
        for idx in np.flatnonzero((z_mask & ~fixed).any(axis=0)):
            single = z_mask[:, idx] & (seen_z_count == 1)
            if single.any():
                candidates_z = prices[z_mask[:, idx], idx]
                target = z_per_item or z_per_cell * cells[single, idx]
                corrected[single, idx] = np.clip(target, candidates_z.min(), candidates_z.max())
    for _, _, _, mask, _, _, amount in groups:
        if amount is not None:
            variable = mask & ~fixed
            matched = (corrected * mask * fixed).sum(axis=1)
            subtotal = (corrected * variable).sum(axis=1)
            scale = np.minimum(1, np.maximum(amount - matched, 0) / np.maximum(subtotal, 1))
            corrected *= np.where(variable, scale[:, None], 1)

    confirmed: dict[str, int] = defaultdict(int)
    remainders: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(SCENARIOS))
    priced_remainders: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(SCENARIOS))
    seen_remainders: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(SCENARIOS))
    free_cells = np.maximum(0, capacity_limit - np.maximum(used_cells, visible_cells))
    occ_set = set(visible_footprint)
    free_geom = empty_board_mask(visible_footprint)
    open_excl_cats = complete_categories | closed_categories | attrs_revealed_categories
    z_open_cat = tuple(
        row for row in catalog
        if row.grade == 'Z' and row.category not in open_excl_cats
        and row.cells <= max_cells and (item_ceiling is None or row.price <= item_ceiling)
    ) or tuple(row for row in catalog if row.grade == 'Z' and row.cells <= max_cells)
    is_dashed = np.array([item.cells is None for item in sampled], dtype=bool)
    max_dashed_fit = np.zeros(len(sampled), dtype=int)
    for j, item in enumerate(sampled):
        if item.cells is None:
            cands = outline_candidates(item, catalog, occ_set, max_cells=max_cells)
            if item.category is None and complete_categories:
                c_open = tuple(row for row in cands if row.category not in complete_categories)
                cands = c_open or cands
            max_dashed_fit[j] = max((row.cells for row in cands), default=1)
    accounted_grades = set(complete_grades)
    accounted_cells = np.zeros(SCENARIOS)
    accounted_value = np.zeros(SCENARIOS)
    accounted_non_z_items = np.zeros(SCENARIOS)
    for scope, group, metrics, mask, count, area, amount in groups:
        subtotal = (corrected * mask).sum(axis=1)
        seen_only = np.zeros(SCENARIOS)
        complete_scope = ((scope == 'category' and group in complete_categories)
                          or (scope == 'grade' and group in complete_grades)) or bool(
            complete_scope_dimensions(board, scope, group, metrics, top_grades)
        )
        if amount is not None:
            confirmed[scope] += amount
            uncovered = np.maximum(amount - subtotal, 0)
            backed = uncovered
        else:
            counted = np.minimum(free_cells, np.maximum(metrics.get('count', 0) - count, 0))
            occupied = np.minimum(free_cells, np.maximum(metrics.get('cells', 0) - area, 0))
            dashed_headroom = np.zeros(SCENARIOS)
            if is_dashed.any():
                # 已计入单件价的虚线轮廓在情景内若抽小了，其可扩张的剩余占格不应作为“全新暗处藏品”重复计价。
                d_mask = mask[:, is_dashed]
                d_extra = np.maximum(0, max_dashed_fit[None, is_dashed] - cells[:, is_dashed])
                dashed_headroom = (d_extra * d_mask).sum(axis=1)
            dark_occupied = np.maximum(0.0, occupied - dashed_headroom)
            priced_extra = np.maximum(counted * metrics.get('per_item', 0), occupied * metrics.get('per_cell', 0))
            mean_evidence = np.maximum(count * metrics.get('per_item', 0), area * metrics.get('per_cell', 0))
            # 当高发品质（S/A）已有单件/每格均价且尚无件数线索时，结合经验总件数下限对未见件做保守合同支撑。
            if scope == 'grade' and group in ('S', 'A') and ('per_item' in metrics or 'per_cell' in metrics):
                min_box_occ = min(float(capacity_limit), float(OCCUPANCY_PRIOR[0]))
                min_rem_cells = np.maximum(0.0, min_box_occ - np.maximum(used_cells, visible_cells))
                min_rem_items = min_rem_cells / 3.3
                if whole_count is not None:
                    min_rem_items = np.minimum(min_rem_items, float(max(0, whole_count - len(sampled))))
                prior_p = GRADE_PRIOR_COUNTS[group] / sum(GRADE_PRIOR_COUNTS.values())
                seen_obs = max(1, sum(grade_counts.values()))
                post_p = (24.0 * prior_p + count) / (24.0 + seen_obs)
                exp_extra = min_rem_items * post_p
                cons_extra = np.maximum(0.0, exp_extra - 1.25 * np.sqrt(np.maximum(0.0, exp_extra * (1.0 - post_p))))
                min_total_cap = 6.0 if group == 'S' else 5.0
                cons_total = np.minimum(np.maximum(count.astype(float), min_total_cap), count + cons_extra)
                if metrics.get('per_item', 0) > 0:
                    mean_evidence = np.maximum(mean_evidence, cons_total * metrics['per_item'])
                elif metrics.get('per_cell', 0) > 0:
                    t_item, t_cell = catalog_rates(catalog, 'grade', group, item_priors)
                    avg_cells_g = (t_item / t_cell) if t_cell else 3.0
                    extra_g_cells = np.maximum(0.0, cons_total - count) * avg_cells_g
                    mean_evidence = np.maximum(mean_evidence, (area + extra_g_cells) * metrics['per_cell'])
            backed = np.maximum(priced_extra, mean_evidence - subtotal)
            uncovered = backed
            if scope == 'category' and group in visible_means:
                line = visible_means[group]
                observed_mean = max(0, line.average - 1) * line.visible_count
                backed = np.maximum(priced_extra, np.maximum(observed_mean, area * metrics.get('per_cell', 0)) - subtotal)
                uncovered = np.maximum(uncovered, backed)
            if 'count' in metrics or 'cells' in metrics:
                typical_item, typical_cell = _open_scope_rates(
                    catalog, open_excl_cats, absent_grades, scope, group, max_cells, max_price, item_priors,
                )
                if (scope == 'grade' and group == 'Z' and 'cells' in metrics
                        and 'per_cell' not in metrics and 'total' not in metrics):
                    extra = _sample_z_cells_value(
                        z_open_cat, free_geom, count, dark_occupied,
                        metrics.get('per_cell', typical_cell),
                        exact_count=metrics.get('count'),
                        item_priors=item_priors,
                    )
                else:
                    extra = np.maximum(counted * metrics.get('per_item', typical_item),
                                       dark_occupied * metrics.get('per_cell', typical_cell))
                uncovered = np.maximum(uncovered, extra)
        remainders[scope] += uncovered
        priced_remainders[scope] += backed
        if complete_scope:
            seen_only = uncovered
        if scope != 'grade':
            seen_remainders[scope] += seen_only
            continue
        valid_cells = 'cells' in metrics and metrics['cells'] >= grade_cells[group]
        valid_count = 'count' in metrics and metrics['count'] >= grade_counts[group]
        if not (valid_cells or valid_count or amount is not None):
            seen_remainders[scope] += seen_only
            continue
        accounted_grades.add(group)
        accounted_value += uncovered
        typical_item, typical_cell = catalog_rates(catalog, scope, group, item_priors)
        if valid_cells:
            hidden = np.maximum(metrics['cells'] - area, 0)
        elif valid_count and typical_cell:
            hidden = np.maximum(metrics['count'] - count, 0) * typical_item / typical_cell
        else:
            hidden = uncovered / typical_cell if typical_cell else 0
        accounted_cells += np.minimum(free_cells, hidden)
        if group != 'Z':
            if valid_count:
                hidden_items = np.maximum(metrics['count'] - count, 0)
            elif valid_cells and typical_item:
                hidden_items = np.minimum(free_cells, hidden) * typical_cell / typical_item
            else:
                hidden_items = uncovered / typical_item if typical_item else 0
            accounted_non_z_items += np.maximum(0, hidden_items)

    # A hidden item can satisfy both a grade clue and a category clue, so only add one axis's remainder.
    extra = np.zeros(SCENARIOS)
    seen_extra = np.zeros(SCENARIOS)
    for scope, remainder in remainders.items():
        bigger = remainder > extra
        # Remove only the visible correction belonging to the selected remainder.
        seen_extra = np.where(bigger, seen_remainders[scope], seen_extra)
        extra = np.maximum(extra, remainder)
    accounted_value += seen_extra
    priced_extra = np.maximum.reduce(tuple(priced_remainders.values())) if priced_remainders else np.zeros(SCENARIOS)
    # 同一轴的小计互斥。只加明确位于这些小计之外的已定价单件。
    exact_items = tuple(item for item, is_fixed in zip(sampled, fixed) if is_fixed)
    confirmed_scopes = {scope for scope, _, _, _, _, _, amount in groups if amount is not None}
    for scope in confirmed_scopes:
        covered = {group for axis, group, _, _, _, _, amount in groups if axis == scope and amount is not None}
        for item in exact_items:
            group = {'grade': item.grade, 'category': item.category, 'size': str(item.cells)}.get(scope)
            if group is not None and group not in covered:
                confirmed[scope] += item.exact_price
    floor = max(known_item, sum(item.exact_price for item in exact_items), max(confirmed.values(), default=0))
    visible_value = corrected.sum(axis=1)
    modeled = np.maximum(visible_value + extra, floor)
    if not modeled.any():
        return make_empty(BoardValue(len(solid), visible_cells, priced, grades, 0, None, None, category_means=category_means))

    supported = np.maximum(visible_value + priced_extra, floor)
    projected = modeled.copy()
    unseen_z_price = np.zeros(SCENARIOS)
    unseen_z_cells = np.zeros(SCENARIOS)
    unseen_z_count = np.zeros(SCENARIOS, dtype=int)
    unseen_z_cats = np.full((SCENARIOS, max(2, len(Z_COUNT_PRIOR) - 1)), '', dtype=object)
    non_z_missing = np.zeros(SCENARIOS)
    non_z_density = 0.0
    non_z_catalog: tuple[Collectible, ...] = ()
    non_z_counts: tuple[tuple[str, int], ...] = ()
    coverage_weight = min(1.0, visible_cells * 3 / BOARD_CAPACITY)
    if whole_count is not None:
        coverage_weight = max(0.6, coverage_weight)
    # Keep conservative coverage in the bidding simulation and its diagnostics.
    forecast_coverage = 1.0 if item_priors is not None else coverage_weight

    if priced:
        excluded_grades = frozenset(accounted_grades) | absent_grades
        excluded_categories = open_excl_cats
        remaining_catalog = tuple(
            row for row in catalog if row.grade not in excluded_grades
            and row.category not in excluded_categories
            and row.cells <= max_cells
            and (item_ceiling is None or row.price <= item_ceiling)
        )
        non_z_catalog = tuple(row for row in remaining_catalog if row.grade != 'Z')
        non_z_counts = tuple(sorted((grade, cnt) for grade, cnt in grade_counts.items() if grade != 'Z'))
        observed_means = tuple(
            sorted(
                (scope, group, metric, value)
                for (scope, group), metrics in by_group.items()
                if scope in ('grade', 'category') and known_scope_amount(metrics) is None
                and 'count' not in metrics and 'cells' not in metrics
                for metric, value in metrics.items()
                if metric in ('per_item', 'per_cell')
            )
        )
        mean_shrink = min(0.85, 0.55 + 0.30 * min(1.0, visible_cells / BOARD_CAPACITY)) if observed_means else 0.0
        limit_density = 60 <= visible_cells <= 79 or grade_counts.get('Z') == 1
        non_z_density = remaining_density(non_z_catalog, visible_footprint, non_z_counts, observed_means, mean_shrink,
                                          seen_grade_cells=grades, item_priors=item_priors, limit_density=limit_density)
        if 'Z' not in excluded_grades:
            z_catalog = tuple(row for row in remaining_catalog if row.grade == 'Z')
            unseen_z_price, unseen_z_cells, unseen_z_count, unseen_z_cats = sample_unseen_z(
                z_catalog, free_geom, qualities, used_cells, accounted_cells, visible_cells,
                target_items=whole_count, seen_items=len(sampled), target_cells=whole_cells,
                accounted_non_z_items=accounted_non_z_items,
                min_total_z=int(z_confirmed_present), mean_per_item=z_per_item, mean_per_cell=z_per_cell,
                item_priors=item_priors,
            )
            if z_confirmed_present:
                has_z_mask = (seen_z_count + unseen_z_count) > 0
                if np.any((weights * has_z_mask) > 0):
                    weights = np.where(has_z_mask, weights, 0.0)
            if z_per_item or z_per_cell:
                z_total = (corrected * z_mask).sum(axis=1) + unseen_z_price
                for quantity, rate in ((seen_z_count + unseen_z_count, z_per_item),
                                       ((cells * z_mask).sum(axis=1) + unseen_z_cells, z_per_cell)):
                    if rate:
                        target = quantity * rate
                        distance = np.abs(z_total - target) / np.maximum(100_000, target * 0.25)
                        weights *= np.exp(-np.minimum(8.0, distance))
        base_used = np.maximum(used_cells, visible_cells)
        existing = np.maximum(extra - accounted_value, 0)
        if whole_count is not None:
            missing_total_items = max(0, whole_count - len(sampled))
            rem_non_z_items = np.maximum(
                0,
                missing_total_items - unseen_z_count - np.round(accounted_non_z_items).astype(int),
            )
            hard_room = np.maximum(0, capacity_limit - base_used - accounted_cells - unseen_z_cells)
            used_with_acct_z = base_used + accounted_cells + unseen_z_cells
            unseen_non_z_price, non_z_missing = sample_unseen_non_z_items(
                non_z_catalog, visible_footprint, non_z_counts, rem_non_z_items, hard_room,
                target_cells=capacity_limit if whole_cells is not None else None,
                used_plus_accounted_z=used_with_acct_z,
                observed_means=observed_means, shrink=mean_shrink,
                seen_grade_cells=grades, item_priors=item_priors, limit_density=limit_density,
            )
            if float(non_z_missing.sum()) > 0:
                non_z_density = float(unseen_non_z_price.sum() / non_z_missing.sum())
                if item_priors is not None and limit_density and non_z_density > 75_000:
                    unseen_non_z_price *= 75_000 / non_z_density
                    non_z_density = 75_000.0
            projected = modeled + np.maximum(unseen_non_z_price + unseen_z_price - existing, 0) * forecast_coverage
        else:
            rem_for_geom = remaining_catalog or tuple(row for row in catalog if row.cells <= max_cells)
            packable, compactness = empty_cavity_stats(free_geom, rem_for_geom)
            phys_max = min(float(capacity_limit), float(visible_cells + packable))
            min_committed = np.minimum(phys_max, base_used + accounted_cells + unseen_z_cells)
            if whole_cells is not None:
                # 已知整盒总占格时，未见格直接精确收窄到整盒格数上限。
                occupancy_target = np.full(SCENARIOS, float(capacity_limit))
                non_z_missing = np.maximum(
                    occupancy_target - base_used - accounted_cells - unseen_z_cells,
                    0,
                )
            else:
                # 结合盘面空闲格连通块紧致度与已归账最小占格条件化后验总占格，避免单品质占格把其余空间截成 0。
                cov_boost = max(0.0, (visible_cells - 65) / 35.0) * max(0.0, compactness - 0.65) / 0.35
                boost = HIGH_COVERAGE_BOOST if item_priors is not None else 14.0
                prior_lo = min(phys_max, float(OCCUPANCY_PRIOR[0]) + boost * cov_boost)
                lo = np.minimum(phys_max, np.maximum(prior_lo, min_committed))
                power = 1.15
                if item_priors is not None and visible_cells >= 55:
                    power = OCCUPANCY_QUANTILE_POWER + min(0.35, max(0, visible_cells - 76) * 0.035)
                occupancy_target = lo + (phys_max - lo) * (SCENARIO_QUANTILES ** power)
                non_z_missing = np.maximum(occupancy_target - min_committed, 0.0)
            projected = modeled + np.maximum(non_z_missing * non_z_density + unseen_z_price - existing, 0) * forecast_coverage

    plausible = weights >= weights.max() * .01
    premium_range = None
    premium_indices = []
    for index in np.flatnonzero((qualities == 'Z').all(axis=0) & ~fixed):
        if any(amount is not None and mask[:, index].all() for _, _, _, mask, _, _, amount in groups):
            continue
        plausible_prices = prices[plausible, index] if plausible.any() else prices[:, index]
        lower, higher = int(plausible_prices.min()), int(plausible_prices.max())
        if higher <= lower:
            continue
        premium_indices.append(index)
        if premium_range is None or higher - lower > premium_range[3] - premium_range[2]:
            premium_range = sampled[index].row, sampled[index].col, lower, higher

    premium_joint_range = None
    if len(premium_indices) > 1:
        joint_prices = prices[:, premium_indices].sum(axis=1)
        premium_joint_range = int(joint_prices[plausible].min()), int(joint_prices[plausible].max())

    return ScenarioDistribution(
        len(solid), visible_cells, priced, grades, inferred, category_means, None,
        visible_footprint, len(solid), sampled, corrected, prices, qualities, categories, cells, fixed,
        weights, supported, modeled, projected, extra, floor, used_cells,
        frozenset(accounted_grades), absent_grades, closed_categories, complete_categories,
        accounted_cells, accounted_value, unseen_z_price, unseen_z_cells, unseen_z_count, unseen_z_cats,
        non_z_missing, non_z_density, non_z_catalog, non_z_counts, coverage_weight,
        whole, max_cells, max_price, item_ceiling, top_grades, tuple(groups),
        premium_range, premium_joint_range, complete_grades,
    )


RIVAL_SIGNAL_MIN_BID = 5_600_000
def final_bid_tail_limit(
    dist: ScenarioDistribution, weights: np.ndarray, values: np.ndarray, cost: int, balance: int,
    profit_floor: int, max_tail_loss: int, *, coverage_cells: int,
) -> int:
    """计算给定盘面覆盖和情景权重下的终拍尾部风险上限。"""
    single_spread = dist.premium_range[3] - dist.premium_range[2] if dist.premium_range else 0
    joint_spread = dist.premium_joint_range[1] - dist.premium_joint_range[0] if dist.premium_joint_range else 0
    has_large_spread = max(single_spread, joint_spread) >= BID_STEP * 2
    closed_multi_z = (
        has_large_spread and dist.priced and sum(item.grade == 'Z' for item in dist.sampled) >= 2
        and not np.any((dist.unseen_z_count > 0) & (weights > 0))
    )
    effective_cells = coverage_cells
    if closed_multi_z and dist.inferred:
        inferred_headroom = max(0, weighted_percentile(dist.used_cells, weights, 0.50) - coverage_cells)
        effective_cells += 0.60 * inferred_headroom
    sup_pct = 0.25
    if has_large_spread:
        if closed_multi_z:
            sup_pct = 0.15
        else:
            coverage = min(1.0, coverage_cells / max(1, dist.whole.get('cells', BOARD_CAPACITY)))
            sup_pct = max(0.05, sup_pct - 0.10 * coverage)

    supported = np.maximum(float(dist.floor), dist.supported)
    p10_sup = weighted_percentile(supported, weights, 0.10)
    p_sup = weighted_percentile(supported, weights, sup_pct)
    p10_val = weighted_percentile(values, weights, 0.10)
    p50_val = weighted_percentile(values, weights, 0.50)

    eff_p10_sup = p10_sup
    eff_p_sup = p_sup
    low_cov_cells = min(effective_cells, 48) if closed_multi_z else coverage_cells
    if low_cov_cells < 75 and dist.priced:
        # 48–75 格平滑衰减至纯支持集，消除 60 格台阶突降；<=48 格按覆盖率解绑 p10_sup 死锁。
        cov_t = float(np.clip((low_cov_cells - 25) / 22.0, 0.0, 1.0))
        low_cov_factor = 0.65 + (0.88 - 0.65) * cov_t
        decay = 1.0 if low_cov_cells <= 48 else (75 - low_cov_cells) / 27.0
        total_w = float(weights.sum()) or 1.0
        unseen_z_exp = float((dist.unseen_z_price * weights).sum() / total_w)
        proj_p10_target = round(max(0.0, p10_val - 0.5 * unseen_z_exp) * low_cov_factor)
        proj_psup_target = round(max(0.0, p10_val - 0.35 * unseen_z_exp) * low_cov_factor)
        eff_p10_sup = max(eff_p10_sup, p10_sup + round(decay * max(0, proj_p10_target - p10_sup)))
        eff_p_sup = max(eff_p_sup, p_sup + round(decay * max(0, proj_psup_target - p_sup)))
    if not has_large_spread and coverage_cells >= 60 and dist.priced:
        # C1: 无大价差高覆盖确定性箱（>=60 格）温和纳入确定性非 Z 残差，解除纯 p10_sup 过保守压顶；
        # 大价差陷阱箱（如 23:18:20）仍严格锁死在纯支持集。
        xs = (60, 75, 90, 95, 102)
        nz_share = float(np.interp(coverage_cells, xs, (0.70, 0.78, 0.85, 0.85, 0.96)))
        lo_pct = float(np.interp(coverage_cells, xs, (0.10, 0.12, 0.13, 0.13, 0.18)))
        safe_nz = np.maximum(supported, values - dist.unseen_z_price)
        blended = supported + nz_share * (safe_nz - supported)
        b_lo = weighted_percentile(blended, weights, lo_pct)
        eff_p10_sup = max(eff_p10_sup, b_lo)
        eff_p_sup = max(eff_p_sup, b_lo + max(0, p_sup - p10_sup))
    elif closed_multi_z and effective_cells >= 55:
        # Keep seen Z price swings in the lower-tail scenarios. Discount the remaining non-Z value.
        share = float(np.interp(effective_cells, (55, 75, 102), (0.45, 0.60, 0.65)))
        safe_nz = np.maximum(supported, values - dist.unseen_z_price)
        blended = supported + share * (safe_nz - supported)
        eff_p10_sup = max(eff_p10_sup, weighted_percentile(blended, weights, 0.10))
        eff_p_sup = max(eff_p_sup, weighted_percentile(blended, weights, sup_pct))

    return max(
        0,
        min(
            balance,
            eff_p10_sup - cost - profit_floor // 2 + max_tail_loss,
            eff_p_sup - cost - profit_floor + max(0, max_tail_loss),
            p50_val - cost - profit_floor,
        ),
    )


EARLY_RIVAL_SIGNAL_MIN_BID = 3_600_000
RIVAL_SIGNAL_OFFSET = 500_000.0
EARLY_RIVAL_SIGNAL_OFFSET = 200_000.0
RIVAL_SIGNAL_SIGMA = 850_000.0
EARLY_RIVAL_SIGNAL_SIGMA = 1_100_000.0
RIVAL_SIGNAL_MIN_WEIGHT = 0.05
EARLY_RIVAL_SIGNAL_MIN_WEIGHT = 0.20


def rival_bid_likelihood(
    dist: ScenarioDistribution,
    rival_highest: int | None,
    *,
    early_final: bool = False,
    has_large_jump: bool = False,
) -> np.ndarray | None:
    """结合终拍阶段与对手激进跳价特征，分级下调明显低于对手出价的情景权重。"""
    if rival_highest is None or dist.whole_value is not None:
        return None
    if early_final and (has_large_jump or dist.cells < 65):
        if rival_highest >= EARLY_RIVAL_SIGNAL_MIN_BID:
            offset = EARLY_RIVAL_SIGNAL_OFFSET if has_large_jump else 350_000.0
            shortfall = np.maximum(0.0, (rival_highest - offset) - dist.projected)
            return np.maximum(
                EARLY_RIVAL_SIGNAL_MIN_WEIGHT,
                np.exp(-0.5 * (shortfall / EARLY_RIVAL_SIGNAL_SIGMA) ** 2),
            )
        return None
    if rival_highest < RIVAL_SIGNAL_MIN_BID:
        return None
    shortfall = np.maximum(0.0, (rival_highest - RIVAL_SIGNAL_OFFSET) - dist.projected)
    return np.maximum(RIVAL_SIGNAL_MIN_WEIGHT, np.exp(-0.5 * (shortfall / RIVAL_SIGNAL_SIGMA) ** 2))


def summarize_scenario_distribution(
    dist: ScenarioDistribution | None, rival_highest: int | None = None,
    *, early_final: bool = False, has_large_jump: bool = False,
) -> dict[str, int | float] | None:
    """提炼终拍情景分布的量化摘要，供对局记录保存与离线利润回测使用。"""
    if dist is None:
        return None
    if dist.whole_value is not None:
        total = dist.whole_value.prediction or dist.whole_value.low
        return {'p10': total, 'p25': total, 'p50': total, 'p80': total, 'p90': total,
                'mean': total, 'std': 0, 'unseen_z_prob': 0.0, 'unseen_z_mean': 0}
    weights = dist.weights
    if (likelihood := rival_bid_likelihood(dist, rival_highest, early_final=early_final,
                                           has_large_jump=has_large_jump)) is not None:
        candidate = weights * likelihood
        if float(candidate.sum()) > 0:
            weights = candidate
    total_w = float(weights.sum()) or 1.0
    probs = weights / total_w
    mean_v = float(np.sum(dist.projected * probs))
    std_v = float(np.sqrt(np.sum(((dist.projected - mean_v) ** 2) * probs)))
    return {
        'p10': weighted_percentile(dist.projected, weights, 0.10),
        'p25': weighted_percentile(dist.projected, weights, 0.25),
        'p50': weighted_percentile(dist.projected, weights, 0.50),
        'p80': weighted_percentile(dist.projected, weights, 0.80),
        'p90': weighted_percentile(dist.projected, weights, 0.90),
        'mean': round(mean_v),
        'std': round(std_v),
        'unseen_z_prob': round(float(np.sum((dist.unseen_z_count > 0) * probs)), 4),
        'unseen_z_mean': round(float(np.sum(dist.unseen_z_price * probs))),
        'non_z_density': round(float(dist.non_z_density)),
    }


def rival_display_estimate(
    dist: ScenarioDistribution, board: BoardValue, base: int, rival_highest: int,
    *, early_final: bool = False, has_large_jump: bool = False, display_floor: int = 0,
) -> tuple[int, int] | None:
    """Fuse an observed rival quote into the display estimate and its upper bound."""
    if base <= 0 or rival_highest <= base * .72 or board.prediction is None:
        return None
    likelihood = rival_bid_likelihood(dist, rival_highest, early_final=early_final, has_large_jump=has_large_jump)
    if likelihood is None:
        return None
    posterior = summarize_distribution(dist, extra_weights=likelihood)
    shift = max(0, (posterior.prediction or 0) - board.prediction)
    strength = min(1.0, max(0.0, (rival_highest / base - .85) / .05))
    implied = max(0, rival_highest / .82 - base) * (.50 + .20 * strength)
    # A quote confirms some upside. On uncertain boards keep a single quote
    # from replacing a large fraction of the estimate.
    lift_limit = base * (.04 + .03 * strength) * min(1.0, dist.cells / 85)
    # The posterior upper bound carries the same positive R2 shift as the baseline.
    upper = max(base, display_floor, (posterior.upper or 0) + max(0, base - board.prediction))
    prediction = max(display_floor, min(upper, base + round(min(lift_limit, max(shift, implied)))))
    return (prediction, upper) if prediction > base else None


def summarize_distribution(
    dist: ScenarioDistribution, extra_weights: np.ndarray | None = None, *,
    bid_percentile: float = .25, spread_discount: float = .10,
    rival_highest: int | None = None, low_cov_p10_factor: float = 0.65,
    early_final: bool = False, has_large_jump: bool = False,
) -> BoardValue:
    """根据给定情景权重与对手出价信号汇总 BoardValue。"""
    if dist.whole_value is not None:
        return dist.whole_value
    weights = dist.weights if extra_weights is None else dist.weights * extra_weights
    if (likelihood := rival_bid_likelihood(dist, rival_highest, early_final=early_final,
                                           has_large_jump=has_large_jump)) is not None:
        weights = weights * likelihood
    if float(weights.sum()) <= 0:
        weights = dist.weights
    low = max(dist.floor, weighted_percentile(dist.supported, weights, 0.10))
    forecast_weights = weights
    active_bid_pct = bid_percentile
    single_spread = dist.premium_range[3] - dist.premium_range[2] if dist.premium_range else 0
    joint_spread = dist.premium_joint_range[1] - dist.premium_joint_range[0] if dist.premium_joint_range else 0
    has_large_spread = max(single_spread, joint_spread) >= BID_STEP * 2
    if has_large_spread:
        # 盘面越完整，越能判断高价分支是否是整盒偏差的主要来源。
        # 两档都进入情景区间。高价分支未确认时，预测更重视相对误差，报价取更低分位。
        coverage = min(1.0, dist.cells / max(1, dist.whole.get('cells', BOARD_CAPACITY)))
        scale = max(1, weighted_percentile(dist.projected, weights, .50))
        forecast_weights = weights / (np.maximum(dist.projected, 1) / scale) ** (2 * coverage)
        active_bid_pct = max(0.05, active_bid_pct - spread_discount * coverage)
    raw_bid_value = max(low, weighted_percentile(dist.supported, weights, active_bid_pct))
    supported_prediction = max(raw_bid_value, weighted_percentile(dist.supported, weights, 0.50))
    bid_value = raw_bid_value
    if dist.cells < 75 and dist.priced and low_cov_p10_factor > 0:
        # 45–75 格间按剩余占比线性平滑衰减，消除跨 60 格时的报价断崖。
        decay = 1.0 if dist.cells <= 45 else (75 - dist.cells) / 30.0
        p10_proj = weighted_percentile(dist.projected, weights, 0.10)
        total_w = float(weights.sum()) or 1.0
        unseen_z_exp = float((dist.unseen_z_price * weights).sum() / total_w)
        safe_unseen_bid = round(max(0.0, p10_proj - 0.5 * unseen_z_exp) * low_cov_p10_factor)
        bid_value = max(bid_value, raw_bid_value + round(decay * max(0, safe_unseen_bid - raw_bid_value)))
    if not has_large_spread and dist.cells >= 60 and dist.priced and low_cov_p10_factor > 0:
        # 保留 1.2.7 严格支撑集口徑以兼容 Limits.cap，高覆盖利润解锁由 simulator.ev_optimal_bid_cap 承担。
        pass
    prediction = max(bid_value, weighted_percentile(dist.projected, forecast_weights, 0.50))
    upper = max(prediction, weighted_percentile(dist.projected, weights, 0.80))
    # 这是各情景的未见格补估中位数；不能直接当作两个预测中位数之差。
    unseen_cell_value_median = weighted_percentile(dist.projected - dist.modeled, forecast_weights, 0.50)
    return BoardValue(
        dist.items, dist.cells, dist.priced, dist.grade_cells, low, prediction, None, bid_value, upper,
        dist.inferred, supported_prediction, dist.category_means, dist.premium_range,
        unseen_cell_value_median, dist.premium_joint_range,
    )


def estimate_board(board: tuple['BoardItem', ...], facts: tuple[Fact, ...],
                   catalog: tuple[Collectible, ...], *, rival_highest: int | None = None) -> BoardValue:
    return summarize_distribution(simulate_board_scenarios(board, facts, catalog), rival_highest=rival_highest)
