import json
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .facts import Fact
from .strategy import BID_STEP, BOARD_CAPACITY

if TYPE_CHECKING:
    from .board import BoardItem


GRADE_WEIGHTS: dict[str, float] = {'C': 6, 'B': 5, 'A': 4, 'S': 2, 'Z': 1}
GRADE_ORDER = tuple(GRADE_WEIGHTS)
# 12 局富豪场完整结算的轮廓统计。保留三分之一原先的先验，避免小样本排除可能品质。
ARCHIVED_GRADE_COUNTS = {'C': 73, 'B': 35, 'A': 97, 'S': 114, 'Z': 12}
UNKNOWN_GRADE_WEIGHTS = {
    grade: GRADE_WEIGHTS[grade] / 3 + count * sum(GRADE_WEIGHTS.values()) * 2 / (3 * sum(ARCHIVED_GRADE_COUNTS.values()))
    for grade, count in ARCHIVED_GRADE_COUNTS.items()
}
SCENARIOS = 384
BOARD_ROWS = 10
BOARD_COLUMNS = 12
SCENARIO_QUANTILES = (np.arange(SCENARIOS) + .5) / SCENARIOS
# Five archived complete reveals used 94–115 cells. Leave room for leaner blind boxes.
OCCUPANCY_PRIOR = np.linspace(80, BOARD_CAPACITY, SCENARIOS)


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
                  ) -> tuple[tuple[Collectible, float], ...]:
    grouped: dict[str, list[Collectible]] = defaultdict(list)
    for row in rows:
        grouped[row.grade].append(row)
    total = sum(grade_weights[grade] for grade in grouped)
    return tuple((row, grade_weights[grade] / total / len(items))
                 for grade, items in grouped.items() for row in items)


def possible_highest_grades(board: tuple['BoardItem', ...], facts: tuple[Fact, ...]) -> tuple[str, ...]:
    known = {item.grade for item in board if item.grade in GRADE_ORDER}
    absent = set()
    for fact in facts:
        if fact.scope == 'grade' and fact.group in GRADE_ORDER and fact.metric in ('count', 'cells', 'total'):
            if fact.value > 0:
                known.add(fact.group)
            else:
                absent.add(fact.group)
    floor = max((GRADE_ORDER.index(grade) for grade in known), default=0)
    return tuple(grade for grade in GRADE_ORDER[floor:] if grade not in absent or grade in known)


def highest_outline_candidates(item: 'BoardItem', grades: tuple[str, ...],
                               catalog: tuple[Collectible, ...]) -> tuple[Collectible, ...]:
    shape = (item.width, item.height)
    rows = tuple(row for row in catalog if row.grade in grades and (item.grade is None or row.grade == item.grade)
                 and (item.category is None or row.category == item.category) and row.cells == item.cells)
    exact = tuple(row for row in rows if (row.width, row.height) == shape)
    return exact or tuple(row for row in rows if (row.width, row.height) == shape[::-1])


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


def outline_candidates(item: 'BoardItem', catalog: tuple[Collectible, ...], occupied: set[tuple[int, int]],
                       ) -> tuple[Collectible, ...]:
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
                 if (item.grade is None or row.grade == item.grade)
                 and (item.category is None or row.category == item.category)
                 and (fits(row.width, row.height) or fits(row.height, row.width)))


def price_scenarios(
    board: tuple['BoardItem', ...], catalog: tuple[Collectible, ...], top_grades: tuple[str, ...],
    complete_categories: frozenset[str], absent_grades: frozenset[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, tuple['BoardItem', ...]]:
    occupied = {cell for item in board for cell in item.visible_cells}
    priced = 0
    inferred = 0
    columns = []
    fixed = []
    linked = []
    sampled = []
    for item in board:
        exact = item.exact_price is not None and item.cells is not None and item.grade is not None
        highest = highest_outline_candidates(item, top_grades, catalog) if item.highest_quality and not exact else ()
        rows = ((Collectible(item.grade, item.category or '', item.width, item.height, item.cells, item.exact_price),)
                if exact else highest or outline_candidates(item, catalog, occupied))
        if not rows:
            continue
        if item.grade is None:
            compatible = tuple(row for row in rows if row.grade not in absent_grades
                               and (item.category is not None or row.category not in complete_categories))
            # 图鉴或识别有缺项时保留原候选，不能漏算这个轮廓。
            rows = compatible or rows
        priced += item.cells is not None
        inferred += item.cells is None
        fixed.append(exact)
        linked.append(bool(highest))
        sampled.append(item)
        grade_weights = UNKNOWN_GRADE_WEIGHTS if item.grade is None and not highest else GRADE_WEIGHTS
        variants, chances = zip(*weighted_rows(rows, grade_weights))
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
    return (price.astype(float), grade, category, cells, np.asarray(fixed, dtype=bool),
            np.asarray(linked, dtype=bool), priced, inferred, tuple(sampled))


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


def complete_scope_dimensions(board: tuple['BoardItem', ...], scope: str, group: str,
                              metrics: dict[str, int]) -> dict[str, int]:
    """已确认的件数或格数和盘面吻合时，用完整轮廓核实另一项。"""
    if not metrics.keys() & {'count', 'cells'}:
        return {}
    if scope == 'grade':
        items = tuple(item for item in board if item.grade == group)
    elif scope == 'category':
        items = tuple(item for item in board if item.category == group)
    elif scope == 'size':
        items = tuple(item for item in board if item.cells is None or item.cells == int(group))
    else:
        items = board
    if any(not item.outline_confirmed or item.cells is None for item in items):
        return {}
    count, cells = len(items), sum(item.cells for item in items)
    if any(metrics[key] != value for key, value in (('count', count), ('cells', cells)) if key in metrics):
        return {}
    return {'count': count, 'cells': cells}


@lru_cache(maxsize=128)
def catalog_rates(catalog: tuple[Collectible, ...], scope: str, group: str) -> tuple[float, float]:
    cohort = tuple(row for row in catalog if matches(row, scope, group))
    weights = weighted_rows(cohort)
    expected_price = sum(row.price * weight for row, weight in weights)
    expected_cells = sum(row.cells * weight for row, weight in weights)
    return expected_price, expected_price / expected_cells if expected_cells else 0


@lru_cache(maxsize=128)
def catalog_median_rates(catalog: tuple[Collectible, ...], scope: str, group: str) -> tuple[int, int]:
    cohort = tuple(row for row in catalog if matches(row, scope, group))
    samples = weighted_rows(cohort)
    if not samples:
        return 0, 0
    weights = np.array([weight for _, weight in samples])
    prices = np.array([row.price for row, _ in samples])
    densities = np.array([row.price / row.cells for row, _ in samples])
    return weighted_percentile(prices, weights, .5), weighted_percentile(densities, weights, .5)


@lru_cache(maxsize=128)
def remaining_density(catalog: tuple[Collectible, ...], occupied: frozenset[tuple[int, int]],
                      grade_counts: tuple[tuple[str, int], ...]) -> float:
    """只在尚能放下该轮廓的位置上补值，用已确认品质温和修正剩余格的先验。"""
    free = np.ones((BOARD_ROWS, BOARD_COLUMNS), dtype=bool)
    for cell in occupied:
        free[cell] = False

    @lru_cache(maxsize=None)
    def placements(width: int, height: int) -> int:
        if width > BOARD_COLUMNS or height > BOARD_ROWS:
            return 0
        footprints = np.lib.stride_tricks.sliding_window_view(free, (height, width))
        return int(footprints.all(axis=(2, 3)).sum())

    feasible = tuple(row for row in catalog if placements(row.width, row.height) or placements(row.height, row.width))
    counts = dict(grade_counts)
    observed = sum(counts.values())
    prior_count = sum(GRADE_WEIGHTS.values())
    value = area = 0.0
    for row, weight in weighted_rows(feasible):
        if observed:
            weight *= (2 + counts.get(row.grade, 0) * prior_count / (observed * GRADE_WEIGHTS[row.grade])) / 3
        weight *= (placements(row.width, row.height) + placements(row.height, row.width)) / 2
        value += row.price * weight
        area += row.cells * weight
    return value / area if area else 0.0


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
    # 标签没读到时，以品质和面积的图鉴候选判断是否仍可能属于该品类。
    possible = tuple({row.category for row in catalog if row.cells == item.cells
                      and (item.grade is None or item.grade == row.grade)
                      and (item.grade is not None or row.category not in complete_categories)} for item in unknown)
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


def estimate_board(board: tuple['BoardItem', ...], facts: tuple[Fact, ...],
                   catalog: tuple[Collectible, ...]) -> BoardValue:
    by_group: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    known_item = 0
    for fact in facts:
        if fact.metric == 'known_item':
            known_item = max(known_item, fact.value)
        elif fact.metric != 'complete':
            by_group[fact.scope, fact.group][fact.metric] = fact.value
    for (scope, group), metrics in by_group.items():
        if (('per_cell' in metrics and 'cells' not in metrics) or ('per_item' in metrics and 'count' not in metrics)):
            metrics.update(complete_scope_dimensions(board, scope, group, metrics))
    complete_categories = frozenset(fact.group for fact in facts if fact.scope == 'category' and fact.metric == 'complete'
                                    and any(item.category == fact.group for item in board)
                                    and all(item.grade is not None and item.outline_confirmed
                                            for item in board if item.category == fact.group))
    category_means = completed_category_means(board, facts, catalog, complete_categories)
    closed_categories = {line.category for line in category_means if line.subtotal_confirmed}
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
    for item in solid:
        if item.grade:
            grade_cells[item.grade] += item.cells
            grade_counts[item.grade] += 1
    grades = tuple(sorted(grade_cells.items()))
    whole = by_group.get(('all', ''), {})
    top_grades = possible_highest_grades(board, facts)
    absent_grades = frozenset(fact.group for fact in facts if fact.scope == 'grade' and fact.value == 0
                              and fact.metric in ('count', 'cells', 'total')
                              and not any(item.grade == fact.group for item in board))
    prices, qualities, categories, cells, fixed, linked, priced, inferred, sampled = price_scenarios(
        board, catalog, top_grades, complete_categories, absent_grades,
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
        return BoardValue(len(solid), visible_cells, priced, grades, low, amount, exact, low,
                          amount + rounding, inferred, category_means=category_means)

    groups = []
    penalties = np.zeros(SCENARIOS)
    if linked.any():
        ranks = np.select([qualities == grade for grade in GRADE_ORDER], range(len(GRADE_ORDER)))
        penalties += (ranks[:, linked] < ranks.max(axis=1)[:, None]).sum(axis=1) * 4
    used_cells = cells.sum(axis=1)
    penalties += np.maximum(used_cells - BOARD_CAPACITY, 0) / 2
    z_metrics = by_group.get(('grade', 'Z'), {})
    if not (z_metrics.keys() & {'count', 'cells', 'total'}):
        # 结算样本每局 0–2 件 Z。未揭示的额外 Z 可以出现，但置信度随件数降低。
        likely_z = max(2, sum(item.grade == 'Z' or (item.highest_quality and top_grades == ('Z',)) for item in sampled))
        penalties += np.maximum((qualities == 'Z').sum(axis=1) - likely_z, 0) * log(2)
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
    free_cells = np.maximum(0, BOARD_CAPACITY - np.maximum(used_cells, visible_cells))
    accounted_grades: set[str] = set()
    accounted_cells = np.zeros(SCENARIOS)
    accounted_value = np.zeros(SCENARIOS)
    for scope, group, metrics, mask, count, area, amount in groups:
        subtotal = (corrected * mask).sum(axis=1)
        if amount is not None:
            confirmed[scope] += amount
            uncovered = np.maximum(amount - subtotal, 0)
            backed = uncovered
        else:
            counted = np.minimum(free_cells, np.maximum(metrics.get('count', 0) - count, 0))
            occupied = np.minimum(free_cells, np.maximum(metrics.get('cells', 0) - area, 0))
            priced_extra = np.maximum(counted * metrics.get('per_item', 0), occupied * metrics.get('per_cell', 0))
            mean_evidence = np.maximum(count * metrics.get('per_item', 0), area * metrics.get('per_cell', 0))
            backed = np.maximum(priced_extra, mean_evidence - subtotal)
            uncovered = backed
            if scope == 'category' and group in visible_means:
                line = visible_means[group]
                observed_mean = max(0, line.average - 1) * line.visible_count
                backed = np.maximum(priced_extra, np.maximum(observed_mean, area * metrics.get('per_cell', 0)) - subtotal)
                uncovered = np.maximum(uncovered, backed)
            if 'count' in metrics or 'cells' in metrics:
                typical_item, typical_cell = catalog_median_rates(catalog, scope, group)
                extra = np.maximum(counted * metrics.get('per_item', typical_item),
                                   occupied * metrics.get('per_cell', typical_cell))
                uncovered = np.maximum(uncovered, extra)
        remainders[scope] += uncovered
        priced_remainders[scope] += backed
        if scope != 'grade':
            continue
        valid_cells = 'cells' in metrics and metrics['cells'] >= grade_cells[group]
        valid_count = 'count' in metrics and metrics['count'] >= grade_counts[group]
        if not (valid_cells or valid_count or amount is not None):
            continue
        accounted_grades.add(group)
        accounted_value += uncovered
        typical_item, typical_cell = catalog_rates(catalog, scope, group)
        if valid_cells:
            hidden = np.maximum(metrics['cells'] - area, 0)
        elif valid_count and typical_cell:
            hidden = np.maximum(metrics['count'] - count, 0) * typical_item / typical_cell
        else:
            hidden = uncovered / typical_cell if typical_cell else 0
        accounted_cells += np.minimum(free_cells, hidden)

    # A hidden item can satisfy both a grade clue and a category clue, so only add one axis's remainder.
    extra = np.maximum.reduce(tuple(remainders.values())) if remainders else np.zeros(SCENARIOS)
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
        return BoardValue(len(solid), visible_cells, priced, grades, 0, None, None, category_means=category_means)

    # 件数或格数能支持预测；只有读到价格依据时，未见藏品才增厚自动报价。
    supported = np.maximum(visible_value + priced_extra, floor)
    low = max(floor, weighted_percentile(supported, weights, 0.10))
    projected = modeled
    if priced and not ('count' in whole or 'cells' in whole):
        excluded_grades = accounted_grades | absent_grades
        excluded_categories = closed_categories | complete_categories
        remaining_catalog = tuple(row for row in catalog if row.grade not in excluded_grades
                                  and row.category not in excluded_categories)
        density = remaining_density(remaining_catalog, visible_footprint, tuple(sorted(grade_counts.items())))
        # 已由品质线索估算过的藏品，不能再补进未知格的预测。
        missing = np.maximum(OCCUPANCY_PRIOR - np.maximum(used_cells, visible_cells) - accounted_cells, 0)
        existing = np.maximum(extra - accounted_value, 0)
        coverage_weight = min(1, visible_cells * 3 / BOARD_CAPACITY)
        projected = modeled + np.maximum(missing * density - existing, 0) * coverage_weight
    premium_range = None
    premium_indices = []
    for index in np.flatnonzero((qualities == 'Z').all(axis=0) & ~fixed):
        if any(amount is not None and mask[:, index].all() for _, _, _, mask, _, _, amount in groups):
            continue
        lower, higher = int(prices[:, index].min()), int(prices[:, index].max())
        if higher <= lower:
            continue
        premium_indices.append(index)
        if premium_range is None or higher - lower > premium_range[3] - premium_range[2]:
            premium_range = sampled[index].row, sampled[index].col, lower, higher

    forecast_weights = weights
    bid_percentile = .25
    premium_joint_range = None
    if len(premium_indices) > 1:
        # 使用同一情景的合计，排除权重不足最可信情景百分之一的极端组合。
        joint_prices = prices[:, premium_indices].sum(axis=1)
        plausible = weights >= weights.max() * .01
        premium_joint_range = int(joint_prices[plausible].min()), int(joint_prices[plausible].max())
    single_spread = premium_range[3] - premium_range[2] if premium_range else 0
    joint_spread = premium_joint_range[1] - premium_joint_range[0] if premium_joint_range else 0
    if max(single_spread, joint_spread) >= BID_STEP * 2:
        # 盘面越完整，越能判断高价分支是否是整盒偏差的主要来源。
        # 两档都进入情景区间。高价分支未确认时，预测更重视相对误差，报价取更低分位。
        coverage = min(1.0, visible_cells / max(1, whole.get('cells', BOARD_CAPACITY)))
        scale = max(1, weighted_percentile(projected, weights, .50))
        forecast_weights = weights / (np.maximum(projected, 1) / scale) ** (2 * coverage)
        bid_percentile -= .10 * coverage
    bid_value = max(low, weighted_percentile(supported, weights, bid_percentile))
    supported_prediction = max(bid_value, weighted_percentile(supported, weights, 0.50))
    prediction = max(bid_value, weighted_percentile(projected, forecast_weights, 0.50))
    upper = max(prediction, weighted_percentile(projected, weights, 0.80))
    # 这是各情景的未见格补估中位数；不能直接当作两个预测中位数之差。
    unseen_cell_value_median = weighted_percentile(projected - modeled, forecast_weights, 0.50)
    return BoardValue(len(solid), visible_cells, priced, grades, low, prediction, None, bid_value, upper, inferred,
                      supported_prediction, category_means, premium_range, unseen_cell_value_median, premium_joint_range)
