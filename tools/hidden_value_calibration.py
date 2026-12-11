"""Offline component calibration for fixed terminal board snapshots."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.item_priors import ItemKey
from auction_tycoon.valuation import (
    BOARD_CAPACITY, BOARD_COLUMNS, BOARD_ROWS, GRADE_ORDER, Collectible, ScenarioDistribution,
    count_placements, empty_board_mask, empty_cavity_stats,
)

FEATURE_NAMES = (
    'open_area', 'z_cavity_area', 'z_shape_fraction', 'non_z_cavity_area', 'non_z_compactness',
    'seen_z_count', 'seen_s_fraction', 'seen_grade_fraction', 'has_total_cells', 'remaining_cells',
    'has_total_count', 'remaining_count', 'remaining_z_count',
)


@dataclass(frozen=True)
class HiddenItem:
    grade: str
    category: str | None
    price: int
    ambiguous: bool


@dataclass(frozen=True)
class HiddenTargets:
    items: tuple[HiddenItem, ...]

    @property
    def z_present(self) -> bool | None:
        if any(item.grade == 'Z' and not item.ambiguous for item in self.items):
            return True
        return None if any(item.ambiguous for item in self.items) else False

    @property
    def z_value(self) -> int | None:
        if any(item.ambiguous for item in self.items):
            return None
        return sum(item.price for item in self.items if item.grade == 'Z')

    @property
    def non_z_value(self) -> int | None:
        if any(item.ambiguous for item in self.items):
            return None
        return sum(item.price for item in self.items if item.grade != 'Z')


def hidden_targets(
    visible_footprint: frozenset[tuple[int, int]], settlement: dict, match: dict, *,
    board: tuple[BoardItem, ...] = (),
    reviewed: dict[tuple[int, int], ItemKey | None] | None = None,
) -> tuple[HiddenTargets | None, str | None]:
    """Trust reconciled settlement geometry, and classify an item as exposed on any overlap."""
    actual = settlement.get('blind_box_value')
    recorded = match.get('settlement') or {}
    items = settlement.get('items')
    if (type(actual) is not int or actual <= 0 or recorded.get('blind_box_value') != actual
            or settlement.get('reconciled') is not True or type(settlement.get('residual')) is not int
            or settlement['residual'] != 0 or not isinstance(items, (tuple, list)) or not items):
        return None, 'unverified_settlement'

    occupied = set()
    footprints = []
    hidden = []
    grades = Counter()
    item_sum = 0
    for row in items:
        if not isinstance(row, dict):
            return None, 'invalid_settlement_item'
        top, left, width, height = (row.get(key) for key in ('row', 'col', 'width', 'height'))
        if (any(type(value) is not int for value in (top, left, width, height))
                or not (0 <= top < top + height <= BOARD_ROWS and 0 <= left < left + width <= BOARD_COLUMNS)):
            return None, 'invalid_settlement_footprint'
        price, grade, category = row.get('price'), row.get('grade'), row.get('category')
        if type(price) is not int or price <= 0 or grade not in GRADE_ORDER:
            return None, 'invalid_settlement_item'
        footprint = {(r, c) for r in range(top, top + height) for c in range(left, left + width)}
        if occupied & footprint:
            return None, 'overlapping_settlement_footprints'
        occupied.update(footprint)
        footprints.append(footprint)
        grades[grade] += 1
        item_sum += price
        if footprint.isdisjoint(visible_footprint):
            ambiguous = row.get('ambiguous') is not False
            if reviewed is not None and (top, left) in reviewed:
                label = reviewed[top, left]
                if label is not None and label[2:4] == (width, height):
                    grade, category, _, _, price = label
                    ambiguous = False
                else:
                    ambiguous = True
            hidden.append(HiddenItem(grade, category if isinstance(category, str) and category else None,
                                     price, ambiguous))
    if item_sum != actual:
        return None, 'unreconciled_item_sum'
    if ('total_cells' in settlement and settlement['total_cells'] != len(occupied)
            or 'grade_counts' in settlement and settlement['grade_counts'] != dict(grades)
            or 'z_count' in settlement and settlement['z_count'] != grades['Z']):
        return None, 'inconsistent_settlement_totals'
    if not visible_footprint or not visible_footprint <= occupied:
        return None, 'unverified_snapshot_footprint'
    for item in board:
        cells = set(item.visible_cells)
        if item.outline_confirmed and (not cells or not any(cells <= footprint for footprint in footprints)):
            return None, 'conflicting_snapshot_outline'
    return HiddenTargets(tuple(hidden)), None


@dataclass(frozen=True)
class ComponentFeatures:
    design: tuple[float, ...]
    weights: np.ndarray
    z_prices: np.ndarray
    z_price_ceiling: np.ndarray
    non_z_prices: np.ndarray
    non_z_price_ceiling: np.ndarray
    unresolved_non_z: np.ndarray
    excluded_categories: frozenset[str]
    accounted_grades: frozenset[str]
    forecast_coverage: float
    calibratable: bool
    z_probability: float
    z_conditional_mean: float
    non_z_mean: float


def component_features(
    dist: ScenarioDistribution, board: tuple[BoardItem, ...], facts: tuple[Fact, ...],
    catalog: tuple[Collectible, ...], *, forecast_coverage: float = 1.0,
) -> ComponentFeatures:
    """Derive all model inputs from the prediction-time board, facts and scenarios."""
    if not 0 <= forecast_coverage <= 1:
        raise ValueError('forecast coverage must lie in [0, 1]')
    weights = dist.weights / float(dist.weights.sum())
    free = empty_board_mask(dist.visible_footprint)
    covered_categories = dist.complete_categories | dist.closed_categories | frozenset(
        fact.group for fact in facts if fact.scope == 'category' and fact.metric == 'attrs_revealed'
        and fact.value > 0 and any(item.category == fact.group for item in board)
    )
    z_catalog = tuple(item for item in catalog if item.grade == 'Z' and item.cells <= dist.max_cells
                      and (dist.item_ceiling is None or item.price <= dist.item_ceiling)
                      and item.category not in covered_categories)
    shapes = {(item.width, item.height) for item in z_catalog} | {(item.height, item.width) for item in z_catalog}
    placements = {shape: count_placements(free, *shape) for shape in shapes}
    fitting_z = tuple(item for item in z_catalog if placements[item.width, item.height]
                      or placements[item.height, item.width])
    z_area, _ = empty_cavity_stats(free, fitting_z)
    non_z_area, non_z_compactness = empty_cavity_stats(free, dist.non_z_catalog)
    grade_counts = Counter(item.grade for item in board if item.grade in GRADE_ORDER)
    open_cells = int(free.sum())
    cell_limit = dist.whole.get('cells', BOARD_CAPACITY)
    count_limit = dist.whole.get('count')
    z_count = max((f.value for f in facts if f.scope == 'grade' and f.group == 'Z' and f.metric == 'count'),
                  default=-1)
    design = (
        open_cells / BOARD_CAPACITY,
        z_area / BOARD_CAPACITY,
        sum(count > 0 for count in placements.values()) / max(1, len(placements)),
        non_z_area / BOARD_CAPACITY,
        non_z_compactness,
        min(3, grade_counts['Z']) / 3.0,
        grade_counts['S'] / max(1, len(board)),
        sum(grade_counts.values()) / max(1, len(board)),
        float('cells' in dist.whole),
        max(0, min(open_cells, cell_limit - dist.cells)) / BOARD_CAPACITY,
        float(count_limit is not None),
        min(1.0, max(0, count_limit - len(dist.sampled)) / 20.0) if count_limit is not None else 0.0,
        min(3, max(0, z_count - grade_counts['Z'])) / 3.0,
    )
    existing = np.maximum(0, dist.extra - dist.accounted_value)
    non_z_prices = dist.non_z_missing * dist.non_z_density
    unresolved_non_z = np.zeros(len(weights), dtype=bool)
    if count_limit is not None and forecast_coverage > 0:
        # The count-constrained simulator retains realized non-Z cells and folds their exact prices into projected.
        # The max at zero loses the price only where an overlapping clue remainder absorbed all projected value.
        projected_hidden = (dist.projected - dist.modeled) / forecast_coverage
        unresolved_non_z = (projected_hidden <= 0) & (existing > dist.unseen_z_price) & (dist.non_z_missing > 0)
        limit = np.maximum(0, existing - dist.unseen_z_price)
        recovered = np.where(dist.non_z_missing > 0,
                             np.maximum(0, projected_hidden + existing - dist.unseen_z_price), 0.0)
        non_z_prices = np.where(unresolved_non_z, np.minimum(non_z_prices, limit), recovered)
    z_price_ceiling = dist.unseen_z_count * max((item.price for item in fitting_z), default=0)
    min_non_z_cells = min((item.cells for item in dist.non_z_catalog), default=1)
    non_z_item_cap = np.floor(dist.non_z_missing / min_non_z_cells)
    if count_limit is not None:
        non_z_item_cap = np.minimum(non_z_item_cap, np.maximum(0, count_limit - len(dist.sampled) - dist.unseen_z_count))
    non_z_price_ceiling = non_z_item_cap * max((item.price for item in dist.non_z_catalog), default=0)
    z_present = dist.unseen_z_count > 0
    with_z = float(np.sum(weights[z_present]))
    without_z = float(np.sum(weights[~z_present]))
    probability = with_z / (with_z + without_z)
    conditional = float(np.dot(weights, dist.unseen_z_price) / probability) if probability else 0.0
    calibratable = dist.whole_value is None and bool(dist.modeled.any()) and forecast_coverage > 0
    return ComponentFeatures(
        design, weights, dist.unseen_z_price, z_price_ceiling, non_z_prices, non_z_price_ceiling, unresolved_non_z,
        covered_categories, dist.accounted_grades, forecast_coverage, calibratable, probability, conditional,
        float(np.dot(weights, non_z_prices)),
    )


def component_targets(features: ComponentFeatures, targets: HiddenTargets) -> tuple[bool | None, int | None, int | None]:
    """Return independently scored targets for the scenario branches affected by the experiment."""
    unaccounted = HiddenTargets(tuple(item for item in targets.items if item.ambiguous
                                     or (item.grade not in features.accounted_grades
                                         and item.category not in features.excluded_categories)))
    non_z = unaccounted.non_z_value
    if features.excluded_categories and any(not item.category and item.grade != 'Z' for item in unaccounted.items):
        non_z = None
    z_present, z_value = unaccounted.z_present, unaccounted.z_value
    if 'Z' in features.accounted_grades:
        z_present = z_value = None
    elif features.excluded_categories and any(item.grade == 'Z' and not item.category for item in unaccounted.items):
        z_present = z_value = None
    if features.unresolved_non_z.any():
        non_z = None
    return z_present, z_value, non_z


@dataclass(frozen=True)
class ComponentExample:
    features: ComponentFeatures
    targets: HiddenTargets
    match_id: str


@dataclass(frozen=True)
class HiddenComponentModel:
    z_probability: np.ndarray
    z_value: np.ndarray
    non_z: np.ndarray
    training_counts: dict[str, int]


def _design(features: ComponentFeatures) -> np.ndarray:
    return np.asarray((1.0, *features.design))


def _sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def _fit_component(rows, predictors: int, *, logistic: bool = False) -> np.ndarray:
    matches = Counter(row[2] for row in rows)
    if len(matches) < 8 or (logistic and any(len({row[2] for row in rows if row[1] == outcome}) < 3
                                             for outcome in (0, 1))):
        return np.zeros(predictors)
    x = np.array([row[0] for row in rows])
    y = np.array([row[1] for row in rows])
    weights = np.array([1 / matches[row[2]] for row in rows])
    regularization = np.diag([5.0, *([8.0] * (predictors - 1))])
    if not logistic:
        return np.linalg.solve((x.T * weights) @ x + regularization, (x.T * weights) @ y)
    p = np.clip(np.array([row[3] for row in rows]), 1e-6, 1 - 1e-6)
    offsets = np.log(p / (1 - p))
    beta = np.zeros(predictors)
    for _ in range(12):
        fitted = _sigmoid(offsets + x @ beta)
        gradient = x.T @ (weights * (fitted - y)) + regularization @ beta
        hessian = (x.T * (weights * fitted * (1 - fitted))) @ x + regularization
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def fit_hidden_components(examples: list[ComponentExample]) -> HiddenComponentModel:
    """Fit capped offsets with ridge shrinkage, using only independently labeled training boxes."""
    probability_rows, z_rows, non_z_rows = [], [], []
    predictors = 1 + len(FEATURE_NAMES)
    for example in examples:
        features = example.features
        if not features.calibratable:
            continue
        present, z_value, non_z_value = component_targets(features, example.targets)
        x = _design(features)
        if present is not None and 0 < features.z_probability < 1:
            probability_rows.append((x, float(present), example.match_id, features.z_probability))
        if z_value and features.z_conditional_mean > 0:
            z_rows.append((x, (z_value - features.z_conditional_mean) / 1e6, example.match_id))
        if non_z_value is not None and features.non_z_mean > 0:
            non_z_rows.append((x, (non_z_value - features.non_z_mean) / 1e6, example.match_id))
    return HiddenComponentModel(
        _fit_component(probability_rows, predictors, logistic=True),
        _fit_component(z_rows, predictors),
        _fit_component(non_z_rows, predictors),
        {name: len({row[2] for row in rows}) for name, rows in
         (('z_probability', probability_rows), ('z_value', z_rows), ('non_z', non_z_rows))},
    )


def _probability(features: ComponentFeatures, model: HiddenComponentModel) -> float:
    base = features.z_probability
    if not 0 < base < 1:
        return base
    correction = float(np.clip(_design(features) @ model.z_probability, -np.log(2), np.log(2)))
    if correction == 0:
        return base
    return float(_sigmoid(np.log(base / (1 - base)) + correction))


def _adjust_amount(original: np.ndarray, ceiling: np.ndarray, mean: float, offset: float) -> np.ndarray:
    if mean <= 0 or offset == 0:
        return original
    multiplier = np.clip(1 + offset * 1e6 / mean, 2 / 3, 1.5)
    return np.minimum(original * multiplier, np.maximum(original, ceiling))


def component_predictions(
    features: ComponentFeatures, model: HiddenComponentModel | None = None,
) -> tuple[float, float, float]:
    """Independent predictions of P(Z), conditional Z value and unaccounted non-Z value."""
    if model is None or not features.calibratable:
        return features.z_probability, features.z_conditional_mean, features.non_z_mean
    x = _design(features)
    z = _adjust_amount(features.z_prices, features.z_price_ceiling, features.z_conditional_mean, x @ model.z_value)
    non_z = _adjust_amount(features.non_z_prices, features.non_z_price_ceiling, features.non_z_mean, x @ model.non_z)
    non_z = np.where(features.unresolved_non_z, features.non_z_prices, non_z)
    conditional = float(np.dot(features.weights, z) / features.z_probability) if features.z_probability else 0.0
    return _probability(features, model), conditional, float(np.dot(features.weights, non_z))


def apply_hidden_components(
    dist: ScenarioDistribution, features: ComponentFeatures, model: HiddenComponentModel, *,
    z_probability: bool = False, z_value: bool = False, non_z: bool = False,
) -> ScenarioDistribution:
    """Change selected scenario weights or projected prices for offline display replay."""
    if not features.calibratable or not (z_probability or z_value or non_z):
        return dist
    x = _design(features)
    z = features.z_prices
    nz = features.non_z_prices
    weights = dist.weights
    if z_probability:
        base, target = features.z_probability, _probability(features, model)
        if target != base and 0 < base < 1:
            weights = weights * np.where(dist.unseen_z_count > 0, target / base, (1 - target) / (1 - base))
    if z_value:
        z = _adjust_amount(z, features.z_price_ceiling, features.z_conditional_mean, x @ model.z_value)
    if non_z:
        nz = _adjust_amount(nz, features.non_z_price_ceiling, features.non_z_mean, x @ model.non_z)
    projected = dist.projected
    if z is not features.z_prices or nz is not features.non_z_prices:
        existing = np.maximum(0, dist.extra - dist.accounted_value)
        before = np.maximum(0, features.z_prices + features.non_z_prices - existing)
        after = np.maximum(0, z + nz - existing)
        delta = np.where(features.unresolved_non_z, 0, after - before) * features.forecast_coverage
        projected = np.maximum(dist.modeled, projected + delta)
    return replace(dist, weights=weights, projected=projected, unseen_z_price=z)
