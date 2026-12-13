"""Experimental alternative price prior. Display only, never used to set bids."""
import numpy as np

from .valuation import ScenarioDistribution, missing_z_display_floor, weighted_percentile


def candidate_mean(dist, power=.75):
    # Reweight each sampled price column, retaining its original scenario likelihood.
    prices = dist.corrected
    weights = dist.weights[:, None] / np.power(prices + 5000., power)
    return (weights * prices).sum(axis=0) / weights.sum(axis=0)


def alternative_price(dist, catalog, baseline):
    """Only compare on boards with multiple complete categories and comparable scales."""
    if not baseline or not isinstance(dist, ScenarioDistribution) or len(dist.complete_categories) < 2:
        return None
    result = _estimate(dist, catalog)
    if not result or abs(result['prediction'] - baseline) > .25 * baseline:
        return None
    # High-value boards in the local replay were systematically underpriced.
    if result['mode'] == 'discounted' and (result['prediction'] >= baseline or baseline >= 8_000_000):
        return None
    return result


def calibrated_price(dist, catalog, baseline, board):
    """Use a common-item prior only with explicit grade or count constraints."""
    if (not baseline or not isinstance(dist, ScenarioDistribution) or dist.whole_value is not None
            or not dist.sampled or dist.weights.sum() <= 0):
        return None
    low_ceiling = dist.top_grades and set(dist.top_grades) <= {'A', 'B', 'C'}
    # A near-complete board may have a single unlocated S. Require a known
    # item count and no space for another hidden high-grade population.
    count = dist.whole.get('count', 0)
    common_board = (dist.top_grades == ('S',) and count >= 20
                    and count == len(board) == len(dist.sampled)
                    and sum(j.grade in ('B', 'C') for j in board) >= .80 * count
                    and sum(not j.grade for j in board) == 1)
    if low_ceiling or common_board:
        # Explicitly low-tier boxes cannot inherit the rich-room vacancy prior.
        # Use the median B/C catalogue density for unlocated common items.
        common = [r.price / r.cells for r in catalog if r.grade in ('B', 'C') and r.cells
                  and r.grade not in dist.absent_grades]
        if not common or any(j.grade in ('S', 'Z') for j in board):
            return None
        estimate = _estimate(dist, catalog, density=float(np.median(common)))
        if estimate and 0 < estimate['prediction'] < baseline:
            return dict(estimate, mode='common_only')
        return None
    return alternative_price(dist, catalog, baseline)


def _estimate(dist, catalog, density=25000):
    if not isinstance(dist, ScenarioDistribution) or dist.whole_value is not None or not dist.sampled:
        return None
    if dist.weights.sum() <= 0:
        return None
    visible_z = sum(j.grade == 'Z' for j in dist.sampled)
    if missing_z_display_floor(dist, catalog):
        return dict(mode='located_premium', prediction=weighted_percentile(dist.projected, dist.weights, .75))
    if visible_z >= 2:
        return None
    prices = candidate_mean(dist)
    # Do not sum overlapping category/grade/size deficits.
    deficits = {}
    for scope, group, metrics, mask, _, _, amount in dist.groups:
        if amount is None:
            continue
        membership = np.average(mask, axis=0, weights=dist.weights)
        deficits[scope] = deficits.get(scope, 0.) + max(0., amount - prices @ membership)
    visible = prices.sum() + max(deficits.values(), default=0.)
    # Conservative non-Z density near the lower decile of archived large boards.
    non_z = density * np.average(dist.non_z_missing, weights=dist.weights)
    missing = max(0, next((m.get('count', 0) for s, g, m, *_ in dist.groups
                           if (s, g) == ('grade', 'Z')), 0) - visible_z)
    minimum = min((r.price for r in catalog if r.grade == 'Z'), default=0)
    unassigned = np.average((dist.qualities == 'Z').sum(axis=1), weights=dist.weights) - visible_z
    premium = minimum * max(0., missing - max(0., unassigned))
    return dict(mode='discounted', prediction=max(dist.floor, round(visible + non_z + premium)),
                visible=round(visible), non_z=round(non_z), premium=round(premium))
