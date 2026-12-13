"""Display-only comparison of candidate frequencies across box value bands."""
from functools import lru_cache
import json
from math import exp, log, isfinite
from pathlib import Path

import numpy as np

from .candidate_shadow import calibrated_price
from .valuation import ScenarioDistribution, outline_candidates, weighted_percentile


def unpack(model):
    counts = {tuple(row[:4]): tuple(row[4:]) for row in model['counts']}
    return counts, model['sizes']


@lru_cache(maxsize=1)
def load_model():
    data = json.loads(Path(__file__).with_name('band_model.json').read_text(encoding='utf8'))
    return unpack(data), data['coefficients']


def evidence_level(board):
    known = sum(bool(j.grade) for j in board)
    cells = sum(j.cells or 0 for j in board)
    if known >= 25 and cells >= 80:
        return '充分'
    if known < 15 or cells < 50:
        return '有限'
    return '一般'


def band_features(board, dist, catalog, rates, base):
    counts, sizes = rates
    occupied = {cell for j in board for cell in j.visible_cells}
    closed = dist.complete_categories
    # A fully revealed category also tells us which objects are absent.
    excess = sum(hi / sizes[1] - lo / sizes[0]
                 for (_, category, _, _), (lo, hi) in counts.items() if category in closed)
    all_score, closed_score = 0., -excess
    for j in board:
        options = {(r.grade, r.category, r.cells, r.price)
                   for r in outline_candidates(j, catalog, occupied, max_cells=dist.max_cells)
                   if (not j.exact_price or j.exact_price == r.price)
                   and (j.category or r.category not in closed) and r.grade not in dist.absent_grades
                   and (not dist.max_price or r.price <= dist.max_price)}
        if not options:
            continue
        low = high = len(options)
        for key in options:
            a, b = counts.get(key, (0, 0))
            low += a
            high += b
        ratio = log((high / (sizes[1] + 5)) / (low / (sizes[0] + 5)))
        all_score += ratio - .12
        if j.category in closed:
            closed_score += ratio
    projected, premium, missing = np.average(
        np.stack([dist.projected, dist.unseen_z_price, dist.non_z_missing]), axis=1, weights=dist.weights)
    depth = max(j.row + (j.height or 1) for j in board)
    return [all_score, closed_score, projected / 1e6, premium / 1e6, log(base / 1e6),
            max(7, depth), sum(j.cells or 0 for j in board), missing]


def combine(features, coefficients, base, floor):
    offset = coefficients[0] + np.dot(coefficients[1:], features) - .5 * log(base / 1e6)
    if not isfinite(offset):
        return base
    return max(int(floor), round(base * exp(max(log(.70), min(log(1.35), offset)))))


def band_price(dist, catalog, baseline, board, model=None):
    if (not isinstance(dist, ScenarioDistribution) or not baseline or not board
            or not dist.sampled or dist.whole_value is not None or dist.weights.sum() <= 0):
        return None
    prior = calibrated_price(dist, catalog, baseline, board)
    base = prior['prediction'] if prior else baseline
    if (prior and prior['mode'] == 'common_only' and dist.whole.get('count') == len(board)
            and len(board) == len(dist.sampled) and not any(group[-1] is not None for group in dist.groups)):
        # With no hidden slots, use marginal medians to avoid pricing rare outliers as routine.
        weights = dist.weights[:, None] / np.power(dist.corrected + 5000., .75)
        medians = sum(weighted_percentile(v, w, .5) for v, w in zip(dist.corrected.T, weights.T))
        return max(int(dist.floor), min(base, medians)) if medians > 0 else base
    if base < 1_000_000 or (prior and prior['mode'] in ('common_only', 'located_premium')):
        return base
    rates, coefficients = model if model is not None else load_model()
    features = band_features(board, dist, catalog, rates, base)
    value = combine(features, coefficients, base, dist.floor)
    # Keep strong candidate discounts when the statistical model leans back toward the HUD.
    if prior and base < .85 * baseline and value > base:
        value = round((base + value) / 2)
    # Soft boundaries of historical rich-room prices. Do not lift small-room estimates.
    if baseline >= 2_000_000:
        value = max(value, min(round(baseline * 1.35), 3_500_000))
        value = min(value, 12_000_000)
    # The regression compresses both modes toward the middle of the room.
    # Use a continuous adjustment only when enough grades and shapes are known.
    if evidence_level(board) != '有限':
        adjustment = np.interp(value / 1e6, [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 10],
                               [0., -.075, -.075, 0., .10, .10, 0.])
        value = round(value * (1 + float(adjustment)))
    return max(int(dist.floor), value)
