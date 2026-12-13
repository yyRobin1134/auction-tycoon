"""Bounded display-only correction. All inputs must be observable at quote time."""
from functools import lru_cache
import json
from math import exp, isfinite
from pathlib import Path

import numpy as np

from .band_price import evidence_level


@lru_cache(maxsize=1)
def load_model():
    return json.loads(Path(__file__).with_name('residual_model.json').read_bytes())


def bid_signal(bids, highest=None, leader_is_self=None, seconds=None):
    # The recorder appends the current quote after the HUD is computed.
    last = late = earlier = count = 0
    for row in bids:
        amount = row.get('amount') or 0
        if amount <= last:
            continue
        last = amount
        count += 1
        time = row.get('seconds')
        if time is not None:
            if time <= 12:
                late += 1
            else:
                earlier = amount
    if leader_is_self is False and (highest or 0) > last:
        count += 1
        if seconds is not None:
            if seconds <= 12:
                late += 1
            else:
                earlier = highest
    return count, late, earlier


def features(base, board, dist, bounds, signal, level):
    count, late, earlier = signal
    gear = [j for j in board if j.category == '战术装备']
    jewels = sum(j.category == '珠宝饰品' for j in board)
    if level == '一般':
        if not bounds or not bounds[-1]:
            return None
        return [bounds[-1] / base, sum(j.grade in ('A', 'S', 'Z') for j in gear), jewels, count]
    depth = max(j.row + (j.height or 1) for j in board)
    z = np.average((dist.corrected * (dist.qualities == 'Z')).sum(axis=1), weights=dist.weights)
    return [len(gear), jewels, depth, late, sum(j.cells == 4 for j in board), z / base, earlier / base]


def adjust(base, board, dist, bounds, signal, model=None):
    if not base or base < 1_000_000 or not board or dist.whole_value is not None:
        return base
    level = evidence_level(board)
    if level == '充分':
        return base
    values = features(base, board, dist, bounds, signal, level)
    if values is None:
        return base
    params = (load_model() if model is None else model)[level]
    standardized = np.clip((np.asarray(values) - params['mean']) / params['scale'], -2.5, 2.5)
    delta = params['offset'] + np.dot(standardized, params['coef'])
    if not isfinite(delta):
        return base
    return max(int(dist.floor), round(base * exp(max(-.25, min(.25, delta)))))
