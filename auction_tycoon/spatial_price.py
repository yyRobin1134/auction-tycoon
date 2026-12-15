"""Spatial features for masked-layout simulations. No settlement data at inference."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .synthetic_shadow import encode, complete_mask, describe


def spatial(visible, complete):
    g, c, size, price, row = visible.transpose(2, 0, 1)
    base = describe(visible[:, :, :4], complete)
    extra = []
    for zone in (row < 5, row >= 5, row >= 7):
        small = (size > 0) & (size <= 2)
        for mask in ((g == 1) | (g == 2), g == 3, g == 4, g == 5, (g >= 3) & small,
                     (g == 3) & (size == 1), (g == 3) & (size == 1) & (c == 2),
                     (g == 5) & (c == 3), (g == 4) & ((c == 5) | (c == 6)),
                     (g == 4) & small, (g == 0) & small, (price >= 300000)):
            extra.append((zone & mask).sum(1))
        extra.append(((g >= 3) & zone).sum(1) / (1 + ((g > 0) & zone).sum(1)))
    return np.column_stack([base, *extra])


def features(board, facts):
    slots = [(*encode(j), j['row']) for j in board] or [(0, 0, 0, 0, 0)]
    return spatial(np.array([slots]), complete_mask(facts)[None, :])[0]


FACT_KEYS = [(s, g, k) for s, groups, metrics in (
    ('grade', 'CBASZ', ('count', 'cells', 'per_item', 'total')),
    ('category', ('日用服饰', '工业物资', '战术装备', '珠宝饰品', '收藏纪念', '音像文件'), ('per_item', 'total')),
    ('size', ('1', '2', '4', '6'), ('per_item',)),
    ('all', ('',), ('count', 'per_cell')),
) for g in groups for k in metrics]


def estimate(model, board, facts):
    x = features(board, facts)
    z = np.r_[1., np.clip((x - model['mean']) / model['scale'], -4, 4)]
    # Condition only on numeric facts actually read. The training tool
    # eliminates board coefficients first, leaving a small system here.
    known = {(f['scope'], f['group'], f['metric']): f['value'] for f in facts}
    ids = [i for i, key in enumerate(FACT_KEYS) if key in known]
    value = z @ model['coef']
    if ids:
        values = np.array([known[FACT_KEYS[i]] for i in ids])
        a = np.clip((values - model['center'][ids]) / model['spread'][ids], -3, 3)
        cov = model['cov'][np.ix_(ids, ids)]
        value += (a - z @ model['project'][:, ids]) @ np.linalg.solve(cov, model['effects'][ids])
    return float(value)


def coordinates(board, base, quote, sim):
    grades = [j['grade'] for j in board if j['row'] >= 5 and j.get('grade')]
    tail = sum(1 if g in 'ASZ' else -1 for g in grades) / (len(grades) + 2)
    return np.array([base / 1e6, quote / 1e6, sim, tail])


def calibrate(history, point):
    # Local median weighted by inverse value targets absolute percentage
    # error. Include the incumbent as a fallback in thin neighborhoods.
    base = point[0]
    # This pool represents terminal quotes. Opening offers below its lower
    # decile have too little competition to justify a market correction.
    if not len(history) or point[1] < np.quantile(history[:, 1], .1):
        return base
    d = (history[:, :4] - point) / [1.8, 1.2, 1.6, .45]
    weights = np.exp(-.5 * (d * d).sum(1))
    values = np.r_[history[:, 4], base]
    weights = np.r_[weights, .6] / values
    order = values.argsort()
    index = np.searchsorted(weights[order].cumsum(), weights.sum() / 2)
    median = values[order[index]]
    # The empirical pool has few neighbors below 4M. Taper upward corrections
    # near its lower edge rather than moving cheap boxes toward the center.
    upper = .15 * np.clip(base - 3., 0., 1.)
    return base * np.exp(np.clip(.8 * np.log(median / base), -.15, upper))


def prepare(raw):
    return {key: np.asarray(value, dtype=float) for key, value in raw.items()}


@lru_cache(maxsize=1)
def load():
    return prepare(json.loads(Path(__file__).with_name('spatial_model.json').read_bytes()))


@lru_cache(maxsize=16)
def cached_estimate(slots, clues):
    board = [dict(row=row, grade=g, category=c, cells=size, exact_price=price)
             for row, g, c, size, price in slots]
    facts = [dict(scope=s, group=g, metric=m, value=v) for s, g, m, v in clues]
    return estimate(load(), board, facts)


def shadow(board, facts, base, quote, metadata=None, sequence=None):
    if not board or not base or base < 1_000_000:
        return {}
    try:
        slots = tuple((j['row'], j.get('grade'), j.get('category'), j.get('cells'),
                       j.get('exact_price')) for j in board)
        clues = tuple((f['scope'], f['group'], f['metric'], f['value']) for f in facts)
        sim = cached_estimate(slots, clues)
        if not np.isfinite(sim) or sim <= 0:
            return {}
        result = {'aa60_sim': round(sim * 1e6)}
        if quote and 0 < quote <= 12_000_000:
            point = coordinates(board, base, quote, sim)
            result['aa60'] = round(calibrate(load()['history'], point) * 1e6)
        bounds = unit_bounds(board, facts, metadata or {}, sequence)
        if trusted_bounds(bounds, base):
            result['aa60'] = min(bounds[1], max(bounds[0], result.get('aa60', base)))
            result['aa60_cell_bounds'] = list(bounds)
        if 'aa60' in result:
            result['aa61'] = result['aa60']
            if ('aa60_cell_bounds' not in result and quote and 0 < quote <= 12_000_000
                    and all(type(j.get('col')) is int for j in board)):
                result['aa61'] = tail_trial(board, result['aa60'], quote, sim, point[3])
        return result
    except (KeyError, TypeError, IndexError, ArithmeticError, OSError, ValueError, np.linalg.LinAlgError):
        return {}


@lru_cache(maxsize=64)
def _unit_bounds(token, minimum):
    from .fact_precision import average_precision, subtotal_options
    from .strategy import BOARD_CAPACITY
    from .valuation import load_catalog
    precision = average_precision(token)
    if not precision or precision.ambiguous_separator or precision.quantum > 1:
        return None
    options = subtotal_options(precision, range(minimum, BOARD_CAPACITY + 1),
                               tuple(item.price for item in load_catalog()))
    if options:
        lo = min(v[0] for v in options.values())
        hi = max(v[1] for v in options.values())
        if 0 < lo <= hi <= lo * 1.05:
            return lo, hi


def trusted_bounds(bounds, base):
    return bounds and .65 * base <= bounds[0] <= bounds[1] <= 1.5 * base


def unit_bounds(board, facts, metadata, sequence, *, packed=False):
    """Only use precise whole-board tokens already seen by this screen."""
    if sequence is None:
        return None
    values = {f['value'] for f in facts if f['scope'] == 'all' and f['metric'] == 'per_cell'}
    if len(values) != 1:
        return None
    readings = metadata.get('all||per_cell', {}).get(str(next(iter(values))), ())
    tokens = {r['raw_token'] for r in readings if r.get('first_screen_sequence') is not None
              and r['first_screen_sequence'] <= sequence and r.get('raw_token')}
    if len(tokens) == 1:
        minimum = max(1, len({tuple(p) for j in board for p in j.get('visible_cells', ())}))
        if packed:
            # A contiguous row-major layout must reach its last visible cell.
            for item in board:
                for row, col in item.get('visible_cells', ()):
                    if not (0 <= row < 10 and 0 <= col < 12):
                        return None
                    minimum = max(minimum, 12 * row + col + 1)
        return _unit_bounds(next(iter(tokens)), minimum)


def packed_trial(frame, metadata):
    """AA63 is a paired observation only. Never authorize bids with it."""
    trial = frame.get('terminal_shadow') or {}
    base = trial.get('aa61')
    if not base or trial.get('aa60_cell_bounds'):
        return base
    bounds = unit_bounds(frame['board'], frame['facts'], metadata, frame.get('screen_sequence'),
                         packed=True)
    if trusted_bounds(bounds, base):
        return min(bounds[1], max(bounds[0], base))
    # Thin round-two boards showed unstable agreement across sessions.
    if frame.get('round_no') not in (3, 4):
        return base
    quote, sim = frame.get('rival_highest_seen'), trial.get('aa60_sim')
    if not quote or not 0 < quote <= 12_000_000 or not sim or sim <= 0:
        return base
    # Only move when the rival and the simulation agree on direction.
    consensus = sorted((base, quote, sim))[1]
    return round(base + .30 * max(-.25 * base, min(.25 * base, consensus - base)))


def tail_trial(board, value, quote, sim, tail):
    """Paired estimate only. Never used to authorize an extra bid."""
    if not 4_000_000 <= quote <= 12_000_000:
        return value
    ranked = sorted((j for j in board if j.get('grade')),
                    key=lambda j: (j['row'], j['col']), reverse=True)
    weights = [.5 ** (i / 2) for i in range(len(ranked))]
    recent = sum(w if j['grade'] in 'ASZ' else -w for j, w in zip(ranked, weights)) / (1 + sum(weights))
    strength = np.tanh((quote / 1e6 + sim - 12.7) / 3)
    gap = max(0, 9_500_000 - value) if strength > 0 else max(0, value - 4_000_000)
    adjusted = value + strength * min(.45 * gap, .15 * value)
    return round(adjusted * np.exp(np.clip(.07 * (recent - tail), -.055, .055)))
