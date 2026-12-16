"""Post-match shadow estimate from a single pre-settlement snapshot."""
from functools import lru_cache
from pathlib import Path
import random
from zipfile import BadZipFile

import numpy as np

from .synthetic_shadow import GRADES, CATEGORIES, encode, complete_mask

SHAPES = ((1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3))

def position(i):
    return 12 * i['row'] + i['col']


def rectangle(pos, width, height):
    if pos % 12 + width > 12 or pos // 12 + height > 10:
        return 0
    return sum(((1 << width) - 1) << (pos + 12 * y) for y in range(height))


MASKS = [[rectangle(p, *s) for s in SHAPES] for p in range(120)]


class Completion:
    def __init__(self, saved):
        self.weights = saved['weights'].tolist()
        self.tiers = saved['tiers']
        self.mass = saved['mass']
        self.market = saved['market']
        self.gaps = {True: saved['early'].tolist(), False: saved['normal'].tolist()}
        self.items = saved['items']
        self.shapes = saved['shapes']
        self.through = str(saved['through'])

    def complete(self, frame, n, seed):
        if n < 4 or n % 4:
            raise ValueError('draws must split evenly across four bands')
        rng = random.Random(seed)
        closed = complete_mask(frame['facts'])
        g, c, area, price = self.items.T
        obs = {}
        blocked = 0
        extent = 90
        for i in frame['board']:
            p = position(i)
            if p in obs or not 0 <= i['col'] < 12 or not 0 <= p < 120:
                raise ValueError('invalid anchor')
            obs[p] = i
            blocked |= 1 << p
            extent = max(extent, p+1)
        reserved = {}
        for p, i in obs.items():
            key = (i.get('width'), i.get('height'))
            if key in SHAPES:
                k = SHAPES.index(key)
                mask = MASKS[p][k]
                matches = self.shapes == k
                if i.get('grade') in GRADES:
                    matches &= g == GRADES.index(i['grade'])+1
                if i.get('category') in CATEGORIES:
                    matches &= c == CATEGORIES.index(i['category'])+1
                if matches.any() and mask and not (mask & (blocked ^ (1 << p))):
                    blocked |= mask
                    extent = max(extent, mask.bit_length())
                    reserved[p] = mask
        phase = frame['round_no'] < 4
        ends = [extent+d for d in self.gaps[phase] if extent+d <= 118] or [extent]

        @lru_cache(None)
        def candidates(p, k):
            i = obs.get(p, {})
            quality, cat, _, known = encode(i)
            allow = self.shapes == k
            if quality:
                allow &= g == quality
            if cat:
                allow &= c == cat
            else:
                allow &= ~closed[c-1]
            if known and (allow & (price == known)).any():
                allow &= price == known
            indices = np.flatnonzero(allow)
            if not len(indices):
                return None
            mass = self.mass[:, min(3, p//27), :][:, indices]
            total = mass.sum(1)
            return indices.tolist(), mass.cumsum(1).tolist(), np.log(total/total.mean()).clip(-1.6, 1.6)

        @lru_cache(None)
        def legal_at(p, possible):
            i = obs.get(p, {})
            key = (i.get('width'), i.get('height'))
            if p in reserved:
                possible = (SHAPES.index(key),)
            legal = [k for k in possible if candidates(p, k)]
            # Neighboring observed anchors already restrict large rectangles.
            # Compensate for splitting an unresolved outline into many small pieces.
            exponent = 2.0 if p in obs else 1.45
            return legal, [self.weights[k] * (SHAPES[k][0]*SHAPES[k][1])**exponent for k in legal]

        slots = np.zeros((n, 80), dtype=np.int32)
        loglike = np.zeros(n)
        hidden = np.zeros_like(slots, dtype=bool)
        for j in range(n):
            tier = j % 4
            holes = (1 << rng.choice(ends)) - 1
            l = 0
            while holes:
                p = (holes & -holes).bit_length()-1
                available = (holes & ~blocked) | (1 << p)
                # A confirmed outline is reserved only for its own anchor.
                available |= reserved.get(p, 0)
                possible = tuple(k for k, mask in enumerate(MASKS[p]) if mask and mask & available == mask)
                legal, weights = legal_at(p, possible)
                if not legal or l >= slots.shape[1]:
                    loglike[j] = -np.inf
                    break
                k = legal[0] if len(legal) == 1 else rng.choices(legal, weights)[0]
                indices, mass, evidence = candidates(p, k)
                index = rng.choices(indices, cum_weights=mass[tier])[0]
                slots[j, l] = index+1
                hidden[j, l] = p not in obs
                loglike[j] += evidence[tier]
                holes ^= MASKS[p][k]
                l += 1
        g, c, area, price = np.vstack([np.zeros((1, 4)), self.items])[slots].transpose(2, 0, 1)
        totals = price.sum(1)/1e6
        unseen = (price*hidden).sum(1)/1e6
        tier = np.arange(n) % 4
        lo = np.array([3, 5, 8, 10])[tier]
        hi = np.array([5, 8, 10, 12])[tier]
        clues = np.zeros(n)
        corrected = np.zeros_like(slots, dtype=bool)
        for f in sorted(frame['facts'], key=lambda f: f['metric'] != 'total'):
            scope, name, metric, value = (f[k] for k in ('scope', 'group', 'metric', 'value'))
            if scope == 'grade' and name in GRADES:
                m = g == GRADES.index(name)+1
            elif scope == 'category' and name in CATEGORIES:
                m = c == CATEGORIES.index(name)+1
            elif scope == 'size' and str(name).isdigit():
                m = area == int(name)
            elif scope == 'all':
                m = g > 0
            else:
                continue
            if metric == 'count':
                residual = (m.sum(1)-value)/.8
            elif metric == 'cells':
                residual = ((m*area).sum(1)-value)/2.
            elif metric in ('total', 'per_item', 'per_cell'):
                denom = m.sum(1) if metric == 'per_item' else (m*area).sum(1) if metric == 'per_cell' else 1
                diff = value*denom - (m*price).sum(1)
                residual = diff / 400_000
                # Anchor a disjoint subtotal once. Do not double-count overlapping clues.
                adjust = ~np.any(corrected & m, axis=1) & m.any(1) & (abs(diff) < 2e6)
                correction = np.where(adjust, diff/1e6, 0.)
                totals += correction
                unseen += correction*(hidden & m).sum(1)/m.sum(1).clip(1)
                corrected |= adjust[:, None] & m
                if metric == 'per_item':
                    # Catalog prices lie on a 50-coin grid. Tolerate rounded OCR averages.
                    remainder = np.abs(value*denom - np.rint(value*denom/50)*50)
                    clues -= 1.5*((remainder > denom+1) | (denom == 0))
            elif metric == 'known_item':
                residual = 2. * (~(price == value).any(1))
            elif metric == 'highest_grade' and scope == 'grade':
                residual = (g.max(1)-GRADES.index(name)-1)*2
            else:
                continue
            clues -= np.minimum(4, .5*residual**2)
        quote = frame['rival_highest_seen']/1e6
        valid = (totals >= 3) & (totals <= 12) & ((g == 5).sum(1) <= 4)
        distance = totals - np.clip(totals, lo, hi)
        slope, intercept, sd = self.market[int(phase)]
        market = -.5*((quote - (intercept+slope*totals))/sd)**2
        weights = (.6*loglike - .5*(distance/.7)**2 + clues + market + np.log(self.tiers[tier]+1)
                   - (.18 if phase else .42)*hidden.sum(1))
        weights[~valid] = -np.inf
        if not np.isfinite(weights).any():
            return np.full(9, np.nan)
        weights = np.exp(weights-weights.max())
        weights /= weights.sum()
        order = totals.argsort()
        ratio = weights[order]/totals[order].clip(1)
        point = totals[order[np.searchsorted(ratio.cumsum(), .5*ratio.sum())]]
        return np.r_[point, weights@totals, weights@unseen, weights@(totals<5), weights@(totals>=8),
                     1/(weights@weights), np.isfinite(loglike).mean(), weights@hidden.sum(1),
                     weights@((g == 5)*hidden).sum(1)]


@lru_cache(maxsize=1)
def load():
    with np.load(Path(__file__).with_name('tier_completion.npz'), allow_pickle=False) as saved:
        return Completion(saved)


def estimate(model, frame, samples=4096, seed=710):
    shadow = frame.get('terminal_shadow') or {}
    base = shadow.get('aa68') or shadow.get('aa63')
    if (not base or not 1e6 <= base <= 12e6 or not frame.get('board')
            or not 0 < (frame.get('rival_highest_seen') or 0) <= 12e6
            or (frame.get('seconds') or 0) <= 0 or frame.get('round_no') not in (2, 3, 4)
            or shadow.get('aa60_cell_bounds') or (frame.get('valuation') or {}).get('whole_total')
            or any(j['scope'] == 'all' and j['metric'] == 'per_cell' for j in frame['facts'])):
        return {}
    result = model.complete(frame, samples, seed)
    if not np.isfinite(result).all() or result[5] < 4:
        return {}
    point, mean, unseen, low, high, ess, valid, count, hidden_z = result
    numeric = any(j['metric'] in ('total', 'per_item', 'count', 'cells') for j in frame['facts'])
    weight = .55
    if frame['round_no'] < 4:
        weight = .50 if numeric or len(frame['board']) >= 20 else .15
    return dict(aa70=round(base + weight*(point*1e6-base)), aa70_base=int(base),
                weighted_median=round(point*1e6), mean=round(mean*1e6), unseen=round(max(0., unseen)*1e6),
                p_below_5m=round(float(low), 4), p_at_least_8m=round(float(high), 4),
                hidden_count=round(float(count), 2), hidden_z=round(float(hidden_z), 2),
                effective_samples=round(float(ess), 1), packed_share=round(float(valid), 3),
                samples=samples, weight=weight, sequence=frame.get('sequence'), through=model.through)


def final_trial(history):
    """Run once at flush. Never read the outcome or frames after the countdown."""
    try:
        frame = next((f for f in reversed(history) if (f.get('seconds') or 0) > 0), None)
        return estimate(load(), frame) if frame else {}
    except (OSError, BadZipFile, EOFError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return {}
