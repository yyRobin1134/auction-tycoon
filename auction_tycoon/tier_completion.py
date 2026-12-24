"""Post-match shadow estimate from a single pre-settlement snapshot."""
from bisect import bisect
from copy import copy
from functools import lru_cache
from itertools import accumulate
import math
from pathlib import Path
import random
from zipfile import BadZipFile

import numpy as np

from .synthetic_shadow import GRADES, CATEGORIES, encode, complete_mask
from .fact_precision import average_precision, subtotal_band
from .sequence_price import load_sequence
from .board_balance import load_balance

SHAPES = ((1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3))


def position(i):
    return 12 * i['row'] + i['col']


def rectangle(pos, width, height):
    if pos % 12 + width > 12 or pos // 12 + height > 10:
        return 0
    return sum(((1 << width) - 1) << (pos + 12 * y) for y in range(height))


MASKS = [[rectangle(p, *s) for s in SHAPES] for p in range(120)]
LOCAL = [sum(15 << (p + 12*j) for j in range(4)) for p in range(120)]
# A candidate can span four cells. The placement model also sees the next
# row and column, so its cache key needs a fifth cell along each axis.
NEIGHBORHOOD = [sum(31 << (p + 12*j) for j in range(5)) for p in range(120)]
EDGES = [(sum(1 << (12*y+w) for y in range(h)), ((1 << w)-1) << (12*h)) for w, h in SHAPES]


def placement_features(pos, available, k, visible, probability, density):
    """Shape bias, anchor evidence, and free space along the two trailing edges."""
    w, h = SHAPES[k]
    area = w*h
    right, bottom = EDGES[k]
    free = available >> pos
    r = (right & free).bit_count()/h if pos % 12+w < 12 else 0.
    b = (bottom & free).bit_count()/w
    logp = math.log(max(probability, 1e-8))
    return [float(k == i) for i in range(1, len(SHAPES))] + [
        area*visible, area*density, area*(pos/108.), area*logp, logp, r, b, r*b,
        r*area, b*area, r*h, b*w, r*visible, b*visible, area*int(pos >= 80),
        area*int(pos >= 60), (w-h)*visible, (w-h)*density]


def with_placement(model, saved):
    """Share the frozen catalog and item probabilities without changing AA71."""
    coef, evidence = saved['coef'], saved['evidence']
    size = len(placement_features(0, 1, 0, 0, 1., 0.))
    if (not model.pooled or model.through != str(saved['through']) or coef.shape != (size,)
            or evidence.shape != (64, 6, 7, len(SHAPES)) or not np.isfinite(coef).all()
            or not np.isfinite(evidence).all() or np.any(evidence < 0) or np.any(evidence > 1.000001)):
        raise ValueError('invalid placement model')
    result = copy(model)
    result.placement = (coef, evidence)
    return result


def marker_penalty(marked, values):
    # A reveal can identify one of several tied maxima. Keep a small likelihood
    # for inconsistent readings, since an icon or its anchor can be misread.
    return 4. * (marked.max(axis=1) < values.max(axis=1))


def feasible_counts(fact, metadata, sequence, limit=80):
    """Use the decimal precision that was already available at the live frame."""
    if not metadata or sequence is None or fact['value'] <= 0:
        return None
    key = '|'.join(fact[k] for k in ('scope', 'group', 'metric'))
    readings = metadata.get(key, {}).get(str(fact['value']), ())
    tokens = {r['raw_token'] for r in readings if r.get('raw_token')
              and r.get('first_screen_sequence') is not None and r['first_screen_sequence'] <= sequence}
    if len(tokens) != 1:
        return None
    precision = average_precision(tokens.pop())
    if not precision or precision.ambiguous_separator or abs(precision.center-fact['value']) > 1:
        return None
    mask = np.array([subtotal_band(precision, n, price_step=50) is not None for n in range(limit+1)])
    return mask if mask.any() else None


def refine_weights(logits, penalties):
    """Limit the extra evidence if too few simulated boards can satisfy every clue."""
    if not penalties.any():
        return logits
    for strength in (1., .5, .25):
        adjusted = logits - strength*penalties
        weights = np.exp(adjusted-adjusted.max())
        if weights.sum()**2 >= 24*(weights@weights):
            return adjusted
    return logits


class Completion:
    placement = None

    def __init__(self, saved):
        self.weights = saved['weights'].tolist()
        self.tiers = saved['tiers']
        self.mass = saved['mass']
        self.market = saved['market']
        self.gaps = {True: saved['early'].tolist(), False: saved['normal'].tolist()}
        self.items = saved['items']
        self.shapes = saved['shapes']
        self.through = str(saved['through'])
        self.pooled = bool(saved.get('pooled', False))

    def complete(self, frame, n, seed, *, simulation=None):
        if n < 4 or n % 4:
            raise ValueError('draws must split evenly across four bands')
        rng = random.Random(seed)
        closed = complete_mask(frame['facts'])
        if self.pooled:
            for fact in frame['facts']:
                if (fact['scope'] == 'category' and fact['metric'] == 'attrs_revealed'
                        and fact.get('value') and fact['group'] in CATEGORIES):
                    closed[CATEGORIES.index(fact['group'])] = True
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
        neighborhood = NEIGHBORHOOD if self.placement else LOCAL
        if self.placement:
            coef, evidence_table = self.placement
            evidence_table = evidence_table[int(np.sum(closed << np.arange(6)))]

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
            return indices.tolist(), mass.cumsum(1).tolist(), np.log(total/total.mean()).clip(-1.6, 1.6).tolist()

        @lru_cache(None)
        def legal_at(p, available):
            if p in reserved:
                possible = (MASKS[p].index(reserved[p]),)
            else:
                possible = [k for k, mask in enumerate(MASKS[p]) if mask and mask & available == mask]
            legal = [k for k in possible if candidates(p, k)]
            if self.placement and len(legal) > 1:
                grade, category, _, _ = encode(obs.get(p, {}))
                probabilities = evidence_table[grade, category]
                features = [placement_features(p, available, k, int(p in obs), probabilities[k], len(obs)/35)
                            for k in legal]
                scores = np.asarray(features) @ coef
                cumulative = list(accumulate(np.exp(scores-scores.max()).tolist()))
            else:
                exponent = 2.0 if p in obs else 1.45
                cumulative = list(accumulate(self.weights[k] * (SHAPES[k][0]*SHAPES[k][1])**exponent for k in legal))
            return [(MASKS[p][k], *candidates(p, k)) for k in legal], cumulative

        slots = np.zeros((n, 80), dtype=np.int32)
        loglike = np.zeros(n)
        hidden = np.zeros_like(slots, dtype=bool)
        markers = {key: {p for p, item in obs.items() if item.get(key)}
                   for key in ('highest_quality', 'highest_value')} if self.pooled else {}
        markers = {key: positions for key, positions in markers.items() if len(positions) == 1}
        anchors = np.full_like(slots, -1) if markers or simulation is not None else None
        random_unit = rng.random
        free = ~blocked
        for j in range(n):
            tier = j % 4
            holes = (1 << rng.choice(ends)) - 1
            l = 0
            while holes:
                p = (holes & -holes).bit_length()-1
                available = (holes & free) | (1 << p)
                # A confirmed outline is reserved only for its own anchor.
                available |= reserved.get(p, 0)
                legal, weights = legal_at(p, available & neighborhood[p])
                if not legal or l >= slots.shape[1]:
                    loglike[j] = -np.inf
                    break
                choice = 0 if len(legal) == 1 else bisect(weights, random_unit()*weights[-1], 0, len(legal)-1)
                mask, indices, mass, evidence = legal[choice]
                cumulative = mass[tier]
                index = indices[bisect(cumulative, random_unit()*cumulative[-1], 0, len(indices)-1)]
                slots[j, l] = index+1
                if anchors is not None:
                    anchors[j, l] = p
                hidden[j, l] = p not in obs
                loglike[j] += evidence[tier]
                holes ^= mask
                l += 1
        g, c, area, price = np.vstack([np.zeros((1, 4)), self.items])[slots].transpose(2, 0, 1)
        totals = price.sum(1)/1e6
        unseen = (price*hidden).sum(1)/1e6
        tier = np.arange(n) % 4
        lo = np.array([3, 5, 8, 10])[tier]
        hi = np.array([5, 8, 10, 12])[tier]
        clues = np.zeros(n)
        conflicts = np.zeros(n)
        for key, positions in markers.items():
            field = g if key == 'highest_quality' else price
            clues -= marker_penalty(np.where(anchors == next(iter(positions)), field, 0), field)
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
                conflicts += 3.*(residual != 0)
            elif metric == 'cells':
                residual = ((m*area).sum(1)-value)/2.
                conflicts += 3.*(residual != 0)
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
                    if self.pooled:
                        possible = feasible_counts(f, frame.get('fact_display_precision'), frame.get('screen_sequence'))
                        if possible is not None:
                            conflicts += 3.*(~possible[denom])
            elif metric == 'known_item':
                residual = 2. * (~(price == value).any(1))
            elif metric == 'highest_grade' and scope == 'grade':
                residual = (g.max(1)-GRADES.index(name)-1)*2
                conflicts += 3.*(residual != 0)
            else:
                continue
            clues -= np.minimum(4, .5*residual**2)
        quote = frame['rival_highest_seen']/1e6
        valid = (totals >= 3) & (totals <= 12) & ((g == 5).sum(1) <= 4)
        distance = totals - np.clip(totals, lo, hi)
        slope, intercept, sd = self.market[int(phase)]
        market = -.5*((quote - (intercept+slope*totals))/sd)**2
        count_penalty = .15 if self.placement else (.18 if phase else .42)
        weights = (.6*loglike - .5*(distance/.7)**2 + clues + market + np.log(self.tiers[tier]+1)
                   - count_penalty*hidden.sum(1))
        weights[~valid] = -np.inf
        if not np.isfinite(weights).any():
            return np.full(9, np.nan)
        if simulation is not None and simulation.get('reprice'):
            # Cache the quote-independent part before the ESS-dependent clue penalty.
            simulation.update(fixed=weights-market, conflicts=conflicts)
        if self.pooled:
            weights = refine_weights(weights, conflicts)
        if simulation is not None:
            simulation.update(sequence=frame.get('sequence'), round_no=frame['round_no'],
                              through=self.through, slots=slots, anchors=anchors, totals=totals, logits=weights)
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


@lru_cache(maxsize=1)
def load_pooled():
    with np.load(Path(__file__).with_name('pooled_tier.npz'), allow_pickle=False) as saved:
        model = Completion(saved)
    if (not model.pooled or model.mass.shape != (4, 4, len(model.items))
            or not np.isfinite(model.mass).all() or np.any(model.mass <= 0)):
        raise ValueError('invalid pooled item probabilities')
    return model


@lru_cache(maxsize=1)
def load_placement():
    with np.load(Path(__file__).with_name('placement.npz'), allow_pickle=False) as saved:
        return with_placement(load_pooled(), saved)


def estimate(model, frame, samples=4096, seed=710, *, simulation=None):
    shadow = frame.get('terminal_shadow') or {}
    base = shadow.get('aa68') or shadow.get('aa63')
    if (not base or not 1e6 <= base <= 12e6 or not frame.get('board')
            or not 0 < (frame.get('rival_highest_seen') or 0) <= 12e6
            or (frame.get('seconds') or 0) <= 0 or frame.get('round_no') not in (2, 3, 4)
            or shadow.get('aa60_cell_bounds') or (frame.get('valuation') or {}).get('whole_total')
            or any(j['scope'] == 'all' and j['metric'] == 'per_cell' for j in frame['facts'])):
        return {}
    result = (model.complete(frame, samples, seed) if simulation is None
              else model.complete(frame, samples, seed, simulation=simulation))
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


def estimate_pooled(model, frame, previous, metadata, samples=4096, seed=710):
    """Pair both variants with the same frame and preserve the previous trial."""
    if not model.pooled:
        raise ValueError('expected pooled model')
    candidate = estimate(model, dict(frame, fact_display_precision=metadata), samples, seed)
    if not candidate:
        return {}
    anchor = candidate.pop('aa70_base')
    candidate.pop('aa70')
    if previous and (previous['sequence'] != candidate['sequence'] or previous['aa70_base'] != anchor):
        raise ValueError('inconsistent baseline')
    reference = previous.get('aa70', anchor)
    if frame['round_no'] < 4:
        numeric = any(j['metric'] in ('count', 'cells', 'total', 'per_item') for j in frame['facts'])
        marker = any(i.get('highest_quality') or i.get('highest_value') for i in frame['board'])
        weight = .75 if numeric or marker else .30
    else:
        anchor = reference
        weight = .50
    value = round(anchor + weight*(candidate['weighted_median']-anchor))
    return dict(candidate, aa71=value, aa71_base=reference, anchor=anchor, weight=weight)


def estimate_placement(model, frame, previous, metadata, samples=4096, seed=710, *, simulation=None):
    """AA72 only adjusts early finals. Downweight weakly supported completions."""
    if frame.get('round_no') not in (2, 3) or not previous:
        return {}
    if (not model.placement or previous['through'] != model.through
            or previous['sequence'] != frame.get('sequence')):
        raise ValueError('inconsistent placement baseline')
    candidate = estimate(model, dict(frame, fact_display_precision=metadata), samples, seed,
                         simulation=simulation)
    if not candidate:
        return {}
    candidate.pop('aa70_base')
    candidate.pop('aa70')
    base = previous['aa71']
    weight = .60*min(1., candidate['effective_samples']/64)
    value = round(base + weight*(candidate['weighted_median']-base))
    return dict(candidate, aa72=value, aa72_base=base, weight=weight)


_TRIAL_ERRORS = (OSError, BadZipFile, EOFError, ValueError, TypeError, KeyError, IndexError, ArithmeticError)


def final_trial(history, metadata=None):
    """Run once at flush. Never read the outcome or frames after the countdown."""
    try:
        frame = next((f for f in reversed(history) if (f.get('seconds') or 0) > 0), None)
        if not frame:
            return {}
        trial = estimate(load(), frame)
    except _TRIAL_ERRORS:
        return {}
    try:
        pooled = estimate_pooled(load_pooled(), frame, trial, metadata)
        if pooled:
            trial['pooled'] = pooled
            stage = frame.get('round_no')
            simulation = {}
            baseline = None
            if stage in (2, 3):
                placement = estimate_placement(load_placement(), frame, pooled, metadata, simulation=simulation)
                if placement:
                    trial['placement'] = placement
                    sequence = load_sequence().estimate(placement, simulation)
                    if sequence:
                        trial['sequence_price'] = sequence
                        baseline = sequence
            elif stage == 4 and sum(complete_mask(frame['facts'])) >= 2:
                # AA72/73 are early-only. Obtain separate candidate layouts for AA74.
                if estimate(load_placement(), dict(frame, fact_display_precision=metadata), simulation=simulation):
                    baseline = pooled
            if baseline and sum(complete_mask(frame['facts'])) >= 2:
                balance = load_balance().estimate(baseline, simulation, frame)
                if balance:
                    trial['board_balance'] = balance
    except _TRIAL_ERRORS:
        pass
    return trial
