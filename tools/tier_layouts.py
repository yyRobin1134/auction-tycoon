"""Offline rich-room simulation. Target bands and settlements stay on the training side."""
from collections import defaultdict
import random

import numpy as np

from tools.audit_generation_rules import SHAPES, draw, fit, position, replay
from auction_tycoon.synthetic_shadow import encode, complete_mask
from auction_tycoon.hidden_tail import observed
from tools.spatial_training import truth_facts

BANDS = (5_000_000, 8_000_000, 10_000_000)
WIDTH = 64


def band(value):
    return sum(value >= v for v in BANDS)


def simulate_layouts(rows, count, seed, fresh=.5):
    """Draw a historical budget, then resample same-orientation items by phase.

    Some geometries are new. Others reuse the packing of the reference game.
    Keep the closest feasible of several draws, without modifying item prices.
    """
    rng = random.Random(seed)
    weights = fit(rows)
    pools = defaultdict(list)
    for t in rows:
        tier = band(t['actual'])
        for i in t['items']:
            key = i['width'], i['height']
            pools[tier, key, min(3, position(i)//27)].append(i)
            pools[tier, key, -1].append(i)
            pools[-1, key, -1].append(i)
    generated = []
    for _ in range(count * 5):
        if len(generated) == count:
            break
        t = rng.choice(rows)
        tier = band(t['actual'])
        area = sum(i['width'] * i['height'] for i in t['items'])
        layout = draw(area, weights, rng) if rng.random() < fresh else t['items']
        sources = []
        for i in layout:
            key = i['width'], i['height']
            local = pools[tier, key, min(3, position(i)//27)]
            sources.append(local or pools[tier, key, -1] or pools[-1, key, -1])
        best, delta = None, float('inf')
        for _ in range(12):
            items = [rng.choice(pool) for pool in sources]
            value = sum(i['price'] for i in items)
            diff = abs(value - t['actual'])
            if (3e6 <= value <= 12e6 and band(value) == tier and diff < delta
                    and sum(i['grade'] == 'Z' for i in items) <= 4):
                best, delta = (items, value), diff
                if diff < 100_000:
                    break
        if best:
            items, value = best
            result = [dict(i, row=j['row'], col=j['col']) for i, j in zip(items, layout)]
            generated.append(dict(items=result, actual=value))
    if len(generated) != count:
        raise ValueError('insufficient feasible draws')
    return generated


def pack(rows):
    truth = np.zeros((len(rows), WIDTH, 6), dtype=np.int32)
    for j, t in enumerate(rows):
        items = sorted(t['items'], key=position)
        if len(items) > WIDTH or sum(i['price'] for i in items) != t['actual']:
            raise ValueError('invalid training layout')
        list(replay(items))
        for k, i in enumerate(items):
            g, c, _, p = encode(i, True)
            truth[j, k] = g, c, i['width'], i['height'], p, position(i)
    return truth


def masks(rows):
    # Joint masks include any random clue actually visible at early final.
    # Only its reveal pattern is reused, never the original clue's answer.
    keep = np.zeros((len(rows), WIDTH, 5), dtype=bool)
    for j, t in enumerate(rows):
        board = {position(i): i for i in t['f']['board']}
        for k, i in enumerate(sorted(t['items'], key=position)):
            seen = board.get(position(i))
            if seen:
                g, c, a, p = encode(seen)
                keep[j, k] = g, c, a, a, p
    return keep


def remask(truth, plans, keep, closed, rng):
    """Transfer visibility from a historical plan to another board."""
    valid = truth[:, :, 0] > 0
    full = np.take_along_axis(closed, truth[:, :, 1]-1, axis=1)
    dest = valid & ~full
    order = np.argsort(~plans * 2. + rng.random(plans.shape), axis=1)
    rank = np.argsort(np.argsort(~dest * 2. + rng.random(dest.shape), axis=1), axis=1)
    at = (rank * plans.sum(1)[:, None] / dest.sum(1)[:, None].clip(1)).astype(int)
    slots = np.take_along_axis(order, at.clip(0, WIDTH-1), axis=1)
    out = truth.copy()
    out[:, :, :5] *= keep[np.arange(len(keep))[:, None], slots]
    out[~plans.any(1)[:, None] & dest, :5] = 0
    out[full, :4] = truth[full, :4]
    out[full, 4] = 0
    hidden = ~out[:, :, :5].any(2)
    out[hidden, 5] = 0
    return out, (truth[:, :, 4]*hidden).sum(1)


def training_batches(rows, synthetic, n, seed, batch=512):
    """Generate labelled frames, with opponents from a different older board."""
    rng = np.random.default_rng(seed)
    truth = pack(rows + synthetic)
    values = truth[:, :, 4].sum(1)
    facts = np.array([truth_facts(t['items']) for t in rows + synthetic])
    known = np.isfinite([observed(t['f']) for t in rows])
    closed = np.stack([complete_mask(t['f']['facts']) for t in rows])
    is_full = np.take_along_axis(closed, truth[:len(rows), :, 1]-1, axis=1)
    open_slots = ~is_full & (truth[:len(rows), :, 0] > 0)
    keep = masks(rows)
    early = np.array([t['rounds'] < 4 for t in rows])
    quote = np.array([t['f'].get('rival_highest_seen') or 0 for t in rows])
    distances = np.abs(values[:, None] - values[None, :len(rows)]).astype(float)
    np.fill_diagonal(distances, np.inf)
    donors = []
    for phase in (False, True):
        ok = (early == phase) & (quote > 0) & (quote <= 12e6)
        k = min(10, ok.sum()-1)
        if k < 1:
            raise ValueError('need historical bids in both phases')
        donors.append(np.argsort(np.where(ok, distances, np.inf), axis=1)[:, :k])
    for start in range(0, n, batch):
        size = min(batch, n-start)
        ids = rng.integers(len(rows), size=size)
        if synthetic:
            use = rng.random(size) < .6
            ids[use] = rng.integers(len(rows), len(truth), size=use.sum())
        plan = rng.integers(len(rows), size=size)
        frames, hidden = remask(truth[ids], open_slots[plan], keep[plan], closed[plan], rng)
        bids = np.zeros(size)
        for phase, donor in enumerate(donors):
            m = early[plan] == phase
            bids[m] = quote[donor[ids[m], rng.integers(donor.shape[1], size=m.sum())]]
        yield (frames, closed[plan], np.where(known[plan], facts[ids], np.nan),
               early[plan], bids, values[ids], hidden)
