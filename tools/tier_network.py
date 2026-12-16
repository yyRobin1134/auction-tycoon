"""Position-dependent value-band probabilities. Inference uses only live observations."""
import numpy as np

from auction_tycoon.synthetic_shadow import complete_mask, encode
from auction_tycoon.hidden_tail import observed


def visible_slots(board):
    slots = []
    for item in sorted(board, key=lambda i: (i['row'], i['col'])):
        g, c, area, p = encode(item)
        w, h = item.get('width'), item.get('height')
        if not area or not w or not h or w*h != area or not (1 <= w <= 4 and 1 <= h <= 4):
            w = h = 0
        slots.append((g, c, w, h, p, 12*item['row']+item['col']))
    return np.array(slots or [(0,)*6], dtype=np.int64)


def features(model, slots, closed, facts, early, bids):
    g, c, w, h, p, pos = slots.transpose(2, 0, 1)
    ok = (g+c+w+p) > 0
    # Visible anchors only. Neither empty slots nor their positions are observations.
    zone = 1 + (pos//27).clip(0, 3)
    stats = model['table'][zone, g, c, w, h]
    price = np.where(p > 0, p/1e6, stats[:, :, 0])
    cells = np.where(w > 0, w*h, stats[:, :, 1])
    uncertainty = np.where(p > 0, 0, stats[:, :, 2])
    extent = np.max(np.where(ok, pos+12*(h-1).clip(0)+w.clip(1), 0), axis=1)
    remain = (np.maximum(103, extent) - (ok*cells).sum(1)).clip(0)
    count = ok.sum(1)
    parts = [count, extent, remain, (w > 0).sum(1), (p > 0).sum(1),
             p.sum(1)/1e6, p.max(1)/1e6, (c > 0).sum(1), (g > 0).sum(1)]
    back = ok[:, ::-1].cumsum(1)[:, ::-1]
    cheap = (g > 0) & (g <= 2)
    for mask in (ok, ok & (pos >= 56), ok & (back <= 6)):
        for signal in (cheap, g == 3, g == 4, g == 5, price, uncertainty, cells,
                       (g >= 3) & (cells <= 2), (g == 3) & (c == 2) & (cells <= 2),
                       (g == 4) & ((c == 4) | (c == 5) | (c == 6))):
            parts.append((mask * signal).sum(1))
        parts.append(((mask & cheap).sum(1)+.5) / ((mask & (g > 0)).sum(1)+1))
        for k in range(3, 11):
            parts.append((mask * stats[:, :, k]).sum(1))
    for k in range(1, 7):
        matching = c == k
        parts.extend([closed[:, k-1], matching.sum(1), (matching*price).sum(1)])
    for k in range(3, 6):
        parts.extend([((g == k)*cells).sum(1), ((g == k)*price).sum(1)])
    values = np.clip((facts-model['center'])/model['scale'], -4, 4)
    q = bids/1e6
    return np.column_stack([*parts, np.nan_to_num(values), early, q, q*early, q.clip(4.5, 8.5)])


def outputs(raw):
    logits = raw[..., :9]
    prob = np.exp(logits - logits.max(-1, keepdims=True))
    return prob/prob.sum(-1, keepdims=True), 6*np.exp(raw[..., 9]), 6*raw[..., 10:12]


def forward(model, x):
    z = np.clip((x[None] - model['mu'][:, None]) / model['sd'][:, None], -4, 4)
    ones = np.ones((*z.shape[:2], 1))
    h = np.tanh(np.concatenate([ones, z], axis=2) @ model['w'])
    prob, direct, components = outputs(h @ model['v'])
    return prob.mean(0), direct.mean(0), components.mean(0)


def posterior(model, frame):
    x = features(model, visible_slots(frame['board'])[None],
                 complete_mask(frame['facts'])[None], observed(frame)[None],
                 np.array([frame['round_no'] < 4]), np.array([frame['rival_highest_seen']]))
    prob, direct, components = forward(model, x)
    return prob[0], direct[0], components[0]
