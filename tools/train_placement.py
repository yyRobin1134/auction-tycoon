"""Learn next-rectangle choices from older reconciled boards and synthetic clue masks."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.synthetic_shadow import complete_mask
from auction_tycoon.tier_completion import MASKS, SHAPES, placement_features
from tools.tier_layouts import masks, pack, remask
from tools.train_hidden_tail import default_data_dir, read
from tools.train_pooled_tier import train


def evidence_table(model):
    """Marginalize over zones and price bands. A zero category means still unknown."""
    table = np.zeros((64, 6, 7, len(SHAPES)))
    for k in range(len(SHAPES)):
        take = model.shapes == k
        grade, category = model.items[take, :2].T
        mass = model.mass[:, :, take].mean((0, 1))
        for bits in range(64):
            for g in range(6):
                for c in range(7):
                    allowed = (category == c) if c else ((bits & (1 << (category-1))) == 0)
                    if g:
                        allowed &= grade == g
                    table[bits, g, c, k] = mass[allowed].sum()
    return table


def decisions(layout, seen, closed, evidence):
    """Teacher forcing uses the true prefix. Unrevealed future rectangles stay free."""
    holes = (1 << sum(w*h for _, _, w, h, _, _ in layout))-1
    blocked = density = 0
    bits = int(np.sum(closed << np.arange(6)))
    for g, c, w, h, v, pos in seen:
        if w or c or g or v:
            blocked |= MASKS[pos][SHAPES.index((w, h))] if w else 1 << pos
            density += 1
    for item, observation in zip(layout, seen):
        g, _, w, h, _, pos = item
        if not g:
            break
        grade, cat, width, _, _, _ = observation
        actual = SHAPES.index((w, h))
        available = (holes & ~blocked) | (1 << pos)
        holes ^= MASKS[pos][actual]
        if width:
            continue
        prob = evidence[bits, grade, cat]
        legal = [k for k, mask in enumerate(MASKS[pos]) if mask and mask & available == mask and prob[k] > 0]
        if len(legal) > 1 and actual in legal:
            visible = int(bool(grade or cat))
            x = [placement_features(pos, available, k, visible, prob[k], density/35) for k in legal]
            yield x, legal.index(actual), legal, visible


def dataset(model, records, evidence, repeats=10, seed=178):
    truth = pack(records)
    keep = masks(records)
    closed = np.stack([complete_mask(t['f']['facts']) for t in records])
    opened = ~np.take_along_axis(closed, truth[:, :, 1]-1, axis=1) & (truth[:, :, 0] > 0)
    rng = np.random.default_rng(seed)
    features, prior, labels = [], [], []
    for i in range(repeats+1):
        plan = rng.permutation(len(records)) if i else np.arange(len(records))
        if i:
            visible, _ = remask(truth, opened[plan], keep[plan], closed[plan], rng)
        else:
            visible = truth.copy()
            visible[:, :, :5] *= keep
        for layout, seen, cl in zip(truth, visible, closed[plan]):
            for x, label, keys, known in decisions(layout.tolist(), seen.tolist(), cl, evidence):
                features.append(x)
                labels.append(label)
                prior.append([math.log(model.weights[k]) + (2 if known else 1.45)*math.log(math.prod(SHAPES[k]))
                              for k in keys])
    if not labels:
        raise ValueError('no ambiguous placement decisions')
    x = np.zeros((len(labels), len(SHAPES), len(features[0][0])))
    scores = np.full(x.shape[:2], -np.inf)
    for i, (choices, baseline) in enumerate(zip(features, prior)):
        x[i, :len(choices)] = choices
        scores[i, :len(choices)] = baseline
    return x, scores, np.array(labels)


def fit(data):
    x, prior, y = data
    allowed = np.isfinite(prior)
    idx = np.arange(len(y))

    def objective(w):
        lp = log_softmax(np.where(allowed, x @ w, -np.inf), axis=1)
        grad = np.exp(lp)
        grad[idx, y] -= 1
        return -lp[idx, y].sum()+5*(w @ w), np.einsum('ij,ijk->k', grad, x)+10*w

    result = minimize(objective, np.zeros(x.shape[2]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=300))
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def build(model, records, later=()):
    if max(t['stamp'] for t in records) != model.through or any(t['stamp'] <= model.through for t in later):
        raise ValueError('invalid training cutoff')
    evidence = evidence_table(model)
    data = dataset(model, records, evidence)
    coef = fit(data)
    report = dict(through=model.through, train=len(records), decisions=len(data[2]))
    if later:
        x, prior, y = dataset(model, later, evidence, repeats=0)
        def loss(scores):
            return float(-log_softmax(scores, axis=1)[np.arange(len(y)), y].mean())
        report.update(test=len(later), choices=len(y), original_nll=loss(prior),
                      trained_nll=loss(np.where(np.isfinite(prior), x @ coef, -np.inf)))
    return dict(through=model.through, coef=coef, evidence=evidence), report


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--out', type=Path, default=Path('dist/aa72/fit'))
    cli.add_argument('--stop', type=int)
    args = cli.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    rows = sorted(rows, key=lambda t: t['stamp'])[:args.stop]
    params, report = build(train(rows), rows)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'placement.npz', **params)
    print(report)
