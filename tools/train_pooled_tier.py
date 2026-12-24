"""Pool sparse item frequencies across shapes using a regularized conditional logit.

The catalog and the older reconciled boards are the only fitting inputs.
No optimizer or SciPy dependency is needed inside the plugin.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.tier_completion import position
from tools.complete_tier import Pools
from tools.tier_layouts import band
from tools.train_hidden_tail import read, default_data_dir


def identity(item):
    return tuple(item[k] for k in ('grade', 'category', 'width', 'height', 'price'))


def item_counts(model, records):
    index = {identity(item): j for j, item in enumerate(model.catalog)}
    counts = np.zeros_like(model.mass)
    skipped = 0
    for game in records:
        tier = band(game['actual'])
        for item in game['items']:
            key = identity(item)
            if key not in index:
                skipped += 1
                continue
            counts[tier, min(3, position(item)//27), index[key]] += 1
    return counts, skipped


def descriptors(model):
    grade, category, _, price = model.items.T
    # Rank within the same rarity and oriented shape, including both tied ends.
    same = ((grade[:, None] == grade) & (model.shapes[:, None] == model.shapes))
    lo = np.where(same, price, price.max()).min(1)
    hi = np.where(same, price, 0).max(1)
    rel = (price-lo)/(hi-lo).clip(1)
    item = np.column_stack([np.eye(5)[grade-1], price/1e6, np.log(price/1e5)/3, price > 500000,
                            rel, rel**2, rel < .05, rel > .95, (rel > .95) & (grade == 3),
                            price == 200000, (price >= 300000) & (grade == 3), price < 20000,
                            np.eye(6)[category-1]*.4])
    tier, zone = np.indices((4, 4)).reshape(2, -1)
    context = np.column_stack([np.eye(4)[zone], np.eye(4)[tier], tier-1.5,
                               (tier-1.5)*(zone-1.5), np.eye(16)*.65, np.ones(16)])
    return item, context


def pooled_mass(model, counts, ridge=100.):
    """Fit P(item | tier, zone, shape). Each shape has a separate denominator."""
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError('ridge must be positive')
    item, context = descriptors(model)
    groups = [np.flatnonzero(model.shapes == shape) for shape in np.unique(model.shapes)]
    ids = np.zeros((len(groups), max(map(len, groups))), dtype=int)
    mask = np.zeros_like(ids, dtype=bool)
    for k, group in enumerate(groups):
        ids[k, :len(group)] = group
        mask[k, :len(group)] = True
    freq = counts.sum((0, 1)) + .4
    log_freq = np.log(freq)
    labels = counts.reshape(16, -1)[:, ids]*mask
    base = np.where(mask, log_freq[ids], -np.inf)
    exposure = labels.sum(2, keepdims=True)
    item_by_shape = item[ids]

    def objective(flat):
        coef = flat.reshape(context.shape[1], -1)
        scores = (context @ coef @ item.T)[:, ids] + base
        lp = log_softmax(scores, axis=2)
        errors = np.exp(lp)*exposure - labels
        grad = context.T @ np.einsum('ijk,jkl->il', errors, item_by_shape)
        loss = -(np.where(mask, lp, 0)*labels).sum() + ridge*.5*(flat @ flat)
        return loss, grad.ravel()+ridge*flat

    initial = np.zeros(context.shape[1]*item.shape[1])
    result = minimize(objective, initial, method='L-BFGS-B', jac=True)
    if not result.success:
        raise ArithmeticError(result.message)
    coef = result.x.reshape(context.shape[1], -1)
    scores = (context @ coef @ item.T).reshape(counts.shape) + log_freq
    mass = np.zeros_like(counts)
    for group in groups:
        prior = softmax(scores[:, :, group], axis=2)
        local = counts[:, :, group]
        mass[:, :, group] = (local + 5*ridge*prior)/(local.sum(2, keepdims=True)+5*ridge)
    return mass


def train(records, ridge=100.):
    if len({r['stamp'] for r in records}) != len(records):
        raise ValueError('duplicate match')
    model = Pools(records)
    counts, skipped = item_counts(model, records)
    if skipped > .01*counts.sum():
        raise ValueError('insufficient catalog coverage')
    model.mass = pooled_mass(model, counts, ridge)
    model.pooled = True
    return model


def compare(records, later, penalties=(4, 20, 100, 300)):
    """Tune smoothing by item likelihood, conditioned on the historical tier for this audit only."""
    model = Pools(records)
    if any(t['stamp'] <= model.through for t in later):
        raise ValueError('overlap')
    counts, _ = item_counts(model, records)
    future, skipped = item_counts(model, later)
    def loss(mass):
        return float(-(np.log(mass)*future).sum()/future.sum())
    return dict(train=len(records), test=len(later), items=int(future.sum()), skipped=skipped,
                baseline=loss(model.mass), pooled={k: loss(pooled_mass(model, counts, k)) for k in penalties})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--out', type=Path, default=Path('dist/aa71/fit'))
    cli.add_argument('--stop', type=int)
    cli.add_argument('--audit', action='store_true')
    args = cli.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    rows = sorted(rows, key=lambda t: t['stamp'])[:args.stop]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit:
        spans = [(100, 150), (150, 217), (217, 289), (289, 409)]
        checks = [compare(rows[:i], rows[i:j]) for i, j in spans if j <= len(rows)]
        (args.out/'likelihood.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
        print(checks)
    model = train(rows)
    model.save(args.out/'pooled_tier.npz')
    print(len(rows), model.through)
