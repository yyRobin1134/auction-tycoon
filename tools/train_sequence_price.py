"""Fit conditional item probabilities inside each oriented rectangle.

The next item in row-major order is a latent variable during inference.
Only the earlier training layouts supply true item identities and price bands.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.sequence_price import BOUNDARIES, neighbors
from auction_tycoon.tier_completion import SHAPES, position
from tools.tier_layouts import band
from tools.train_hidden_tail import default_data_dir, read
from tools.train_pooled_tier import descriptors, identity, train


DIMENSIONS = (4, 4, len(BOUNDARIES)+1, 4)


def counts(model, records):
    catalog = json.loads((Path(__file__).resolve().parents[1]/'auction_tycoon/catalog.json').read_bytes())
    ids = {identity(item): k for k, item in enumerate(catalog)}
    labels = np.zeros((*DIMENSIONS, len(model.items)))
    groups = neighbors(model.items)
    for t in records:
        tier = band(t['actual'])
        following = 0
        for offset, item in enumerate(sorted(t['items'], key=position, reverse=True)):
            idx = ids.get(identity(item))
            if idx is None:
                # A mismatched historical label breaks both neighboring links.
                following = None
                continue
            zone = min(3, position(item)//27)
            block = np.searchsorted(BOUNDARIES, offset, side='right')
            if following is not None:
                labels[tier, zone, block, following, idx] += 1
            following = groups[idx+1]
    if labels.sum() < .99*sum(len(t['items']) for t in records):
        raise ValueError('insufficient matched item transitions')
    return labels.reshape(-1, len(model.items))


def design(model):
    tier, zone, block, adjacent = np.indices(DIMENSIONS).reshape(4, -1)
    distance = np.array([0, 2, 5, 9, 14])[block]
    t, z = tier-1.5, zone-1.5
    near = 1./(1+distance*.35)
    far = distance >= 12
    x = [t, z, t*z, block == 1, block == 2, near, near*t, far, far*t]
    for group in (1, 2, 3):
        hit = adjacent == group
        x.extend([hit, hit*t, hit*far, hit*near])
    grade, _, _, price = model.items.T
    item = np.column_stack([descriptors(model)[0], grade <= 2, (grade >= 4) & (price <= 140000)])
    return np.column_stack(x), item, np.log(model.mass[tier, zone])


def fit(model, records, ridge=100.):
    if (not model.pooled or not np.isfinite(ridge) or ridge <= 0
            or len({r['stamp'] for r in records}) != len(records)
            or max(r['stamp'] for r in records) != model.through):
        raise ValueError('invalid sequence training data or cutoff')
    x, item, prior = design(model)
    labels = counts(model, records)
    take = labels.sum(1) > 0
    observed, features = labels[take], x[take]
    shapes = model.shapes
    one_hot = np.eye(len(SHAPES))[shapes]
    exposure = observed @ one_hot

    def objective(flat):
        coef = flat.reshape(x.shape[1], -1)
        scores = prior[take] + features @ coef @ item.T
        lp = scores - np.log(np.exp(scores) @ one_hot)[:, shapes]
        errors = np.exp(lp)*exposure[:, shapes] - observed
        loss = -(observed*lp).sum()+ridge*.5*(flat @ flat)
        grad = features.T @ (errors @ item)
        return loss, grad.ravel()+ridge*flat

    result = minimize(objective, np.zeros(x.shape[1]*item.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise ArithmeticError(result.message)
    scores = prior + x @ result.x.reshape(x.shape[1], -1) @ item.T
    for shape in range(len(SHAPES)):
        mask = shapes == shape
        scores[:, mask] -= logsumexp(scores[:, mask], axis=1, keepdims=True)
    # The original pooled draws already include the marginal probability.
    ratio = (scores-prior).reshape(*DIMENSIONS, -1)
    return dict(log_ratio=ratio.astype(np.float32), items=model.items, shapes=shapes, through=model.through)


def likelihood(model, params, later):
    """Diagnostic only. The rollout itself has no access to the settled band."""
    if any(t['stamp'] <= model.through for t in later):
        raise ValueError('overlap')
    labels = counts(model, later)
    prior = design(model)[2]
    corrected = prior + params['log_ratio'].reshape(prior.shape)
    def nll(lp):
        return float(-(labels*lp).sum()/labels.sum())
    return dict(boards=len(later), items=int(labels.sum()), pooled_nll=nll(prior), sequence_nll=nll(corrected))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--out', type=Path, default=Path('dist/aa73/fit'))
    cli.add_argument('--stop', type=int)
    args = cli.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    rows = sorted(rows, key=lambda t: t['stamp'])[:args.stop]
    model = train(rows)
    params = fit(model, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'sequence_price.npz', **params)
    print(dict(through=model.through, boards=len(rows), items=sum(len(t['items']) for t in rows),
               labels=int(counts(model, rows).sum())))
