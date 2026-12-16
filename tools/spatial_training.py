"""Replay correlated visibility masks without changing layout identities or total."""
import numpy as np
from auction_tycoon.spatial_price import spatial, encode, complete_mask
from tools.auction_boxes import validate_layout


def simulate(records, repeats, seed, *, describe=spatial, on_mask=None):
    rng = np.random.default_rng(seed)
    width = max(len(r['items']) for r in records)
    truth = np.zeros((len(records), width, 5), dtype=int)
    masks = np.zeros_like(truth[:, :, :4])
    for i, r in enumerate(records):
        validate_layout(r['items'])
        if sum(j['price'] for j in r['items']) != r['actual']:
            raise ValueError('unreconciled record')
        seen = {(j['row'], j['col']): j for j in r['board']}
        for k, j in enumerate(r['items']):
            truth[i, k] = (*encode(j, True), j['row'])
            hit = seen.get((j['row'], j['col']))
            if hit:
                masks[i, k] = np.asarray(encode(hit)) > 0
    complete = np.stack([complete_mask(r['facts']) for r in records])
    closed = np.take_along_axis(complete, truth[:, :, 1]-1, axis=1)
    valid = truth[:, :, 0] > 0
    # Transfer a whole plan, preserving the number of complete categories
    # and the joint visibility of grade, category, size and icon.
    batches = []
    for start in range(0, repeats, 12):
        ids = np.tile(np.arange(len(records)), min(12, repeats-start))
        plans = rng.permutation(ids)
        visible = truth[ids]
        required = np.take_along_axis(complete[plans], visible[:, :, 1]-1, axis=1)
        mapped = np.zeros_like(visible[:, :, :4])
        for full in (False, True):
            source = (closed[plans] == full) & valid[plans]
            dest = (required == full) & valid[ids]
            rank = np.argsort(np.argsort(rng.random(dest.shape) + ~dest, axis=1), axis=1)
            idx = (rank * source.sum(1)[:, None] / np.maximum(1, dest.sum(1)[:, None])).astype(int)
            order = np.argsort(rng.random(source.shape) + ~source, axis=1)
            slots = np.take_along_axis(order, idx.clip(0, width-1), axis=1)
            keep = dest & source.any(1)[:, None]
            mapped[keep] = masks[plans[:, None], slots][keep]
            if full:
                mapped[dest, :3] = 1
        visible[:, :, :4] *= mapped
        batches.append(describe(visible, complete[plans]))
        if on_mask is not None:
            # Keep learning targets out of the observation features.
            unseen = ~visible[:,:,:4].any(2) & valid[ids]
            on_mask(plans, (truth[ids,:,3]*unseen).sum(1))
    return np.vstack(batches), np.tile([r['actual'] for r in records], repeats)


def truth_facts(items):
    from auction_tycoon.spatial_price import FACT_KEYS
    result = []
    for scope, group, metric in FACT_KEYS:
        subset = [j for j in items if scope == 'all' or
                  (str(j['width'] * j['height']) if scope == 'size' else j[scope]) == group]
        count = len(subset)
        cells = sum(j['width'] * j['height'] for j in subset)
        total = sum(j['price'] for j in subset)
        result.append(dict(count=count, cells=cells, total=total, per_cell=total / max(cells, 1),
                           per_item=total / max(count, 1))[metric])
    return result


def train(records, repeats=128, seed=60):
    if repeats < 1 or not records:
        raise ValueError('positive repeats and reconciled layouts required')
    x, y = simulate(records, repeats, seed)
    return fit_features(records, x, y, repeats)


def fit_features(records, x, y, repeats, penalty=.15, noise=.4):
    t = np.array([truth_facts(r['items']) for r in records])
    mean, scale = x.mean(0), np.maximum(.1, x.std(0))
    center, spread = t.mean(0), np.maximum(.1, t.std(0))
    u = np.column_stack([np.ones(len(y)), np.clip((x - mean) / scale, -4, 4)])
    v = np.tile(np.clip((t - center) / spread, -3, 3), (repeats, 1))
    # Schur complement: deploy one shared model for arbitrary subsets of clues.
    gram = u.T @ u / len(y) + np.diag([0.] + [penalty] * x.shape[1])
    cross = u.T @ v / len(y)
    coef = np.linalg.solve(gram, u.T @ (y / 1e6) / len(y))
    project = np.linalg.solve(gram, cross)
    cov = v.T @ v / len(y) + noise * np.eye(v.shape[1]) - cross.T @ project
    effects = v.T @ (y / 1e6) / len(y) - cross.T @ coef
    return dict(mean=mean, scale=scale, center=center, spread=spread, coef=coef,
                project=project, cov=cov, effects=effects)
