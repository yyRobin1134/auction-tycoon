"""Fit a conditional logit on real and counterfactually masked round-two games."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.board_balance import FEATURES, board_features
from auction_tycoon.sequence_price import SequencePrice
from auction_tycoon.synthetic_shadow import CATEGORIES, GRADES, complete_mask
from auction_tycoon.tier_completion import Completion, with_placement
from tools.tier_layouts import masks, pack, remask
from tools.train_hidden_tail import read, default_data_dir


def eligible(t):
    return t['rounds'] == 2 and 0 < (t['f'].get('rival_highest_seen') or 0) <= 12_000_000


def synthetic(records, seed=741):
    """Transfer reveal masks, never answers. A different game supplies each bid."""
    rng = np.random.default_rng(seed)
    source = [t for t in records if eligible(t) and sum(complete_mask(t['f']['facts'])) == 2]
    if len(source) < 2:
        raise ValueError('need multiple round-two bid donors')
    truth = pack(source)
    closed = np.stack([complete_mask(t['f']['facts']) for t in source])
    opened = ~np.take_along_axis(closed, truth[:, :, 1]-1, axis=1) & (truth[:, :, 0] > 0)
    plan = rng.integers(len(source), size=len(records))
    visible, _ = remask(pack(records), opened[plan], masks(source)[plan], closed[plan], rng)
    for t, obs, index in zip(records, visible, plan):
        donors = sorted((u for u in source if u['stamp'] != t['stamp']),
                        key=lambda u: abs(t['actual']-u['actual']))[:8]
        donor = donors[rng.integers(len(donors))]
        board = []
        for g, c, w, h, price, pos in obs:
            if g or c or w or price:
                board.append(dict(row=int(pos//12), col=int(pos%12), width=int(w), height=int(h),
                                  cells=int(w*h), grade=GRADES[g-1] if g else None,
                                  category=CATEGORIES[c-1] if c else None, exact_price=int(price)))
        facts = [dict(scope='category', group=CATEGORIES[i], metric='complete', value=1)
                 for i in np.flatnonzero(closed[index])]
        yield t, dict(round_no=2, board=board, facts=facts,
                      rival_highest_seen=donor['f']['rival_highest_seen'])


def examples(sampler, sequence, records, samples=1024):
    if (not sampler.placement or sampler.through != sequence.through or not records
            or max(t['stamp'] for t in records) != sampler.through
            or len({t['stamp'] for t in records}) != len(records)):
        raise ValueError('invalid calibration cutoff or duplicate record')
    real = ((t, t['f']) for t in records if eligible(t))
    for group, frames in enumerate((real, synthetic(records))):
        for j, (record, frame) in enumerate(frames):
            simulation = {}
            result = sampler.complete(frame, samples, 743+group*101+j, simulation=simulation)
            if not np.isfinite(result).all() or result[5] < 4:
                continue
            slots = simulation['slots']
            logits = simulation['logits'] + sequence.correction(slots, simulation['anchors'])
            features = board_features(sampler.items, slots, frame['rival_highest_seen']/1e6)
            yield group, logits, features, simulation['totals'], record['actual']/1e6


def optimize(logits, features, totals, actual, ridge=100.):
    """Distill a soft target distribution over feasible candidates from each training label."""
    if (not np.isfinite(ridge) or ridge <= 0 or features.shape != (*logits.shape, FEATURES)
            or totals.shape != logits.shape or actual.shape != (len(logits),)
            or not np.isfinite(logits).any(1).all() or not np.isfinite(features).all()
            or not np.isfinite(actual).all() or not np.isfinite(totals).all() or not len(actual)):
        raise ValueError('invalid calibration data')
    # Do not force a unique layout. Multiple plausible completions can share a total.
    posterior = softmax(logits - .5*((totals-actual[:, None])/.65)**2, axis=1)
    target = np.einsum('ij,ijk->k', posterior, features)

    def objective(coef):
        adjusted = logits + features @ coef
        loss = logsumexp(adjusted, axis=1).sum() - target @ coef + .5*ridge*(coef @ coef)
        gradient = np.einsum('ij,ijk->k', softmax(adjusted, axis=1), features) - target
        return loss, gradient + ridge*coef

    result = minimize(objective, np.zeros(FEATURES), jac=True, method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(result.message)
    return result.x


def round_two_tilt(records):
    """First-order log density tilt from the unconditional prior to round two."""
    y = np.array([t['actual']/1e6 for t in records])
    early = np.array([t['rounds'] == 2 for t in records])
    if len(y) < 2 or not early.any() or not np.isfinite(y).all():
        raise ValueError('insufficient round-two history')
    # The derivative of the tilted mean at zero equals the variance.
    return float(np.clip((y[early].mean()-y.mean()) / max(1., y.var()), -.15, .15))


def fit(sampler, sequence, records, samples=1024):
    data = list(examples(sampler, sequence, records, samples))
    counts = np.bincount([example[0] for example in data], minlength=2)
    if not counts.all():
        raise ValueError('no real or simulated round-two games')
    _, *columns = zip(*data)
    arrays = [np.asarray(c, dtype=float) for c in columns]
    coef = optimize(*arrays)
    return dict(through=sampler.through, coef=coef, items=sampler.items, shapes=sampler.shapes,
                real=int(counts[0]), simulated=int(counts[1]), samples=samples, tilt=round_two_tilt(records))


def load_models(folder):
    with np.load(folder/'pooled_tier.npz', allow_pickle=False) as saved:
        model = Completion(saved)
    with np.load(folder/'placement.npz', allow_pickle=False) as saved:
        sampler = with_placement(model, saved)
    with np.load(folder/'sequence_price.npz', allow_pickle=False) as saved:
        sequence = SequencePrice(model, saved)
    return sampler, sequence


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--models', type=Path, default=Path('auction_tycoon'))
    cli.add_argument('--out', type=Path, default=Path('dist/aa74/fit'))
    args = cli.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    sampler, sequence = load_models(args.models)
    earlier = sorted((t for t in rows if t['stamp'] <= sampler.through), key=lambda t: t['stamp'])
    params = fit(sampler, sequence, earlier)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/'board_balance.npz', **params)
    print({key: params[key] for key in ('through', 'real', 'simulated', 'samples')})
