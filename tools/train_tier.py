"""Train on earlier reconstructed boards, score later live frames only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.tier_network import features, outputs, posterior
from auction_tycoon.hidden_tail import infer
from auction_tycoon.spatial_price import packed_trial
from tools.train_hidden_tail import read, default_data_dir
from tools.spatial_training import truth_facts
from tools.tier_layouts import simulate_layouts, training_batches, pack, band


def priors(rows):
    counts = np.zeros((5, 6, 7, 5, 5, 4, 4))
    truth = pack(rows)
    for layout, t in zip(truth, rows):
        for g, c, w, h, p, pos in layout:
            if g:
                counts[1+min(3, pos//27), g, c, w, h, band(t['actual'])] += (
                    1, p/1e6, w*h, (p/1e6)**2)
    # Marginalize over unseen attributes, smoothing local prices toward global ones.
    for axis in range(5):
        a = np.moveaxis(counts, axis, 0)
        a[0] = a[1:].sum(0)
    sums = counts.sum(-2)
    fallback = sums[0, :, 0, 0, 0][None, :, None, None, None, :]
    base = fallback[..., 1:] / fallback[..., :1].clip(1)
    avg = (sums[:1, ..., 1:] + base*2) / (sums[:1, ..., :1]+2)
    moments = (sums[..., 1:] + avg*5) / (sums[..., :1]+5)
    moments[..., 2] = (moments[..., 2] - moments[..., 0]**2).clip(0)
    n = counts[..., 0]
    means = (counts[..., 1] + 4*moments[..., :1])/(n+4)
    prior = n[:, :1, :1, :1, :1]
    prior = prior / prior.sum(-1, keepdims=True).clip(1)
    evidence = np.log((n+12*prior)/(n.sum(-1, keepdims=True)+12)/prior.clip(.001)+1e-8)
    f = np.array([truth_facts(t['items']) for t in rows])
    return dict(table=np.concatenate([moments, means, evidence.clip(-1.5, 1.5)], axis=-1),
                center=f.mean(0), scale=f.std(0).clip(.1))


def fitnet(x, values, hidden, seed, epochs=10):
    rng = np.random.default_rng(seed)
    mu, sd = x.mean(0), x.std(0).clip(.15)
    x = np.column_stack([np.ones(len(x)), ((x-mu)/sd).clip(-4, 4)])
    weights = [rng.normal(0, .045, (x.shape[1], 64)), rng.normal(0, .03, (64, 12))]
    mom = [w*0 for w in weights]
    var = [w*0 for w in weights]
    t = 0
    target = np.column_stack([hidden, values-hidden])/6
    labels = np.eye(9)[(values.astype(int)-3).clip(0, 8)]
    for _ in range(epochs):
        index = rng.permutation(len(x))
        for start in range(0, len(x), 384):
            j = index[start:start+384]
            h = np.tanh(x[j] @ weights[0])
            raw = h @ weights[1]
            probs, price, parts = outputs(raw)
            ratio = price/values[j]
            g = np.column_stack([.13*(probs-labels[j]),
                                 .55*np.log(ratio)+.22*ratio*(ratio-1)/np.hypot(.09, ratio-1),
                                 (parts/6-target[j])]) / len(j)
            grads = [x[j].T @ ((g @ weights[1].T)*(1-h*h)), h.T @ g]
            t += 1
            for k, d in enumerate(grads):
                d += .0012 * weights[k]
                mom[k] = .9*mom[k] + .1*d
                var[k] = .99*var[k] + .01*d*d
                weights[k] -= .003*np.sqrt(1-.99**t)/(1-.9**t)*mom[k]/(np.sqrt(var[k])+1e-7)
    return dict(mu=mu, sd=sd, w=weights[0], v=weights[1])


def train(rows, count, n, nets, seed=70):
    meta = priors(rows)
    models = []
    for j in range(nets):
        s = seed + j
        generated = simulate_layouts(rows, count, s)
        data = []
        for batch in training_batches(rows, generated, n, s):
            data.append((features(meta, *batch[:5]), batch[5]/1e6, batch[6]/1e6))
        x, values, hidden = map(np.concatenate, zip(*data))
        models.append(fitnet(x, values, hidden, s))
        print('fit', j+1, len(x), 'draws', len(generated), flush=True)
    return dict(**meta, **{k: np.stack([m[k] for m in models]) for k in models[0]},
                trained_through=max(t['stamp'] for t in rows))


def evaluate(model, base_model, rows):
    out = []
    for t in rows:
        if t['stamp'] <= max(str(m['trained_through']) for m in (model, base_model)):
            raise ValueError('overlap')
        f = t['f']
        shadow = f.get('terminal_shadow') or {}
        base = shadow.get('aa63') or packed_trial(f, t['meta'])
        if not base:
            raise ValueError('missing baseline')
        f = dict(f, terminal_shadow=dict(shadow, aa63=base))
        old = infer(base_model, f).get('aa68', base)
        prob, direct, parts = posterior(model, f)
        out.append([t['actual']/1e6, old/1e6, t['rounds'] < 4, f['rival_highest_seen']/1e6,
                    bool(shadow.get('aa60_cell_bounds')), direct, *parts, *prob])
    return np.array(out)


def report(data):
    y, old, early, q, fixed, direct, hidden, seen = data[:, :8].T
    prob = data[:, 8:]
    centers = np.arange(3.5, 12, 1.)
    weights = prob/centers
    median = np.array([np.interp(.5*w.sum(), w.cumsum()-.5*w, centers) for w in weights])
    for name, pred in [('aa68', old), ('direct', direct), ('parts', hidden+seen),
                       ('mean', prob@centers), ('median', median)]:
        p = np.where(fixed, old, pred)
        err = abs(p/y-1)
        print(name, [round(100*err[m].mean(), 3) for m in (y > 0, early == 1, early == 0)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('dist/tier70'))
    parser.add_argument('--count', type=int, default=1200)
    parser.add_argument('--n', type=int, default=32768)
    parser.add_argument('--nets', type=int, default=4)
    parser.add_argument('--stop', type=int)
    args = parser.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    rows = sorted(rows, key=lambda t: t['stamp'])[:args.stop]
    with np.load(args.base, allow_pickle=False) as saved:
        base_model = dict(saved)
    split = sum(t['stamp'] <= str(base_model['trained_through']) for t in rows)
    model = train(rows[:split], args.count, args.n, args.nets)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'tier.npz', **model)
    if split < len(rows):
        result = evaluate(model, base_model, rows[split:])
        np.save(args.out/'scores.npy', result)
        report(result)
