"""Offline masked-layout training with item priors and numeric clue conditioning."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import encode, complete_mask, FACT_KEYS, spatial, load as frozen
from auction_tycoon.early_shadow import descriptor, vector, infer, adjust, stage_of
from tools.spatial_training import simulate, fit_features, truth_facts
from auction_tycoon.facts import clue_scope, question_metric
from auction_tycoon.spatial_price import coordinates, tail_trial
from tools.audit_layout_price import evaluate, dataset
from tools.train_self_play import load, default_data_dir, groups, arrays, score


def prior(records):
    # Zero is a wildcard in each axis. Price, second moment, area, and
    # frequency difference between cheap and expensive layouts.
    counts = np.zeros((4, 6, 7, 13, 6))
    for r in records:
        for j in r['items']:
            g, c, a, price = encode(j, True)
            v = price / 1e6
            counts[1+(j['row'] >= 4)+(j['row'] >= 6), g, c, a] += (
                1, v, v*v, a, r['actual'] >= 6500000, v >= .3)
    for axis in range(4):
        m = np.moveaxis(counts, axis, 0)
        m[0] = m[1:].sum(0)
    n = counts[..., :1]
    raw = counts[..., 1:]/np.maximum(n, 1)
    fallback = raw[0, :, 0, 0][None, :, None, None]
    def smooth(x, p, k):
        return (x[..., 1:] + k*p)/(x[..., :1]+k)
    area = smooth(counts[:1, :, :1, :], fallback, 4)
    combined = smooth(counts[:1], area, 2)
    by_zone = smooth(counts[:, :, :1, :1], fallback, 6)
    table = smooth(counts, combined, 5)
    table[..., 3] = (smooth(counts, .5*combined+.5*by_zone, 10)[..., 3]
                     - raw[0, 0, 0, 0, 3])
    return table


def tune(frames, base, sim, truth, cutoff):
    params = {}
    for stage in (2, 4):
        ids = [i for i in range(50, cutoff) if stage_of(frames[i]) == stage]
        def loss(pair):
            errors = [abs(adjust(base[i], sim[i], stage, *pair)/truth[i]-1) for i in ids]
            return sum(errors)
        params[stage] = min(((w, c) for w in (0., .25, .5, .75, 1.) for c in (.08, .15, .2)), key=loss)
    return params


def before_bid(frame, model, table):
    t = (frame or {}).get('terminal_shadow') or {}
    if not all(t.get(k) for k in ('aa57','aa60','aa60_sim')) or not frame.get('board'):
        return None
    sim = t['aa60_sim']/1e6
    quote = frame.get('rival_highest_seen') or 0
    point = coordinates(frame['board'], t['aa57'], quote, sim)
    old = t['aa60'] if t.get('aa60_cell_bounds') else tail_trial(
        frame['board'], t['aa60'], quote, sim, point[3])
    obs = vector(table, frame['board'], frame['facts'])
    return old/1e6, infer(model, obs, frame['facts']), stage_of(frame)


def train_folds(rows, frames, edges, repeats, seed, base):
    out = {}
    early = {}
    for start, stop in zip(edges, edges[1:]):
        past = rows[:start]
        table = prior(past)
        x, y = simulate(past, repeats, seed, describe=lambda v, c: descriptor(table, v, c))
        tests = [(vector(table, r['board'], r['facts']), r['facts']) for r in rows[start:stop]]
        for penalty, noise in ((.15, .4), (.6, .15), (.05, .1), (1.5, .4)):
            model = fit_features(past, x, y, repeats, penalty, noise)
            if penalty == .15 and start == edges[-2]:
                for i in range(start, stop):
                    result = before_bid(frames[i].get('prior'), model, table)
                    if result:
                        early[i] = result
            if penalty == .6:
                policy_model = model
            key = str(penalty)
            out.setdefault(key, np.zeros(len(rows)))[start:stop] = [infer(model, *t) for t in tests]
        for i in range(start, stop):
            feats, facts = tests[i-start]
            sim = experiments(policy_model, feats, facts, frames[i]['offers'], base[i], rows[i]['items'], seed+i)
            for name, value in sim.items():
                out.setdefault(name, np.zeros(len(rows)))[i] = value
        print(start, stop, len(y), flush=True)
    return out, early


def read_data():
    root = default_data_dir()
    rows = load(root)
    frames = []
    for r in rows:
        data = json.loads((root/'matches'/(r['stamp']+'.json')).read_bytes())
        f = data['final_snapshots'][-1]
        pre = next((s for s in reversed(data['final_snapshots'])
                    if s.get('own_clicks_before') == 0), None) if data.get('our_bids') else None
        frames.append(dict(f, metadata=data.get('fact_display_precision') or {},
                           prior=pre,
                           offers=offered_clues(data.get('clue_events', []), f['at'])))
    return rows, frames


def offered_clues(events, cutoff):
    def seconds(time):
        h, m, s = time.split(':')
        return int(h)*3600 + int(m)*60 + float(s)
    offers = set()
    for e in events:
        if not e.get('at') or (seconds(cutoff)-seconds(e['at'])) % 86400 > 900:
            continue
        for card in e['cards']:
            if card.get('status') != 'available':
                continue
            text = (card.get('text') or '').lower()
            scope = clue_scope(text)
            if scope:
                key = (*scope, question_metric(text))
                if key in FACT_KEYS:
                    offers.add(FACT_KEYS.index(key))
    return sorted(offers)


def condition(model, features, facts):
    z = np.r_[1., np.clip((features-model['mean'])/model['scale'], -4, 4)]
    known = {(f['scope'], f['group'], f['metric']): f['value'] for f in facts}
    ids = [i for i, k in enumerate(FACT_KEYS) if k in known]
    mu = z @ model['project']
    cov = model['cov'].copy()
    effects = model['effects'].copy()
    if ids:
        gain = np.linalg.solve(cov[np.ix_(ids, ids)], cov[ids]).T
        values = np.array([known[FACT_KEYS[i]] for i in ids])
        mu += gain @ (np.clip((values-model['center'][ids])/model['spread'][ids], -3, 3)-mu[ids])
        effects -= gain @ effects[ids]
        cov -= gain @ cov[ids]
    return mu, cov, effects, set(ids)


def select(cov, effects, candidates, budget):
    # Rank by conditional variance reduction before reading ANY simulated answer.
    cov, effects = cov.copy(), effects.copy()
    pool = sorted(candidates)
    picked = []
    while pool and len(picked) < budget:
        j = max(pool, key=lambda i: effects[i]**2/max(1e-8, cov[i,i]))
        if cov[j,j] <= 1e-8:
            break
        picked.append(j)
        pool.remove(j)
        gain = cov[:, j]/cov[j,j]
        effects -= gain*effects[j]
        cov -= np.outer(gain, cov[j])
    return picked


def experiments(model, features, facts, offers, base, items, seed):
    mu, cov, effects, known = condition(model, features, facts)
    pool = set(offers)-known
    chosen = select(cov, effects, pool, 4)
    random = np.random.default_rng(seed).permutation(sorted(pool)).tolist()
    # Stress only: unrestricted choice among partial clues. Exclude whole-board
    # averages and avoid collecting multiple grade subtotals that sum to truth.
    partial = {i for i, (scope, _, metric) in enumerate(FACT_KEYS)
               if scope != 'all' and metric != 'total'}-known
    best = select(cov, effects, partial, 8)
    answers = np.array(truth_facts(items))
    innovation = np.clip((answers-model['center'])/model['spread'], -3, 3)-mu
    out = {'available': len(pool)}
    for label, order in [('offered', chosen), ('random', random), ('free_choice', best)]:
        for n in (1, 2, 4, 8):
            if n == 8 and label != 'free_choice':
                continue
            ids = order[:n]
            correction = 0.
            if ids:
                correction = innovation[ids] @ np.linalg.solve(cov[np.ix_(ids, ids)], effects[ids])
            out[f'{label}_{n}'] = np.clip(base+correction, 3, 12) if ids else base
            out[f'{label}_{n}_standalone'] = np.clip(infer(model, features, facts)+correction, 3, 12)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=128)
    parser.add_argument('--seed', type=int, default=65)
    parser.add_argument('--out', type=Path, default=Path('dist/masked'))
    args = parser.parse_args()
    rows, frames = read_data()
    history = frozen()['history']
    if len(rows) <= len(history) or len(history) <= 156:
        parser.error('requires historical calibration and later matches')
    y, pred = evaluate(rows, frames, history)
    x = dataset(rows, frames, history)
    edges = [50, 80, 100, 121, 156, len(history), len(rows)]
    base = pred['aa61']
    out, early = train_folds(rows, frames, edges, args.repeats, args.seed, base)
    params = tune(frames, base, out['0.15'], y, len(history))
    out['round_adjusted'] = np.array([adjust(b, a, s, *params.get(s, (0.,0.)))
        for b,a,s in zip(base, out['0.15'], map(stage_of, frames))])
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out/'forecast.npz', x=x, y=y, base=base, current=pred['aa60'], **out)
    available = out.pop('available')
    report = dict(seed=args.seed, parameters=params, simulations=sum(edges[:-1])*args.repeats,
                  offers_per_game=float(available[50:].mean()), with_offers=int((available[50:]>0).sum()))
    if early:
        truth = y[list(early)]
        report['before_bid'] = dict(base=score(truth, np.array([e[0] for e in early.values()])),
            round_adjusted=score(truth, np.array([adjust(b,a,s,*params.get(s,(0.,0.)))
                                                   for b,a,s in early.values()])))
    for name, mask in dict(groups(arrays(rows)[0]), latest=np.arange(len(rows))>=len(history),
                           development=np.arange(len(rows))<len(history)).items():
        mask[:50] = False
        report[name] = {k: score(y[mask], p[mask]) for k, p in dict(out, base=base).items() if mask.any()}
        print(name, {k: report[name][k]['mape'] for k in ('base','round_adjusted','offered_4','free_choice_8_standalone') if k in report[name]})
    (args.out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
