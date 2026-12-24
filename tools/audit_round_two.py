"""Measure which extra clues would disambiguate ambiguous round-two boards.

All extra measurements use settlements and are counterfactual diagnostics.
They are never available to the estimate or to the recorder.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.board_balance import BoardBalance
from auction_tycoon.tier_completion import estimate, position
from tools.train_board_balance import load_models
from tools.evaluate_completion import card_available, summarize


def diagnostics(model, simulation, frame, record, base):
    slots = simulation['slots']
    totals = simulation['totals']
    grades, _, sizes, prices = np.vstack([np.zeros((1, 4)), model.sampler.items])[slots].transpose(2, 0, 1)
    logits = model.logits(simulation, frame)
    active = np.isfinite(logits)
    if not active.any():
        return {}
    # Nonzero noise floors guard against the finite candidate bank failing
    # to hit an exact price, even when it has the correct number of items.
    items = record['items']
    order = totals.argsort()
    results = {}

    def predict(name, simulated, value, scale):
        weights = logits - np.minimum(12., .5*((simulated-value)/scale)**2)
        weights = np.exp(weights-weights.max())
        weights /= weights.sum()
        ess = 1/float(weights @ weights)
        cdf = (weights[order]/totals[order].clip(1)).cumsum()
        median = totals[order[np.searchsorted(cdf, cdf[-1]/2)]]
        mix = min(1., ess/16) if ess >= 4 else 0.
        results[name] = round(base+mix*(median*1e6-base))

    predict('no_extra', 0., 0., 1.)
    for index, grade in [(3, 'A'), (4, 'S'), (5, 'Z')]:
        subset = [i for i in items if i['grade'] == grade]
        hit = grades == index
        predict(grade+'_count', hit.sum(1), len(subset), .32)
        predict(grade+'_cells', (sizes*hit).sum(1), sum(i['width']*i['height'] for i in subset), .6)
        predict(grade+'_total', (prices*hit).sum(1), sum(i['price'] for i in subset), 180_000.)
    predict('max_price', prices.max(1), max(i['price'] for i in items), 90_000.)
    predict('item_count', (grades > 0).sum(1), len(items), .6)
    predict('area', sizes.sum(1), sum(i['width']*i['height'] for i in items), .8)
    # No such card is assumed. Measure the information loss from invisible positions.
    seen = [position(i) for i in frame['board']]
    hidden = ~np.isin(simulation['anchors'], seen)
    predict('unobserved_subtotal', (prices*hidden).sum(1),
            sum(i['price'] for i in items if position(i) not in seen), 180_000.)
    predict('premium_subtotal', (prices*(grades >= 4)).sum(1),
            sum(i['price'] for i in items if i['grade'] in ('S', 'Z')), 180_000.)
    return results


def audit(rows, paths, seed):
    forecasts = []
    groups = []
    risk = []
    seen_stamps = set()
    for path in paths:
        sampler, sequence = load_models(path)
        with np.load(path/'board_balance.npz', allow_pickle=False) as archive:
            model = BoardBalance(sampler, sequence, archive)
        pairs = np.load(path/'pairs.npy', allow_pickle=False)
        metrics = json.loads((path/'metrics.json').read_bytes())
        if (metrics['comparison'] != 'AA73 to AA74' or metrics['seed'] != seed
                or metrics['through'] != model.through or metrics['samples'] != 4096):
            raise ValueError('wrong replay settings')
        start = next(j for j, t in enumerate(rows) if t['stamp'] == sampler.through)+1
        for t, pair in zip(rows[start:start+len(pairs)], pairs, strict=True):
            if t['stamp'] <= model.through or t['stamp'] in seen_stamps or t['actual'] != pair[0]:
                raise ValueError('overlap or inconsistent replay order')
            seen_stamps.add(t['stamp'])
            if t['rounds'] != 2:
                continue
            f = t['f']
            frame = dict(f, terminal_shadow=dict(f.get('terminal_shadow') or {}, aa68=int(pair[1])),
                         z_card_offered=card_available(t), fact_display_precision=t['meta'])
            simulation = {}
            sampled = estimate(sampler, frame, 4096, seed, simulation=simulation)
            base = pair[2]
            if pair[4]:
                previous = dict(sequence=frame['sequence'], samples=4096,
                                through=model.through, aa73=int(pair[1]))
                trial = model.estimate(previous, simulation, frame)
                if trial.get('aa74') != base:
                    raise ValueError('could not reproduce the original prediction')
                risk.append((trial['p_hidden_over_1m'], pair[6]))
            forecasts.append(diagnostics(model, simulation, frame, t, base) if sampled and pair[4] else {})
            groups.append(pair)

    y, old, candidate, early, applied, fraction, costly = np.asarray(groups).T
    changes = {}
    for name in sorted(set().union(*(p.keys() for p in forecasts))):
        predicted = np.array([p.get(name, b) for p, b in zip(forecasts, candidate)])
        changes[name] = round(float(100*abs(predicted/y-1).mean()), 3)
    result = dict(actual_replay=summarize(groups)['all'], counterfactual_mape=changes)
    if risk:
        expected, observed = np.asarray(risk).T
        result['hidden_over_1m'] = dict(n=len(risk), expected=round(float(expected.mean()), 5),
                                        actual=round(float(observed.mean()), 5),
                                        brier=round(float(((expected-observed)**2).mean()), 5))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('paths', nargs='+', type=Path)
    cli.add_argument('--seed', type=int, default=710)
    args = cli.parse_args()
    rows = sorted(json.loads(args.cache.read_bytes()), key=lambda t: t['stamp'])
    print(json.dumps(audit(rows, args.paths, args.seed), indent=2))
