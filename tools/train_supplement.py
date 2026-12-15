"""Paired continuation experiments from the first eligible snapshot per match.
Freeze own evidence, randomize rival private clues and reactions. No live actions.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.strategy import supplemental_quote, BID_STEP, MAX_FINAL_BIDS
from tools.auction_arena import _scenario, _RIVALS, settle
from tools.auction_boxes import Generator
from tools.auction_skills import generate
from tools.audit_supplement import candidate_frames, spatial, train, load, default_data_dir
from tools.train_role_play import estimates

START = '20261214_085200'
SPLIT = '20261214_163637'
POLICIES = [(0, 0)] + [(w, k) for k in (1, 2, 3) for w in (1, 2)]


class FixedLayout(Generator):
    def draw(self, index, n, rng):
        return super().draw(index, n, rng, replace_rate=0)


def ceiling(frame, profit):
    # Recheck every price step with production guards and no later evidence.
    price = frame['highest']
    while True:
        target = supplemental_quote(dict(frame, highest=price, rival_highest_seen=price), profit)
        if not target:
            return price
        price = target


def continuation(frame, cap, costs, rival_caps, scenario, window, limit):
    n = len(costs)
    _, _, windows, order, latency, _, _ = scenario
    rows = np.arange(n)
    leader = np.ones(n, dtype=int)
    price = np.full(n, frame['highest'])
    caps = np.column_stack((np.full(n, cap), rival_caps))
    windows = np.column_stack((np.full(n, window), windows))
    clock = np.full(n, frame['seconds'])
    bids = np.zeros((n, 4), dtype=int)
    bids[:, 1] = 1  # Unknown rival history, assume only the leading offer was spent.
    quota = np.array([max(0, min(3, limit, frame['remaining'] - 1))] + [MAX_FINAL_BIDS]*3)
    for priority, delays in zip(order, latency):
        if not (clock > 0).any():
            break
        active = (clock > 0) & (clock <= 3)
        ready = delays < np.where(clock[:, None] == 1, .72, .96)
        willing = (ready & active[:, None] & (clock[:, None] <= windows)
                   & (leader[:, None] != np.arange(4)) & (bids < quota)
                   & (price[:, None] + BID_STEP <= caps))
        # One accepted bid per tick. Stale drafts must wait for a new quote.
        race = np.take_along_axis(willing, priority, axis=1)
        act = race.any(axis=1)
        seat = priority[rows, race.argmax(axis=1)]
        leader[act] = seat[act]
        price[act] += BID_STEP
        bids[act, seat[act]] += 1
        clock = np.where(act, 3, clock - 1)
    if (clock > 0).any():
        raise RuntimeError('unfinished auction')
    return price, leader, bids[:, 0]


def experiment(record, frame, profit, models, n, seed, factors, policies):
    batch = generate(FixedLayout([record]), n, seed)
    assert np.all(batch.values == record['actual'])
    batch.costs[:, 0] = frame['spend']
    scenario = _scenario(n, seed+1, _RIVALS)
    mult, reserve = scenario[:2]
    rival = estimates(models, batch)[:, 1:] * mult
    cap = ceiling(frame, profit)
    results = {}
    for factor in factors:
        for w, k in policies:
            price, leader, bids = continuation(frame, cap, batch.costs, rival*factor-reserve,
                                                scenario, w, k)
            won = leader == 0
            net = settle(batch.values, price, batch.costs[:, 0], won,
                         batch.costs[np.arange(n), leader])
            if not w:
                baseline = net
            delta = net - baseline
            results[f'{factor}/{w}/{k}'] = dict(gain=float(delta.mean()),
                downside=float(np.maximum(-delta, 0).mean()), bids=float(bids.mean()),
                win=float(won.mean()), loss=float((won & (net < 0)).mean()))
    return dict(stamp=record['stamp'], quote=frame['highest'], cap=cap, results=results)


def aggregate(rows, count):
    if not rows:
        raise ValueError('no eligible layouts')
    return {key: {m: sum(r['results'][key][m] for r in rows)/count for m in metrics}
            for key, metrics in rows[0]['results'].items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--games', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=64)
    args = parser.parse_args()
    model = json.loads((args.run/'model.json').read_bytes())
    records = load(args.data)
    past = [r for r in records if r['stamp'] < START]
    if model['trained_on'] != [r['stamp'] for r in records if r['stamp'] < SPLIT]:
        parser.error('role model must use only the pre-split layouts')
    frozen = train(past, 128, 60)
    history = spatial()['history'][:len(past)]
    report = dict(seed=args.seed, simulations_per_layout=args.games, split=SPLIT)
    comparisons = POLICIES
    for phase in ('train', 'test'):
        training = phase == 'train'
        subset = [r for r in records if r['stamp'] >= START and (r['stamp'] < SPLIT) == training]
        results = []
        for i, r in enumerate(subset):
            data = json.loads((args.data/'matches'/(r['stamp']+'.json')).read_bytes())
            frames = candidate_frames(data, frozen if training else None, history)
            frame = next((f for f, target in frames if target), None)
            if frame is None:
                continue
            results.append(experiment(r, frame, data['limits']['profit'], model['models'],
                args.games, args.seed+2*i+(0 if training else 100000),
                [1.] if training else [.9, 1., 1.1], comparisons))
        scores = aggregate(results, len(subset))
        if training:
            def objective(policy):
                s = scores['1.0/%d/%d' % policy]
                return s['gain'] - 2*s['downside']
            chosen = max(POLICIES, key=objective)
            report['chosen_window_limit'] = chosen
            comparisons = list(dict.fromkeys([(0, 0), (1, 3), chosen]))
        report[phase] = dict(layouts=len(subset), eligible=results, per_game=scores)
        print(phase, len(subset), len(results), chosen, {k:round(v['gain']) for k,v in scores.items()})
    (args.run/'supplement.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
