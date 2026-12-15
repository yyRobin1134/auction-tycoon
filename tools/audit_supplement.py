"""Fixed rival replay. Only measures opportunities, not guaranteed executions."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import load as spatial, estimate, coordinates, calibrate
from auction_tycoon.strategy import supplemental_quote
from tools.train_self_play import default_data_dir, load
from tools.spatial_training import train


def candidate_frames(data, model=None, history=None):
    if data['limits'].get('bid_limit'):
        return
    cache = {}
    for f in data['final_snapshots']:
        trial = f.get('terminal_shadow') or {}
        if model is not None and trial.get('aa57') and f.get('rival_highest_seen') and f.get('board'):
            key = str((f['board'], f['facts']))
            if key not in cache:
                cache[key] = estimate(model, f['board'], f['facts'])
            sim = cache[key]
            point = coordinates(f['board'], trial['aa57'], f['rival_highest_seen'], sim)
            f = dict(f, terminal_shadow=dict(aa60_sim=round(sim*1e6),
                                             aa60=round(calibrate(history, point)*1e6)))
        target = supplemental_quote(f, data['limits']['profit'])
        if 'risk_prediction' in f and f.get('supplemental_candidate') != target:
            target = None
        yield f, target


def opportunities(data, model=None, history=None, *, seconds=1, require_ready=False):
    previous = None
    attempts = []
    for f, target in candidate_frames(data, model, history):
        if require_ready and not (f.get('supplemental_ready') or
                                  ('risk_prediction' not in f and f.get('confirm_visible') and f.get('draft') == target)):
            target = None
        if (target and previous == target and f['seconds'] <= seconds and len(attempts) < 3
                and f['remaining'] - len(attempts) >= 2 and (not attempts or attempts[-1] < target)):
            attempts.append(target)
        previous = target
    return attempts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--seconds', type=int, choices=(1, 2), default=1)
    parser.add_argument('--require-ready', action='store_true')
    args = parser.parse_args()
    rows = load(args.data)
    past = [r for r in rows if r['stamp'] < '20261214_085200']
    model = train(past, 128, 60)
    history = spatial()['history'][:len(past)]
    for start, end, frozen in [('20261214_085200', '20261214_163637', model),
                               ('20261214_163637', '20261214_184617', None),
                               ('20261214_184617', '99999999', None)]:
        actions, gains, count = [], [], 0
        for r in rows:
            if not start <= r['stamp'] < end:
                continue
            data = json.loads((args.data / 'matches' / (r['stamp'] + '.json')).read_bytes())
            count += 1
            bids = opportunities(data, frozen, history, seconds=args.seconds, require_ready=args.require_ready)
            if not bids:
                continue
            actions.append((r['stamp'], bids))
            if r['outcome'] == 'won' or bids[-1] <= (r['rival'] or 0):
                continue
            gains.append(r['actual'] - bids[-1] - r['cost'] - data['settlement']['own_pnl'])
        print(start, count, actions, gains)


if __name__ == '__main__':
    main()
