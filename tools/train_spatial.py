"""Offline development replay and export. Never replace installed assets here."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import estimate, coordinates, calibrate, unit_bounds, trusted_bounds
from tools.spatial_training import train
from tools.train_self_play import load, reference, arrays, groups, score, default_data_dir


def point(model, r, base):
    return coordinates(r['board'], base, r['quote'], estimate(model, r['board'], r['facts']))


def forecast(history, point, frame, metadata):
    base = point[0] * 1e6
    pred = calibrate(history, point) * 1e6 if 0 < point[1] <= 12 else base
    bounds = unit_bounds(frame['board'], frame['facts'], metadata, frame.get('screen_sequence'))
    if trusted_bounds(bounds, base):
        pred = min(bounds[1], max(bounds[0], pred))
    return pred


def evaluate(rows, base, repeats, seed):
    warm = 50
    if len(rows) <= warm:
        raise ValueError('need more than 50 matched layouts')
    x, y = arrays(rows)
    history = np.zeros((len(rows), 5))
    history[:, 4] = y / 1e6
    # Cross-fit the warmup pool. It is never counted in reported scores.
    for test in np.array_split(np.arange(warm), 5):
        model = train([r for i, r in enumerate(rows[:warm]) if i not in test], repeats, seed)
        for i in test:
            history[i, :4] = point(model, rows[i], base[i])
    predictions = base.copy()
    before = []
    dates = np.array([r['stamp'] for r in rows])
    edges = sorted({warm, len(rows), *range(80, min(121, len(rows)), 20),
                    *(int(np.searchsorted(dates, date)) for date in ('20261214', '20261214_085200')
                      if date > dates[warm])})
    for start, end in zip(edges, edges[1:]):
        model = train(rows[:start], repeats, seed)
        for i in range(start, end):
            r = rows[i]
            history[i, :4] = point(model, r, base[i])
            history_pool = history[:start]
            history_pool = history_pool[(history_pool[:, 1] > 0) & (history_pool[:, 1] <= 12)]
            predictions[i] = forecast(history_pool, history[i, :4], r, r['metadata'])
            early = r.get('early')
            if early:
                b = early['terminal_shadow']['aa57']
                q = early.get('rival_highest_seen') or 0
                p = point(model, dict(early, quote=q), b)
                corrected = forecast(history_pool, p, early, r['metadata'])
                before.append((y[i], b, corrected))
    scores = {}
    for name, mask in dict(groups(x), recent=dates >= '20261214',
                           latest=dates >= '20261214_085200').items():
        mask[:warm] = False
        if not mask.any():
            continue
        scores[name] = {key: score(y[mask], arr[mask]) for key, arr in
                        [('aa57', base), ('sim', history[:, 2]*1e6), ('aa60', predictions)]}
    if before:
        truth, b, pred = np.array(before).T
        scores['before_bid'] = dict(aa57=score(truth, b), aa60=score(truth, pred))
    return scores, predictions, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--out', type=Path, default=Path('dist/spatial'))
    parser.add_argument('--repeats', type=int, default=128)
    parser.add_argument('--seed', type=int, default=60)
    parser.add_argument('--through', default='20261214_104811')
    args = parser.parse_args()
    rows = [r for r in load(args.data) if r['stamp'] <= args.through]
    base = reference(rows, args.data)
    if not (base > 0).all():
        raise ValueError('missing aa57 observations or review/aa57.json')
    for r in rows:
        data = json.loads((args.data / 'matches' / (r['stamp'] + '.json')).read_bytes())
        frames = data['final_snapshots']
        r['screen_sequence'] = frames[-1].get('screen_sequence')
        r['metadata'] = data.get('fact_display_precision') or {}
        r['quote'] = frames[-1].get('rival_highest_seen') or 0
        r['early'] = next((f for f in reversed(frames) if f.get('own_clicks_before') == 0
                           and (f.get('terminal_shadow') or {}).get('aa57') and f['board']), None) if data.get('our_bids') else None
    scores, predictions, history = evaluate(rows, base, args.repeats, args.seed)
    model = train(rows, args.repeats, args.seed)
    model['history'] = history[(history[:, 1] > 0) & (history[:, 1] <= 12)]
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / 'spatial_model.json').write_text(json.dumps(
        {k: v.round(9).tolist() for k, v in model.items()}, allow_nan=False, separators=(',', ':')), encoding='utf8')
    report = dict(scores=scores, layouts=len(rows), repeats=args.repeats, seed=args.seed,
                  rows=[dict(stamp=r['stamp'], actual=r['actual'], aa57=int(b), aa60=round(p))
                        for r, b, p in zip(rows[50:], base[50:], predictions[50:])])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    for name, result in scores.items():
        print(name, result)


if __name__ == '__main__':
    main()
