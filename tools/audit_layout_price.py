"""Forward-only price models. Compare recorded estimates and board-order signals."""
from pathlib import Path
import sys
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_spatial import forecast
from tools.train_self_play import load, default_data_dir, score, arrays, groups
from auction_tycoon.spatial_price import load as spatial, coordinates, tail_trial, trusted_bounds, unit_bounds


def features(board, point):
    b, q, s, tail = point
    ranked = sorted(board, key=lambda j: (j['row'], j['col']), reverse=True)
    known = [j for j in ranked if j.get('grade')]
    signal = np.array([1 if j['grade'] in 'ASZ' else -1 for j in known])
    weights = .5 ** (np.arange(len(signal))/2)
    end = (weights @ signal)/(1+weights.sum())
    core = [b, q, s, tail, end]
    order = []
    for start in (0, 4, 6, 7, 8):
        zone = [j for j in known if j['row'] >= start]
        for grades in ('BC', 'A', 'SZ'):
            subset = [j for j in zone if j['grade'] in grades]
            order.extend([len(subset), sum((j.get('cells') or 0) in (1, 2) for j in subset)])
    return core + order


def price_table(records):
    from auction_tycoon.synthetic_shadow import encode
    sums = np.zeros((6, 7, 145))
    counts = np.zeros_like(sums)
    for r in records:
        for j in r['items']:
            g, c, size, price = encode(j, True)
            for group in (0, c):
                for area in (0, size):
                    sums[g, group, area] += price/1e6
                    counts[g, group, area] += 1
    grade = sums[:, 0, 0]/np.maximum(1, counts[:, 0, 0])
    coarse = (sums[:, 0] + grade[:, None]*3)/(counts[:, 0]+3)
    return (sums + coarse[:, None, :]*2)/(counts+2)


def density_features(board, table):
    from auction_tycoon.synthetic_shadow import encode
    items = sorted(board, key=lambda j: (j['row'], j['col']), reverse=True)
    known = [j for j in items if j.get('grade') or j.get('exact_price')]
    out = []
    for zone in (known, [j for j in known if j['row'] >= 5], known[:5]):
        subtotal = cells = premium = 0
        for j in zone:
            g, c, size, price = encode(j)
            v = price/1e6 if price else table[g, c, min(size, 144)]
            subtotal += v
            cells += size or 3
            premium += v >= .3
        out.extend([subtotal, (subtotal+.7)/(cells+10)*100,
                    (subtotal+.45)/(len(zone)+3)*30, premium])
    return out


def fit_predict(x, y, query, penalty, width):
    mean, scale = x.mean(0), np.maximum(x.std(0), .2)
    def transform(v):
        z = np.clip((v-mean)/scale, -3, 3)
        if width:
            z[:, 5:] *= width
        else:
            z = z[:, :5]
        return z
    z, test = transform(x), transform(query)
    # Inverse-price weighted robust regression in millions of coins.
    design = np.column_stack((np.ones(len(y)), z))
    reg = np.diag([0.] + [penalty]*z.shape[1])
    w = np.ones(len(y))
    for _ in range(12):
        a = design.T*w
        coef = np.linalg.solve(a@design+reg, a@y)
        w = (6/y)/np.hypot(design@coef-y, .35)
    return np.clip(coef[0]+test@coef[1:], 3., 12.)


def dataset(rows, frames, history):
    n = len(history)
    if not np.array_equal(history[:, 4], np.array([r['actual'] for r in rows[:n]])/1e6):
        raise ValueError('history does not match ordered data')
    points = list(history[:, :4])
    for r, f in zip(rows[n:], frames[n:]):
        t = f['terminal_shadow']
        points.append(coordinates(r['board'], t['aa57'], f['rival_highest_seen'], t['aa60_sim']/1e6))
    return np.stack([features(r['board'], p) for r, p in zip(rows, points)])


def evaluate(rows, frames, history):
    x = dataset(rows, frames, history)
    y = np.array([r['actual'] for r in rows])/1e6
    dates = np.array([r['stamp'] for r in rows])
    edges = sorted({50, 80, 100, 120, len(history), len(rows),
                    *(int(np.searchsorted(dates, day)) for day in ('20261214', '20261214_085200'))})
    preds = {'aa57': x[:, 0].copy(), 'aa60': np.zeros(len(rows)), 'aa61': np.zeros(len(rows))}
    for start, stop in zip(edges, edges[1:]):
        for i in range(start, stop):
            b, q, sim, tail = x[i, :4]
            frame = frames[i]
            if i < len(history):
                metadata = frame.get('metadata', {})
                p = forecast(history[:start], x[i, :4], frame, metadata)/1e6
                bounds = trusted_bounds(unit_bounds(frame['board'], frame['facts'], metadata,
                                                    frame.get('screen_sequence')), b*1e6)
            else:
                p = frame['terminal_shadow']['aa60']/1e6
                bounds = frame['terminal_shadow'].get('aa60_cell_bounds')
            preds['aa60'][i] = p
            preds['aa61'][i] = (p if bounds
                                else tail_trial(rows[i]['board'], p*1e6, q*1e6, sim, tail)/1e6)
        # Use only past settlement labels to price observed item patterns.
        table = price_table(rows[:start])
        density = np.array([density_features(r['board'], table) for r in rows[:stop]])
        combined = np.column_stack((x[:stop, :5], density))
        for strength in (.25, .5, 1):
            name = f'density_{strength}'
            preds.setdefault(name, np.zeros(len(y)))[start:stop] = fit_predict(
                combined[:start], y[:start], combined[start:stop], 10, strength)
        for penalty in (2, 10, 40):
            for width in (0, .25, .5, 1):
                name = f'order_{penalty}_{width}'
                preds.setdefault(name, np.zeros(len(y)))[start:stop] = fit_predict(
                    x[:start], y[:start], x[start:stop], penalty, width)
    return y, preds


def main():
    root = default_data_dir()
    rows = load(root)
    frames = []
    for r in rows:
        data = json.loads((root/'matches'/(r['stamp']+'.json')).read_bytes())
        frames.append(dict(data['final_snapshots'][-1], metadata=data.get('fact_display_precision') or {}))
    history = spatial()['history']
    y, preds = evaluate(rows, frames, history)
    dev = slice(50, len(history))
    best = min(preds, key=lambda k: np.mean(abs(preds[k][dev]/y[dev]-1)))
    print('selected', best)
    report = {'selected': best}
    for name, mask in dict(groups(arrays(rows)[0]), latest=np.arange(len(rows))>=len(history),
                           development=np.arange(len(rows))<len(history)).items():
        mask[:50] = False
        report[name] = {k: score(y[mask], p[mask]) for k, p in preds.items() if mask.any()}
        print(name, {k: report[name][k]['mape'] for k in ('aa57', 'aa60', 'aa61', best) if k in report[name]})
    Path('dist/layout_price.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
