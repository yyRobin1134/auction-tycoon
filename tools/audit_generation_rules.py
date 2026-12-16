"""Test candidate rich-room generators. Only live_counts uses pre-settlement inputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auction_tycoon.tier_completion import SHAPES, MASKS, position

GRADES = 'CBASZ'


def options(holes):
    pos = (holes & -holes).bit_length() - 1
    legal = [k for k, mask in enumerate(MASKS[pos]) if mask and holes & mask == mask]
    return pos, legal


def replay(items):
    """One possible placement order, conditional on knowing the final area."""
    area = sum(i['width'] * i['height'] for i in items)
    if not 0 < area <= 120:
        raise ValueError('invalid area')
    holes = (1 << area) - 1
    for i in sorted(items, key=position):
        pos, legal = options(holes)
        k = SHAPES.index((i['width'], i['height']))
        if not (0 <= i['col'] < 12 and position(i) == pos and k in legal):
            raise ValueError('layout is not a packed prefix')
        yield legal, k
        holes ^= MASKS[pos][k]


def choices(rows):
    counts = defaultdict(lambda: np.zeros(len(SHAPES)))
    for t in rows:
        for legal, k in replay(t['items']):
            counts[tuple(legal)][k] += 1
    mask = np.array([[int(k in key) for k in range(len(SHAPES))] for key in counts])
    return mask, np.array(list(counts.values()))


def fit(rows):
    # Conditional multinomial likelihood, with a small uniform pseudo-count.
    mask, freq = choices(rows)
    w = np.ones(len(SHAPES)) / len(SHAPES)
    for _ in range(150):
        exposure = mask.T @ (freq.sum(1) / (mask @ w))
        w = (freq.sum(0) + .5) / (exposure + .5 * len(w))
        w /= w.sum()
    return w


def loss(rows, w):
    mask, freq = choices(rows)
    return float(((freq.sum(1) @ np.log(mask @ w)) - freq.sum(0) @ np.log(w)) / freq.sum())


def draw(area, w, rng):
    if not 0 < area <= 120:
        raise ValueError('invalid area')
    holes = (1 << area) - 1
    items = []
    while holes:
        pos, legal = options(holes)
        k = rng.choices(legal, [w[j] for j in legal])[0]
        width, height = SHAPES[k]
        items.append(dict(row=pos // 12, col=pos % 12, width=width, height=height))
        holes ^= MASKS[pos][k]
    return items


def describe(boards):
    sizes = [len(b) for b in boards]
    small = [max(b, key=position)['height'] == 1 for b in boards]
    return dict(n=len(boards), mean=float(np.mean(sizes)), sd=float(np.std(sizes)),
                flat_last=float(np.mean(small)))


def grade_mix(rows, half):
    counts = np.zeros(len(GRADES))
    for t in rows:
        for j, item in enumerate(sorted(t['items'], key=position)):
            if (2*j >= len(t['items'])) == half:
                counts[GRADES.index(item['grade'])] += 1
    return counts / counts.sum()


def catalog_trial(train, test, lengths, repeats):
    """Compare uniform feasible shapes to uniform feasible catalog entries.

    Marginalize grade using older boards. No grade or price from a later
    board enters the probabilities. Geometry is conditional on final area.
    """
    catalog = Path(__file__).resolve().parents[1] / 'auction_tycoon' / 'catalog.json'
    pools = defaultdict(list)
    for item in json.loads(catalog.read_bytes()):
        pools[item['grade'], SHAPES.index((item['width'], item['height']))].append(item['price'])
    counts = np.array([[len(pools[g, k]) for k in range(len(SHAPES))] for g in GRADES])
    prior = grade_mix(train, False)
    mask, freq = choices(test)
    scores = {}
    for name, mass in [('by_entry', counts), ('by_shape', (counts > 0).astype(float))]:
        prob = mask * ((prior / (mask @ mass.T)) @ mass)
        scores[name] = float(-np.sum(freq * np.log(np.where(mask, prob, 1))) / freq.sum())

    # Basic null model. No price correction, Z cap or post-selection.
    rng = random.Random(691)
    cum = prior.cumsum().tolist()
    boards, totals = [], []
    for _ in range(repeats):
        holes = (1 << rng.choice(lengths)) - 1
        board = []
        while holes:
            pos, legal = options(holes)
            grade = rng.choices(GRADES, cum_weights=cum)[0]
            k = rng.choice([k for k in legal if pools[grade, k]])
            width, height = SHAPES[k]
            board.append(dict(row=pos//12, col=pos%12, width=width, height=height,
                              grade=grade, price=rng.choice(pools[grade, k])))
            holes ^= MASKS[pos][k]
        boards.append(board)
        totals.append(sum(i['price'] for i in board))
    # Control for a generator that rejects finished boards on price and Z
    # count alone. Feasible shape sets can still vary across locations.
    retained = [dict(items=b, actual=v) for b, v in zip(boards, totals)
                if 3e6 <= v <= 12e6 and sum(i['grade'] == 'Z' for i in b) <= 4]
    return dict(nll=scores, simulated=describe(boards), retained=len(retained),
                filtered_gradients=gradients(retained, resamples=500),
                outside_3m_12m=sum(not 3e6 <= v <= 12e6 for v in totals),
                over_four_z=sum(sum(i['grade'] == 'Z' for i in b) > 4 for b in boards),
                mix=dict(train_first_half=dict(zip(GRADES, prior.tolist())),
                         test_first_half=dict(zip(GRADES, grade_mix(test, False).tolist())),
                         test_second_half=dict(zip(GRADES, grade_mix(test, True).tolist()))))


def crossing(groups):
    """Any order can first reach T on the last item iff sum-max < T <= sum."""
    totals = np.array([sum(g) for g in groups])
    before = totals - np.array([max(g) for g in groups])
    best, threshold = max((int(np.count_nonzero((before < v) & (totals >= v))), int(v))
                          for v in set(totals))
    return dict(min=int(min(totals)), max=int(max(totals)), best=best, threshold=threshold,
                incompatible_at_min=int(np.count_nonzero(before >= min(totals))))


def pairs(t, clean):
    groups = defaultdict(list)
    for i in sorted(t['items'], key=position):
        if not clean or not i.get('ambiguous'):
            groups[i['width'], i['height']].append(i['price'])
    return [(v[0], v[-1]) for v in groups.values() if len(v) > 1]


def gradients(rows, clean=False, resamples=5000):
    rng = np.random.default_rng(690)
    stats, boot = {}, {}
    for name, lo, hi in [('low', 0, 5e6), ('middle', 5e6, 8e6), ('high', 8e6, np.inf)]:
        games = [pairs(t, clean) for t in rows if lo <= t['actual'] < hi]
        data = np.array([[len(g), sum(a for a, b in g), sum(b for a, b in g)] for g in games if g])
        if not len(data):
            continue
        n, first, last = data.sum(0).tolist()
        # Resample entire games. Several shape comparisons can share a board.
        counts, x, y = data[rng.integers(len(data), size=(resamples, len(data)))].sum(1).T
        boot[name] = (y - x) / counts
        stats[name] = dict(games=len(data), pairs=n, first=first/n, last=last/n,
                           delta=(last-first)/n, ci95=np.percentile(boot[name], [2.5, 97.5]).tolist())
    if 'high' in boot and 'low' in boot:
        stats['high_minus_low_ci95'] = np.percentile(boot['high']-boot['low'], [2.5, 97.5]).tolist()
    return stats


def live_counts(frame):
    grades = [i['grade'] for i in sorted(frame['board'], key=position)
              if i.get('grade') in ('C', 'B', 'A', 'S', 'Z')]
    if len(grades) < 6:
        return 'unknown'
    count = sum(g in ('B', 'C') for g in grades[-6:])
    return 'none' if not count else 'one_two' if count < 3 else 'three_plus'


def live_summary(rows):
    groups = defaultdict(list)
    for t in rows:
        rnd = t['f'].get('round_no')
        phase = 'unknown' if not rnd else 'early' if rnd < 4 else 'normal'
        groups[phase, live_counts(t['f'])].append(t['actual'])
    return {phase + '_' + group: dict(n=len(v), low=sum(x < 5e6 for x in v),
                                      high=sum(x >= 8e6 for x in v), mean=float(np.mean(v)))
            for (phase, group), v in sorted(groups.items())}


def audit(rows, since, repeats):
    rows = sorted(rows, key=lambda t: t['stamp'])
    if len({t['stamp'] for t in rows}) != len(rows):
        raise ValueError('duplicate match')
    if any(sum(i['price'] for i in t['items']) != t['actual'] for t in rows):
        raise ValueError('unreconciled settlement')
    train = [t for t in rows if t['stamp'] < since]
    test = rows[len(train):]
    if not train or not test or repeats < 1:
        raise ValueError('need both chronological groups and positive repeats')
    areas = [[i['width'] * i['height'] for i in t['items']] for t in rows]
    w = fit(train)
    rng = random.Random(69)
    lengths = list(map(sum, areas[:len(train)]))
    sim = [draw(rng.choice(lengths), w, rng) for _ in range(repeats)]
    return dict(through=train[-1]['stamp'], last=test[-1]['stamp'], items=sum(map(len, areas)),
                area=crossing(areas), price=crossing([[i['price'] for i in t['items']] for t in rows]),
                weights={f'{w0}x{h}': float(v) for (w0, h), v in zip(SHAPES, w)},
                uniform_nll=loss(test, np.ones(len(w))), fitted_nll=loss(test, w),
                simulated=describe(sim), catalog=catalog_trial(train, test, lengths, repeats),
                **{k: dict(real=describe([t['items'] for t in block]), gradients=gradients(block),
                           unambiguous=gradients(block, True), live=live_summary(block))
                   for k, block in [('train', train), ('test', test)]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--since', default='20261215_225100')
    parser.add_argument('--repeats', type=int, default=5000)
    parser.add_argument('--out', type=Path, default=Path('dist/generation69/rules.json'))
    args = parser.parse_args()
    if args.cache:
        records = json.loads(args.cache.read_bytes())
    else:
        from tools.train_hidden_tail import read, default_data_dir
        records = list(read(default_data_dir()))
    result = audit(records, args.since, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(args.out)
