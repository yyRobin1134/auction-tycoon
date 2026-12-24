"""Compare proposed rich-room generation rules with chronological replay data.

The scoring experiment knows the final area and the prefix of the layout.
Neither the actual area nor the order of the hidden items is an online input.
"""
import argparse
from bisect import bisect
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.tier_completion import MASKS, SHAPES, position
from auction_tycoon.synthetic_shadow import GRADES, CATEGORIES
from tools.audit_generation_rules import options, replay
from tools.train_hidden_tail import default_data_dir, read


def catalog_groups(catalog):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item in catalog:
        k = SHAPES.index((item['width'], item['height']))
        groups[item['grade']][k][item['category']].append(item['price'])
    return {g: {k: {cat: sorted(v) for cat, v in items.items()} for k, items in shapes.items()}
            for g, shapes in groups.items()}


def grade_prior(records):
    # The first ten anchors are less affected by price ceilings and narrow gaps.
    return Counter(i['grade'] for t in records for i in sorted(t['items'], key=position)[:10])


def normalized(x, axis):
    return x/np.maximum(x.sum(axis=axis, keepdims=True), 1e-30)


def hypotheses(groups, grades, legal):
    """Probability of (grade, oriented shape, category) at a given free position."""
    count = np.zeros((len(GRADES), len(SHAPES), len(CATEGORIES)))
    for g, grade in enumerate(GRADES):
        for k in legal:
            for cat, prices in groups[grade].get(k, {}).items():
                count[g, k, CATEGORIES.index(cat)] = len(prices)
    has = (count > 0).astype(float)
    shapes = has.max(2, keepdims=True)
    priors = np.array([grades[g] for g in GRADES])[:, None, None]
    grade = normalized(priors*shapes.max(1, keepdims=True), 0)
    cat = normalized(has, 2)
    return dict(
        grade_item=grade*normalized(count, (1, 2)),
        grade_category_shape=grade*normalized(has.max(1, keepdims=True), 2)*normalized(has, 1),
        grade_shape_item=grade*normalized(shapes, 1)*normalized(count, 2),
        grade_shape_category=grade*normalized(shapes, 1)*cat,
        shape_grade_category=normalized(shapes.max(0, keepdims=True), 1)*normalized(shapes*priors, 0)*cat,
    )


def order_scores(train, test, catalog):
    groups, grades = catalog_groups(catalog), grade_prior(train)

    @lru_cache(None)
    def probs(legal):
        return hypotheses(groups, grades, legal)

    cases = {'first10': [], 'all': []}
    missing = 0
    for t in test:
        items = sorted(t['items'], key=position)
        for idx, ((legal, k), item) in enumerate(zip(replay(items), items)):
            key = GRADES.index(item['grade']), k, CATEGORIES.index(item['category'])
            likely = {name: p[key] for name, p in probs(tuple(legal)).items()}
            if min(likely.values()) <= 0:
                missing += 1
                continue
            cases['all'].append(likely)
            if idx < 10:
                cases['first10'].append(likely)
    result = dict(unsupported=missing)
    for name, sample in cases.items():
        result[name] = dict(n=len(sample), nll={key: round(float(-np.log([r[key] for r in sample]).mean()), 5)
                                                for key in sample[0]})
    return result


def signature(item):
    return item['width'], item['height']


def shuffle_chance(items, length=4):
    """Exact chance under a random permutation within each identical rectangle.

    This preserves total price, all occupied positions and every item's shape,
    grade and category. A board with four different last shapes uses four urns.
    """
    if len(items) < length:
        return 0.
    counts = Counter(signature(i) for i in items)
    cheap = Counter(signature(i) for i in items if i['grade'] in ('B', 'C'))
    probability = 1.
    for item in items[-length:]:
        k = signature(item)
        if not cheap[k]:
            return 0.
        probability *= cheap[k]/counts[k]
        cheap[k] -= 1
        counts[k] -= 1
    return probability


def profile(items):
    ordered = sorted(items, key=position)
    tail = 0
    for item in reversed(ordered):
        if item['grade'] not in ('B', 'C'):
            break
        tail += 1
    return [sum(i['price'] for i in ordered)/1e6, len(items), sum(i['grade']=='Z' for i in ordered),
            tail, sum(i['price'] for i in ordered[:8])/1e6, sum(i['price'] for i in ordered[-8:])/1e6]


def summarize(profiles, expected=None):
    data = np.asarray(profiles)
    value = data[:, 0]
    result = dict(n=len(data), outside=int(sum((value < 3) | (value > 12))))
    for name, mask in [('low', (value >= 3) & (value < 5)), ('mid', (value >= 5) & (value < 8)),
                       ('high', (value >= 8) & (value <= 12))]:
        part = data[mask]
        if not len(part):
            continue
        _, count, z, tail, first, last = part.mean(0).round(4).tolist()
        result[name] = dict(n=len(part), items=count, z=z, mean_run=tail, first8=first, last8=last,
                            four=int(sum(part[:, 3] >= 4)), four_rate=round(float(np.mean(part[:, 3] >= 4)), 4))
        if expected is not None:
            result[name]['shuffle_rate'] = round(float(np.mean(np.asarray(expected)[mask])), 5)
    return result


def replay_profile(records):
    return summarize([profile(t['items']) for t in records],
                     [shuffle_chance(sorted(t['items'], key=position)) for t in records])


def simulate(train, catalog, count, seed, reserve):
    """Generate from historical area and price marginals sampled independently.

    A reserve is a soft planning allowance per remaining cell. When no allowance
    is specified, keep only the geometric and rarity rules. Do not discard
    synthetic prices outside the observed range.
    """
    groups, grades = catalog_groups(catalog), grade_prior(train)
    prices = sorted({i['price'] for i in catalog})
    areas = [sum(i['width']*i['height'] for i in t['items']) for t in train]
    rng = random.Random(seed)

    @lru_cache(None)
    def eligible(legal, level, limit_z):
        maximum = prices[level]
        available = {}
        for grade in GRADES:
            if grade == 'Z' and limit_z:
                continue
            shapes = {}
            for k in legal:
                choices = [v[:bisect(v, maximum)] for v in groups[grade].get(k, {}).values() if v[0] <= maximum]
                if choices:
                    shapes[k] = choices
            if shapes:
                available[grade] = shapes
        return available

    for _ in range(count):
        holes = (1 << rng.choice(areas))-1
        budget = rng.choice(train)['actual']
        z = 0
        items = []
        while holes:
            p, legal = options(holes)
            cap = prices[-1] if reserve is None else max(prices[0], budget-reserve*(holes.bit_count()-1))
            choices = eligible(tuple(legal), bisect(prices, cap)-1, z >= 4)
            grade = rng.choices(list(choices), [grades[g] for g in choices])[0]
            k = rng.choice(list(choices[grade]))
            price = rng.choice(rng.choice(choices[grade][k]))
            z += grade == 'Z'
            budget -= price
            holes ^= MASKS[p][k]
            items.append(dict(row=p//12, col=p%12, grade=grade, price=price))
        yield profile(items)


def audit(records, split, draws, seed, public=()):
    if not 0 < split < len(records) or draws <= 0 or any(
            a['stamp'] >= b['stamp'] for a, b in zip(records, records[1:])):
        raise ValueError('invalid chronology or simulation count')
    for t in [*records, *public]:
        if sum(i['price'] for i in t['items']) != t['actual']:
            raise ValueError('unreconciled board')
    catalog = json.loads((Path(__file__).resolve().parents[1]/'auction_tycoon/catalog.json').read_bytes())
    train, test = records[:split], records[split:]
    result = dict(train=len(train), cutoff=train[-1]['stamp'], seed=seed,
                  train_profile=replay_profile(train), local=replay_profile(test),
                  local_order=order_scores(train, test, catalog))
    if public:
        result.update(public=replay_profile(public), public_order=order_scores(train, public, catalog))
    for reserve in [None, 300, 1500, 3000]:
        label = 'unrestricted' if reserve is None else f'reserve_{reserve}'
        result[label] = summarize(list(simulate(train, catalog, draws, seed, reserve)))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--public', type=Path)
    cli.add_argument('--start', type=int, default=217)
    cli.add_argument('--draws', type=int, default=10000)
    cli.add_argument('--seed', type=int, default=731)
    cli.add_argument('--out', type=Path, default=Path('dist/aa73/process.json'))
    args = cli.parse_args()
    rows = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    rows = sorted(rows, key=lambda t: t['stamp'])
    verified = []
    if args.public:
        from tools.audit_public_replays import audit as audit_logs, read_logs
        logs, _ = audit_logs(read_logs(args.public), rows)
        verified = [t for t in logs if t['items']]
    result = audit(rows, args.start, args.draws, args.seed, verified)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(args.out)
