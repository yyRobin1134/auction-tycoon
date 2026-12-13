"""Empirical rich-room generator. Only visible slots go into the estimator."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from auction_tycoon.strategy import BOARD_CAPACITY

from auction_tycoon.synthetic_shadow import CATEGORIES, complete_mask, describe, encode, observed, predict


def validate_layout(items):
    occupied = set()
    for j in items:
        area = {(r, c) for r in range(j['row'], j['row']+j['height'])
                for c in range(j['col'], j['col']+j['width'])}
        if (not area or occupied & area or any(not (0 <= r < BOARD_CAPACITY//12 and 0 <= c < 12)
                                               for r,c in area) or not all(encode(j, True))):
            raise ValueError('invalid auction layout')
        occupied.update(area)
    if not occupied:
        raise ValueError('empty layout')


@dataclass
class Games:
    values: np.ndarray
    views: np.ndarray
    costs: np.ndarray
    template: np.ndarray


class Generator:
    def __init__(self, records):
        if not records:
            raise ValueError('no training layouts')
        self.records = records
        self.rounds = np.array([r.get('rounds',4) for r in records])
        self.round_groups = {r:np.flatnonzero(self.rounds == r) for r in np.unique(self.rounds)}
        self.complete = np.stack([complete_mask(r.get('facts',())) for r in records])
        pool = defaultdict(list)
        masks = defaultdict(list)
        self.coverage = []
        self.costs = []
        for record in records:
            items = record['items']
            validate_layout(items)
            if sum(j['price'] for j in items) != record['actual']:
                raise ValueError('unreconciled layout')
            seen = {(j['row'], j['col']): j for j in record['board']}
            count = 0
            for item in items:
                g,c,size,price = encode(item, True)
                if not item.get('ambiguous'):
                    tier = int(record['actual'] >= 6_500_000)
                    pool[g,size,tier].append((g,c,size,price))
                j = seen.get((item['row'],item['col']))
                if j:
                    count += 1
                    mask = tuple(int(v > 0) for v in encode(j))
                    full = self.complete[len(self.coverage), c-1]
                    masks[full,g,size].append(mask)
                    masks[full,0,0].append(mask)
            self.coverage.append(count / len(items))
            self.costs.append(record['cost'])
        if not masks:
            raise ValueError('no observations')
        self.pool = {key: np.asarray(v) for key,v in pool.items()}
        self.masks = {key: np.asarray(v) for key,v in masks.items()}
        self.masks.setdefault((True,0,0),np.array([[1,1,1,0]]))
        self.masks.setdefault((False,0,0),np.array([[1,1,1,0]]))
        self.coverage = np.asarray(self.coverage)
        self.costs = np.asarray(self.costs)

    def draw(self, index, n, rng, replace_rate=.8):
        # Keep a valid spatial arrangement and grade mix. Re-sample identities
        # from verified items of the same area/grade (rotation allowed).
        items = self.records[index]['items']
        truth = np.tile(np.asarray([encode(j, True) for j in items]), (n,1,1))
        # A snipe ends information collection for all four seats simultaneously.
        plans = np.empty((n,4),dtype=int)
        plans[:,0] = rng.integers(len(self.records),size=n)
        rounds = self.rounds[plans[:,0]]
        for r,group in self.round_groups.items():
            plans[rounds==r,1:] = rng.choice(group,size=((rounds==r).sum(),3))
        visible = np.zeros((n,4,len(items),4), dtype=int)
        for slot, j in enumerate(items):
            g,_,size,_ = encode(j, True)
            tier = int(self.records[index]['actual'] >= 6_500_000)
            choices = self.pool.get((g,size,tier))
            if choices is not None:
                change = rng.random(n) < replace_rate
                truth[change,slot] = choices[rng.integers(len(choices), size=change.sum())]
            masks = self.masks.get((False,g,size), self.masks[False,0,0])
            visible[:,:,slot] = masks[rng.integers(len(masks), size=(n,4))]
        # Reveal a correlated set of categories before sampling partial clues.
        category_priority = rng.random((n,4,len(CATEGORIES)+1))
        priority = np.take_along_axis(category_priority, truth[:,None,:,1], axis=2)
        random = rng.random(visible.shape[:3])
        complete = self.complete[plans]
        required = np.take_along_axis(complete, truth[:,None,:,1]-1, axis=2)
        order = np.argsort(np.argsort(.65*priority + .35*random - required,axis=2),axis=2)
        targets = np.maximum(1, np.rint(self.coverage[plans]*len(items)))
        visible *= (order < targets[...,None])[...,None]
        full_masks = self.masks[True,0,0]
        visible[required] = full_masks[rng.integers(len(full_masks), size=required.sum())]
        visible[required,:3] = 1
        visible *= truth[:,None]
        return truth, visible, self.costs[plans], complete

    def generate(self, n, seed, replace_rate=.8):
        if n < 1 or not 0 <= replace_rate <= 1:
            raise ValueError('invalid sample count or replacement rate')
        rng = np.random.default_rng(seed)
        indices = rng.integers(len(self.records), size=n)
        values, costs = np.empty(n), np.empty((n,4))
        views = np.empty((n,4,len(observed([]))))
        for index in np.unique(indices):
            rows = np.flatnonzero(indices == index)
            truth, seen, fees, complete = self.draw(index, len(rows), rng, replace_rate)
            values[rows] = truth[:,:,3].sum(1)
            views[rows] = describe(seen.reshape(-1, seen.shape[2], 4), complete.reshape(-1,len(CATEGORIES))).reshape(len(rows),4,-1)
            costs[rows] = fees
        return Games(values, views, costs, indices)


def fit(x, values, penalty=30, prior=None, robust=False):
    # Regularize real-data coefficients toward a synthetic prior, if supplied.
    mean = x.mean(0) if prior is None else np.asarray(prior['mean'])
    scale = np.maximum(x.std(0), .1) if prior is None else np.asarray(prior['scale'])
    z = np.clip((x-mean)/scale, -4, 4)
    z = np.column_stack((np.ones(len(z)), z))
    y = np.log(values/1e6)
    anchor = np.zeros(z.shape[1]) if prior is None else np.asarray(prior['coef'])
    reg = np.eye(len(anchor))*penalty
    reg[0,0] = 0
    coef = np.linalg.solve(z.T@z+reg, z.T@y+reg@anchor)
    if robust:
        for _ in range(5):
            # Smooth absolute percentage loss, bounded influence near zero.
            w = np.exp(-y) / np.maximum(.05, np.abs(y-z@coef))
            w /= w.mean()
            coef = np.linalg.solve((z.T*w)@z+reg, (z.T*w)@y+reg@anchor)
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist())
