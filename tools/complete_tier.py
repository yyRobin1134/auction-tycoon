"""Offline conditional hidden-board rollouts. No reads from a test settlement in complete()."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_generation_rules import fit, position, SHAPES
from tools.tier_layouts import band
from auction_tycoon.synthetic_shadow import encode
from auction_tycoon.tier_completion import Completion


class Pools(Completion):
    def __init__(self, rows, generated=()):
        self.pooled = False
        self.through = max(t['stamp'] for t in rows)
        self.weights = fit(rows).tolist()
        self.gaps = {True: [], False: []}
        for t in rows:
            total = sum(i['width']*i['height'] for i in t['items'])
            last = max((12*x+y+1 for i in t['f']['board'] for x, y in i.get('visible_cells', [])), default=0)
            if 0 < last <= total:
                self.gaps[t['rounds'] < 4].append(total-last)
        self.tiers = np.bincount([band(t['actual']) for t in rows], minlength=4)
        self.market = np.zeros((2, 3))
        for phase in (True, False):
            pairs = [(t['actual']/1e6, t['f']['rival_highest_seen']/1e6) for t in rows
                     if (t['rounds'] < 4) == phase and 0 < (t['f'].get('rival_highest_seen') or 0) <= 12e6]
            y, q = np.array(pairs).T
            slope, intercept = np.polyfit(y, q, 1)
            self.market[int(phase)] = (slope, intercept, max(1., np.std(q-intercept-slope*y)))
        self.catalog = json.loads((Path(__file__).resolve().parents[1]/'auction_tycoon/catalog.json').read_bytes())
        self.items = np.array([encode(i, True) for i in self.catalog])
        self.shapes = np.array([SHAPES.index((i['width'], i['height'])) for i in self.catalog])
        self.mass = np.full((4, 4, len(self.items)), .02)
        lookup = {(i['grade'], i['category'], i['width'], i['height'], i['price']): j
                  for j, i in enumerate(self.catalog)}
        for t in [*rows, *generated]:
            for i in t['items']:
                key = (i['grade'], i['category'], i['width'], i['height'], i['price'])
                if key in lookup:
                    self.mass[band(t['actual']), min(3, position(i)//27), lookup[key]] += 1
        global_counts = self.mass.sum((0, 1))
        for k in range(len(SHAPES)):
            m = self.shapes == k
            shared = self.mass[:, :, m].sum(0)
            overall = global_counts[m]/global_counts[m].sum()
            shared = (shared+20*overall)/(shared.sum(1, keepdims=True)+20)
            values = self.mass[:, :, m] + 12*shared[None]
            self.mass[:, :, m] = values / values.sum(2, keepdims=True)

    def save(self, path):
        np.savez_compressed(path, weights=self.weights, tiers=self.tiers, mass=self.mass,
                            market=self.market, early=self.gaps[True], normal=self.gaps[False],
                            items=self.items, shapes=self.shapes, through=self.through, pooled=self.pooled)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--start', type=int, default=289)
    cli.add_argument('--stop', type=int)
    cli.add_argument('--samples', type=int, default=1024)
    cli.add_argument('--out', type=Path, default=Path('dist/tier70/rollouts.npy'))
    args = cli.parse_args()
    records = json.loads(args.cache.read_bytes())
    pool = Pools(records[:args.start])
    test = records[args.start:args.stop]
    out = []
    for j, t in enumerate(test):
        if t['stamp'] <= pool.through:
            raise ValueError('overlap')
        out.append(pool.complete(t['f'], args.samples, 710+j))
        if j % 20 == 0:
            print(j, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, np.array(out))
