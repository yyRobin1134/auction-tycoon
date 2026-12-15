"""Evaluate early-final residual adjustments. Only measured observations at inference."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_masked_price import (prior, before_bid, stage_of, adjust,
                                      fit_features, descriptor, simulate, frozen)
from tools.train_self_play import score
from tools.train_early_clues import read


def candidate(base, masked, simulated, active, weight):
    # Both predictors see the same recorded board. Only their difference enters.
    delta = np.clip(masked-simulated, -2., 2.)*weight
    return base + np.where(active, np.clip(delta, -.1*base, .1*base), 0.)


def choose(y,base,masked,simulated,active,split):
    dev = np.arange(50,split)
    def loss(w):
        p = candidate(base[dev],masked[dev],simulated[dev],active[dev],w)
        return np.mean(abs(p/y[dev]-1))
    return min((0., .1, -.1, .2, -.2, .3, -.3), key=loss)


def compare(y,old,new):
    delta = 100*(abs(new/y-1)-abs(old/y-1))
    sample = np.random.default_rng(74).choice(delta,(5000,len(y))).mean(1)
    return dict(old=score(y,old),new=score(y,new),improved=int((delta<0).sum()),
                worse=int((delta>0).sum()),delta_interval=np.percentile(sample,[2.5,97.5]).tolist())


def main():
    rows,frames = read()
    split = len(frozen()['history'])
    y = np.array([r['actual'] for r in rows])/1e6
    current = [np.load(f'dist/early{seed}/outputs.npz') for seed in (73,74,75)]
    previous = [np.load(f'dist/round{seed}/forecast.npz') for seed in range(65,69)]
    if not all(np.array_equal(t['stamps'],[r['stamp'] for r in rows]) for t in current):
        raise ValueError('different timeline in clue models')
    if not all(np.array_equal(t['y'],y) for t in previous):
        raise ValueError('different timeline in masked models')
    base = np.mean([t['round_adjusted'] for t in previous],axis=0)
    masked = np.mean([t['0.15'] for t in previous],axis=0)
    sim = np.mean([t['real'] for t in current],axis=0)
    active = np.array([stage_of(f)==2 for f in frames])
    w = choose(y,base,masked,sim,active,split)
    new = candidate(base,masked,sim,active,w)
    idx = np.arange(len(y))
    result = {'weight':w}
    for label,mask in [('overall',idx>=50),('early',(idx>=50)&active),('latest',idx>=split),
                       ('latest_early',(idx>=split)&active)]:
        result[label] = compare(y[mask],base[mask],new[mask])
    # Reconstruct the masked ensemble using only the first 185 layouts.
    past = rows[:split]
    table = prior(past)
    pre = {}
    for seed in range(65,69):
        params = json.loads(Path(f'dist/round{seed}/report.json').read_bytes())['parameters']
        x,truth = simulate(past,128,seed,describe=lambda v,c: descriptor(table,v,c))
        model = fit_features(past,x,truth,128,.15,.4)
        for i in range(split,len(rows)):
            p = before_bid(frames[i]['prior'],model,table)
            if not p or not all(t['before'][i]>0 for t in current):
                continue
            old,a,stage = p
            pre.setdefault(i,[]).append((adjust(old,a,stage,*params.get(str(stage),(0.,0.))),a))
    if pre:
        ids = list(pre)
        b,m = np.mean(list(pre.values()),axis=1).T
        s = np.mean([t['before'][ids] for t in current],axis=0)
        eligible = np.array([stage_of(frames[i]['prior'])==2 for i in ids])
        result['before_bid'] = compare(y[ids],b,candidate(b,m,s,eligible,w))
    Path('dist/early_transfer.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)


if __name__ == '__main__':
    main()
