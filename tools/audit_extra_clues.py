"""Audit historical rival bids available by each terminal decision snapshot.

Exploratory only: models trained on earlier settlements; no execution policy changes.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import load as spatial
from tools.train_self_play import default_data_dir, score
from tools.train_masked_price import read_data
from tools.audit_layout_price import evaluate


def second(t):
    h, m, s = t.split(':')
    return 3600*int(h) + 60*int(m) + float(s)


def timeline(data, frame):
    # Ignore events after the snapshot, stale or inconsistent OCR bids.  Do not
    # read settlement, final rival maximum, or bids after the decision.
    cutoff = second(frame['at'])
    ceiling = frame.get('rival_highest_seen') or 0
    bids = []
    for b in data.get('rival_bids', []):
        if not b.get('at') or not b.get('amount'):
            continue
        age = (cutoff-second(b['at'])) % 86400
        amount = b['amount']
        if age <= 600 and 0 < amount <= ceiling:
            bids.append((age, amount/1e6))
    bids.sort(reverse=True)
    v = [b[1] for b in bids]
    early = [x for age,x in bids if age >= 10]
    return [int(bool(v)), v[0] if v else 0, len(v),
            max(early, default=0), v[-1]-v[0] if v else 0,
            sum((v[j]-v[j-1]) >= .9 for j in range(1, len(v)))]


def run():
    rows, frames = read_data()
    history = spatial()['history']
    y, pred = evaluate(rows, frames, history)
    base = pred['aa61'].copy()
    # No out-of-sample aa61 forecast exists in warmup. Use reference prices there.
    base[:50] = history[:50, 0]
    path = default_data_dir() / 'matches'
    x = np.array([timeline(json.loads((path/(r['stamp']+'.json')).read_bytes()), f)
                  for r, f in zip(rows, frames)], float)
    dates = np.array([r['stamp'] for r in rows])
    edges = sorted({50,80,100,120,len(history),len(rows),
        *(int(np.searchsorted(dates,d)) for d in ('20261214','20261214_085200'))})
    candidates = {'aa61': base.copy()}
    candidates.update({f'ridge_{penalty}_blend_{weight}': base.copy()
                  for penalty in (10, 40) for weight in (.25,.5,1.)})
    for start, end in zip(edges, edges[1:]):
        # Regress residuals on standardized pre-snapshot features, penalized
        # toward zero correction. Weight errors inversely by actual price.
        train = np.column_stack((base[:start], x[:start]))
        test = np.column_stack((base[start:end],x[start:end]))
        mu = train.mean(0); sd = np.maximum(train.std(0), .2)
        a = np.column_stack((np.ones(start),np.clip((train-mu)/sd,-3,3)))
        b = np.column_stack((np.ones(end-start),np.clip((test-mu)/sd,-3,3)))
        w = (6/y[:start])**2
        for penalty in (10, 40):
            reg = np.diag([penalty]+[penalty]*(a.shape[1]-1))
            coef = np.linalg.solve(a.T @ (w[:,None]*a)+reg, a.T @ (w*(y[:start]-base[:start])))
            correction = b@coef
            for weight in (.25,.5,1.):
                candidates[f'ridge_{penalty}_blend_{weight}'][start:end] = np.maximum(base[start:end]+weight*correction,.01)
    masks = {'dev': slice(50,len(history)), 'test': slice(len(history),len(rows)), 'all': slice(50,len(rows))}
    best = min(candidates,key=lambda k: score(y[masks['dev']],candidates[k][masks['dev']])['mape'])
    report = {'samples': len(rows), 'warmup':50, 'development':len(history)-50,
              'test':len(rows)-len(history), 'selected_on_development':best,
              'observable_timeline_coverage':int(x[:,0].sum()), 'results': {}}
    for group, mask in masks.items():
        report['results'][group] = {'aa61':score(y[mask],base[mask]),
                                    **{name:score(y[mask],p[mask]) for name,p in candidates.items()}}
    Path('dist/extra_clues.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    run()
