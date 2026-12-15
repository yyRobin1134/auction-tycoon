"""Recording only. No access to the active bid policy."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .spatial_price import encode, complete_mask, FACT_KEYS, spatial


def descriptor(table, visible, complete):
    g, c, a, price, row = visible.transpose(2, 0, 1)
    valid = (g+c+a+price) > 0
    zone = 1+(row >= 4).astype(int)+(row >= 6)
    v, second, area, bias, rare = table[zone, g, c, a.clip(0, 12)].transpose(2, 0, 1)
    v = np.where(price > 0, price/1e6, v)
    var = np.where(price > 0, 0, np.maximum(0, second-v*v))
    extra = []
    for mask in (valid, valid & (row >= 4), valid & (row >= 6), valid & (row >= 7),
                 valid & (row < 4), valid & (g == 3), valid & (g == 4), valid & (g == 5)):
        value = (v*mask).sum(1)
        count = mask.sum(1)
        cells = (area*mask).sum(1)
        extra.extend([value, (value+.5)/(count+3), (value+.6)/(cells+10),
                      (bias*mask).sum(1), (rare*mask).sum(1), (var*mask).sum(1)])
    return np.column_stack([spatial(visible, complete), *extra])


def vector(table, board, facts):
    slots = [(*encode(j), j['row']) for j in board] or [(0, 0, 0, 0, 0)]
    return descriptor(table, np.array([slots]), complete_mask(facts)[None])[0]


def infer(model, features, facts):
    z = np.r_[1., np.clip((features-model['mean'])/model['scale'], -4, 4)]
    known = {(f['scope'], f['group'], f['metric']): f['value'] for f in facts}
    ids = [i for i, key in enumerate(FACT_KEYS) if key in known]
    value = z @ model['coef']
    if ids:
        values = np.array([known[FACT_KEYS[i]] for i in ids])
        residual = np.clip((values-model['center'][ids])/model['spread'][ids], -3, 3)
        cov = model['cov'][np.ix_(ids, ids)]
        value += (residual-z @ model['project'][:, ids]) @ np.linalg.solve(cov, model['effects'][ids])
    return float(value)


def adjust(base, sim, stage, weight, cap):
    """All monetary inputs in millions. No extra clue answers used."""
    if stage not in (2, 4) or min(base, sim) <= 0 or not np.isfinite(sim):
        return base
    step = min(1.5, cap*base, weight*abs(sim-base))
    if stage == 2 and sim > base:
        return base + step*min(1., max(0., (sim-5)/2))
    if stage == 4 and sim < base:
        return base-step
    return base


def stage_of(frame):
    if ((frame.get('valuation') or {}).get('whole_total')
            or (frame.get('terminal_shadow') or {}).get('aa60_cell_bounds')
            or any(f['scope'] == 'all' and f['metric'] == 'per_cell' for f in frame['facts'])):
        return None
    return frame.get('round_no')



@lru_cache(maxsize=1)
def load_model():
    with np.load(Path(__file__).with_name('early_shadow.npz'), allow_pickle=False) as data:
        return dict(data)


@lru_cache(maxsize=32)
def estimates(slots, clues):
    model = load_model()
    board = [dict(row=row,grade=g,category=c,cells=a,exact_price=p) for row,g,c,a,p in slots]
    facts = [dict(scope=s,group=g,metric=m,value=v) for s,g,m,v in clues]
    x = vector(model['table'],board,facts)
    masked = infer(model,x,facts)
    known = {(s,g,m):v for s,g,m,v in clues}
    ids = np.array([k in known for k in FACT_KEYS])
    values = np.array([known.get(k,0) for k in FACT_KEYS])
    residual = np.clip((values-model['center'])/model['spread'],-3,3)
    inputs = np.r_[x,ids,np.where(ids,residual,0)]
    z = np.clip((inputs-model['mu'])/model['sd'],-4,4)
    sim = float(np.exp(np.clip(model['early'][0]+z@model['early'][1:],np.log(3),np.log(12))))
    return masked,sim


def record_trial(frame):
    try:
        t = frame.get('terminal_shadow') or {}
        if not t.get('aa61') or not frame.get('board'):
            return {}
        stage = stage_of(frame)
        if stage not in (2,4):
            return dict(aa62=t['aa61'])
        slots = tuple((j['row'],j.get('grade'),j.get('category'),j.get('cells'),
                       j.get('exact_price')) for j in frame['board'])
        clues = tuple((f['scope'],f['group'],f['metric'],f['value']) for f in frame['facts'])
        masked,sim = estimates(slots,clues)
        base = adjust(t['aa61']/1e6,masked,stage,*((.75,.2) if stage==2 else (1.,.08)))
        value = base
        if stage == 2:
            value += np.clip(.3*np.clip(masked-sim,-2,2),-.1*base,.1*base)
        return dict(aa62=round(value*1e6),aa62_masked=round(masked*1e6),aa62_sim=round(sim*1e6))
    except Exception:
        # A damaged optional asset must not interrupt a live auction.
        return {}
