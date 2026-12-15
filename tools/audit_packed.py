"""Compare observed-only, packed-layout predictions on a chronological replay."""
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_self_play import load, score, default_data_dir
from auction_tycoon.spatial_price import load as spatial
from tools.audit_layout_price import evaluate
from auction_tycoon.synthetic_shadow import CATEGORIES, GRADES
from auction_tycoon.fact_precision import average_precision, subtotal_options
from auction_tycoon.valuation import load_catalog


def extent(board):
    return max((12*r+c+1 for j in board for r,c in j.get('visible_cells', ())), default=0)


def unit_range(frame, meta):
    bound = extent(frame['board'])
    seq = frame.get('screen_sequence')
    if seq is None or not 1 <= bound <= 120:
        return None
    readings = meta.get('all||per_cell', {})
    tokens = {entry['raw_token'] for j in frame['facts'] if j['scope']=='all' and j['metric']=='per_cell'
              for entry in readings.get(str(j['value']),[]) if entry.get('raw_token')
              and entry.get('first_screen_sequence') is not None and entry['first_screen_sequence'] <= seq}
    if len(tokens)!=1:
        return None
    precision = average_precision(tokens.pop())
    if not precision or precision.ambiguous_separator or precision.quantum > 1:
        return None
    options = subtotal_options(precision, range(bound,121), tuple(j.price for j in load_catalog()))
    if options:
        return min(x[0] for x in options.values())/1e6, max(x[1] for x in options.values())/1e6


def packed(items):
    cells = [12*(r+j['row'])+c+j['col'] for j in items
             for r in range(j['height']) for c in range(j['width'])]
    return sorted(cells)==list(range(len(cells)))


def table(rows):
    samples = Counter()
    for row in rows:
        if not packed(row['items']):
            continue
        for j in row['items']:
            samples[(j['width'],j['height'],GRADES.index(j['grade']),CATEGORIES.index(j['category']),
                     j['price'], min(j['row']//2,4), int(row['actual']>=6500000))] += 1
    return np.array([(*k,v) for k,v in samples.items()]).T


def fits(j,occupied):
    """Possible sizes for an upper-left anchor, excluding other revealed cells."""
    if j['width'] and j['height']:
        return {(j['width'],j['height'])}
    r,c = j['row'],j['col']
    return {(w,h) for w,h in ((1,1),(1,2),(2,1),(2,2),(2,3),(3,2),(3,3),(3,4),(4,3))
            if c+w<=12 and r+h<=10 and not any((r+y,c+x) in occupied
            for y in range(h) for x in range(w) if x or y)}


def extract(frame, priors):
    board, facts = frame['board'],frame['facts']
    w,h,g,c,p,zone,tier,n = priors
    occupied = {tuple(k) for j in board for k in j.get('visible_cells',())}
    closed = {CATEGORIES.index(j['group']) for j in facts if j['scope']=='category'
              and j['metric']=='complete' and j['value'] and j['group'] in CATEGORIES}
    allowed = ~np.isin(c,list(closed))
    frequency = np.bincount(tier,weights=n)
    area = w*h
    a = []
    for j in sorted(board,key=lambda k:(k['row'],k['col'])):
        shapes = fits(j,occupied)
        ok = np.zeros(len(w),bool)
        for width,height in shapes:
            ok |= (w==width)&(h==height)
        if j.get('grade') in GRADES:
            ok &= g==GRADES.index(j['grade'])
        if j.get('category') in CATEGORIES:
            ok &= c==CATEGORIES.index(j['category'])
        else:
            ok &= allowed
        if not ok.any():
            ok = (g==GRADES.index(j['grade'])) if j.get('grade') in GRADES else allowed
        if j.get('exact_price') and (ok & (p==j['exact_price'])).any():
            ok &= p==j['exact_price']
        weights = n*ok*(.18+np.exp(-.7*(zone-j['row']//2)**2))
        bias = np.log(((weights@tier+1)/frequency[1])/((weights@(1-tier)+1)/frequency[0]))
        weights = weights/max(1e-12,weights.sum())
        price = (j.get('exact_price') or weights@p)/1e6
        cells = j.get('cells') or weights@area
        a.append((price,cells,bias,weights@(p>=750000),weights@(p<20000),j['row']))
    value,cells,bias,premium,cheap,row = np.array(a).T
    minimum = extent(board)
    total = np.clip(max(minimum,90)+min(10,(120-minimum)*.42),90,120)
    missing = max(0,total-cells.sum())
    hidden = n*allowed
    density = (hidden@p)/max(1,hidden@area)/1e6
    baseline = value.sum()+missing*density
    known = {(j['scope'],j['group'],j['metric']):j['value'] for j in facts}
    corrected = baseline
    for cat in CATEGORIES:
        ix = [i for i,j in enumerate(sorted(board,key=lambda k:(k['row'],k['col']))) if j.get('category')==cat]
        subtotal = known.get(('category',cat,'total'))
        avg = known.get(('category',cat,'per_item'))
        if CATEGORIES.index(cat) in closed and (subtotal is not None or avg is not None):
            corrected += (subtotal if subtotal is not None else avg*len(ix))/1e6 - value[ix].sum()
    x = [minimum, missing, value.sum(), baseline, corrected, density, len(board), len(closed)]
    for mask in (row>=0,row>=4,row>=6):
        x.extend([value[mask].sum(),cells[mask].sum(),bias[mask].sum(),
                  premium[mask].sum(),cheap[mask].sum(),(value[mask].sum()+.6)/(cells[mask].sum()+10)])
    return x


def read():
    root = default_data_dir()
    rows = [r for r in load(root) if r['stamp'] < '20261214_233125']
    frames = []
    for r in rows:
        data = json.loads((root/'matches'/(r['stamp']+'.json')).read_bytes())
        frames.append(dict(data['final_snapshots'][-1],metadata=data.get('fact_display_precision') or {}))
    _,old = evaluate(rows,frames,spatial()['history'])
    for path in sorted((root/'matches').glob('*.json')):
        if not '20261214_233125'<=path.stem<='20261215_042856':
            continue
        data = json.loads(path.read_bytes())
        frame = data['final_snapshots'][-1]
        s = data['settlement']
        if s['winner_spend']+s['winner_profit']!=s['blind_box_value']:
            raise ValueError(path.stem)
        rows.append(dict(stamp=path.stem,actual=s['blind_box_value']))
        frames.append(dict(frame,metadata=data.get('fact_display_precision') or {}))
    if len(rows)!=291:
        raise ValueError('expected 217 previous and 74 current rows')
    base = np.r_[old['aa61'],[f['terminal_shadow']['aa61']/1e6 for f in frames[217:]]]
    base[:50] = old['aa57'][:50]
    return rows,frames,base


def prepare():
    rows,frames,b = read()
    x = []
    for start,end in zip([50,80,100,121,156,185,217],[80,100,121,156,185,217,291]):
        priors = table(rows[:start])
        for frame in frames[start:end]:
            x.append(extract(frame,priors))
    y = np.array([r['actual']/1e6 for r in rows])
    bounds = np.array([unit_range(f,f['metadata']) or (0,20) for f in frames])
    q = np.array([(f.get('rival_highest_seen') or 0)/1e6 for f in frames])
    np.savez('dist/packed.npz',x=np.array(x),y=y[50:],b=b[50:],q=q[50:],bounds=bounds[50:])


if __name__ == '__main__':
    prepare()
