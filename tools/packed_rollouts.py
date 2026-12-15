"""Simulate completions of an observed board using only older item pools."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_packed import extent, packed, CATEGORIES, GRADES
from auction_tycoon.synthetic_shadow import encode
from auction_tycoon.valuation import load_catalog


def pool(rows):
    items = []
    for r in rows:
        if not packed(r['items']):
            continue
        cells = sum(j['width']*j['height'] for j in r['items'])
        for j in r['items']:
            g,c,_,p = encode(j,True)
            items.append((g,c,j['width'],j['height'],p/1e6,
                          (j['row']*12+j['col'])/cells,r['actual']/1e6))
    # Small pseudocounts for rare catalogue entries missing in earlier matches.
    weights = [1.] * len(items)
    for j in load_catalog():
        if j.grade not in GRADES or j.category not in CATEGORIES:
            continue
        for w,h in sorted({(j.width,j.height),(j.height,j.width)}):
            items.append((GRADES.index(j.grade)+1,CATEGORIES.index(j.category)+1,
                          w,h,j.price/1e6,.5,6.5))
            weights.append(.05)
    return np.vstack([np.asarray(items).T,weights])


def sample(frame, items, n, seed):
    rng = np.random.default_rng(seed)
    board = frame['board']
    facts = {(f['scope'],f['group'],f['metric']):f['value'] for f in frame['facts']}
    seen = {12*j['row']+j['col']:j for j in board}
    closed = [i+1 for i,c in enumerate(CATEGORIES) if facts.get(('category',c,'complete'))]
    missing_min = max(90,extent(board),max(seen)+1)
    last = np.arange(missing_min,121)
    sizes = rng.choice(last,n,p=(lambda w:w/w.sum())(np.exp(-(last-missing_min)/5)))
    busy = np.arange(120)[None,:] >= sizes[:,None]
    for pos,j in seen.items():
        for row,col in j['visible_cells']:
            busy[:,row*12+col] = True
    g,c,w,h,p,rel,tier,freq = items
    unknown = ~np.isin(c,closed)
    regime = np.arange(n)%2
    grades = np.zeros((n,120),np.int8)
    cats = np.zeros_like(grades)
    area = np.zeros_like(grades)
    prices = np.zeros((n,120))
    bad = np.zeros(n)
    for pos in range(120):
        j = seen.get(pos)
        ix = np.arange(n) if j else np.flatnonzero(~busy[:,pos])
        if not len(ix):
            continue
        row,col = divmod(pos,12)
        if j:
            grade,cat,size,price = encode(j)
            candidates = (g==grade if grade else g>0) & (c==cat if cat else unknown)
            if size:
                candidates &= (w==j['width']) & (h==j['height'])
            if price and (candidates & (p==price/1e6)).any():
                candidates &= p==price/1e6
        else:
            candidates = unknown
        ids = np.flatnonzero(candidates)
        if not len(ids):
            bad[ix] += 1
            continue
        # Draw fitting rectangles by rejection, retaining the empirical
        # orientation. Never place a hidden tile over a known anchor.
        fixed = bool(j and j.get('cells'))
        width = min(4,12-col)
        height = min(4,10-row)
        window = busy.reshape(n,10,12)[:,row:row+height,col:col+width].copy()
        window[:,0,0] = False
        if not fixed:
            blocked = window.cumsum(1).cumsum(2)
        weight = freq[ids]*(.08+np.exp(-.5*((pos/np.mean(sizes)-rel[ids])/.16)**2))
        for group in (0,1):
            sub = ix[regime[ix]==group]
            if not len(sub):
                continue
            weights = weight*np.where((tier[ids]>=6.5)==group,1.,.15)
            cdf = np.cumsum(weights)
            samples = ids[np.searchsorted(cdf,rng.random((len(sub),1 if fixed else 20))*cdf[-1])]
            if not fixed:
                a,b = w[samples].astype(int),h[samples].astype(int)
                fit = (a<=width)&(b<=height)&(blocked[sub[:,None],np.minimum(b,height)-1,
                                                     np.minimum(a,width)-1]==0)
                ok = fit.any(1)
                bad[sub[~ok]] += 1
                samples = samples[np.arange(len(sub)),fit.argmax(1)]
                sub,samples = sub[ok],samples[ok]
                for dy in range(height):
                    for dx in range(width):
                        use = (w[samples]>dx)&(h[samples]>dy)
                        busy[sub[use],pos+dy*12+dx] = True
            else:
                samples = samples[:,0]
            grades[sub,pos],cats[sub,pos] = g[samples],c[samples]
            area[sub,pos] = w[samples]*h[samples]
            prices[sub,pos] = j['exact_price']/1e6 if j and j.get('exact_price') else p[samples]
    likelihood = np.zeros(n)
    for (scope,key,metric),value in facts.items():
        if scope=='grade' and key in GRADES:
            mask = grades == GRADES.index(key)+1
        elif scope=='category' and key in CATEGORIES:
            mask = cats == CATEGORIES.index(key)+1
        elif scope=='size' and key.isdigit():
            mask = area == int(key)
        elif scope=='all':
            mask = grades>0
        else:
            continue
        if metric=='count':
            diff = (mask.sum(1)-value)/1.2
        elif metric=='cells':
            diff = ((area*mask).sum(1)-value)/3
        elif metric in ('per_item','total','per_cell'):
            cnt = (mask*area).sum(1) if metric=='per_cell' else mask.sum(1) if metric=='per_item' else 1
            target = value*cnt/1e6
            diff = ((prices*mask).sum(1)-target)/(.25+.12*target)
        else:
            continue
        likelihood -= np.minimum(3,.5*diff**2)
    hidden = np.ones(120,bool)
    hidden[list(seen)] = False
    result = []
    for group in (0,1):
        take = (regime==group)&(bad==0)&(area.sum(1)==sizes)
        if take.sum()<4:
            return np.full(12,np.nan)
        mass = np.exp(likelihood[take]-likelihood[take].max())
        total = prices[take].sum(1)
        result += [np.average(k,weights=mass) for k in (total,prices[take][:,hidden].sum(1),
                   area[take][:,hidden].sum(1),(grades[take]==5).sum(1),
                   prices[take][:,72:].sum(1),np.full(take.sum(),take.sum()))]
    return result


def main():
    root = Path('dist')
    from tools.audit_packed import read
    rows,frames,_ = read()
    result = []
    for start,stop in zip((50,80,100,121,156,185,217),(80,100,121,156,185,217,291)):
        prior = pool(rows[:start])
        for i in range(start,stop):
            result.append(sample(frames[i],prior,512,i+7500))
        print(stop,flush=True)
    np.save(root/'rollouts.npy',result)


if __name__=='__main__':
    main()
