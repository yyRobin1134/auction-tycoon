"""Early termination experiments. Never add simulated clues to logged observations."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.facts import clue_scope, question_metric, scoped_reveal
from auction_tycoon.synthetic_shadow import CATEGORIES, GRADES
from tools.train_masked_price import (FACT_KEYS, encode, truth_facts, descriptor, prior,
                                      vector, score, load, default_data_dir, frozen, evaluate)

# The policy sees title, price, visible categories and previous answers only.
@lru_cache(None)
def parse(title):
    text = title.lower()
    scope = clue_scope(text)
    if scope and (*scope, question_metric(text)) in FACT_KEYS:
        return ('fact', FACT_KEYS.index((*scope, question_metric(text))), 0)
    bits = 15 if '完整' in text else sum(v for k,v in [('品质',1),('品类',2),('轮廓',4)]
                                    if k in text.split('藏品')[-1])
    if not bits:
        return None
    if scoped_reveal(text) and scope and scope[0] in ('category','grade'):
        return (*scope, bits | (1 if scope[0] == 'grade' else 2))
    if '随机选择1种品类' in text:
        return ('random_category', 1, bits)
    for key, kind in [('最高价值','price'),('最高品质','grade_max'),('占格最多','size')]:
        if key in text:
            return (kind,1,bits)
    count = re.search(r'随机显示([1-9])件藏品',text)
    if count:
        return ('random', int(count[1]), bits)


def menus(data, last_round, cutoff):
    def clock(t):
        h,m,s = t.split(':')
        return int(h)*3600+int(m)*60+float(s)
    first = {}
    for e in data.get('clue_events', []):
        phase, r = e['phase'], e.get('round_no')
        if (phase not in ('buy','clue') or not r or not 1 <= r <= last_round
                or not e.get('at') or (clock(cutoff)-clock(e['at']))%86400 > 900):
            continue
        if (r,phase) in first:
            continue
        cards = []
        for c in e['cards']:
            price, title = c.get('price'), c.get('text')
            if (c.get('status') == 'available' and title and price and price > 0
                    and (c.get('highest') or 0) < price and parse(title)):
                cards.append((title,price,parse(title)))
        # Freeze one observed menu. Never combine alternative snapshots.
        if cards:
            first[r,phase] = cards
    return first


def observations(data):
    counts = Counter()
    actions = [a for a in data.get('clue_actions',[]) if a.get('phase') == 'clue'
               and a.get('status') in ('won','lost','superseded') and a.get('offer')]
    if actions:
        return Counter((a['offer']//5000, a['status']=='won') for a in actions)
    for item in data.get('clue_settlements', []):
        if item.get('kind') == 'clue' and item.get('offer') and item.get('title'):
            counts[item['offer']//5000, bool(item.get('charged'))] += 1
    return counts


def adjudicate(data, menu):
    # Resolution only. Do not expose later bids/receipts to the selector.
    blocked = set()
    settled = {}
    for e in data.get('clue_events', []):
        r = e.get('round_no')
        if e.get('phase') != 'clue':
            continue
        for c in e['cards']:
            for name,price,_ in menu.get((r,'clue'),()):
                if c.get('text') == name and (c.get('highest') or 0) > price:
                    blocked.add((r,name,price))
    for a in data.get('clue_settlements', []):
        key = (a.get('round_no'), a.get('title'), a.get('offer'))
        if a.get('kind') == 'clue' and a.get('charged') is not None:
            settled[key] = bool(a['charged'])
    settled.update(dict.fromkeys(blocked,False))
    return settled


def public_facts(snapshots):
    # Only explicit public numeric additions. Never copy a private board.
    result = {}
    for s in snapshots:
        if s.get('phase') != 'public':
            continue
        for f in s.get('facts_added', []):
            key = f['scope'],f['group'],f['metric']
            if key in FACT_KEYS:
                result.setdefault(s['round_no'],{})[FACT_KEYS.index(key)] = f['value']
    return result


def chance(counts, price):
    # Empirical approximation from completed earlier auctions, smoothed by 4 trials.
    bucket = price//5000
    win, loss = counts[bucket,True], counts[bucket,False]
    return (win+1)/(win+loss+4)


def priority(card, weights, rates, phase):
    title, price, (kind, arg, bits) = card
    numeric, bulk, premium = weights
    if kind == 'fact':
        scope, group, metric = FACT_KEYS[arg]
        value = numeric * (4 if group in ('S','Z') else 1 if group in ('B','C') else 2)
        if metric == 'total':
            value *= 1.6
        if scope == 'all' and metric == 'per_cell':
            value *= 5
    else:
        value = (1.8 if bits == 15 else (bool(bits&1)+.55*bool(bits&2)+.7*bool(bits&4)))
        if kind == 'random':
            value *= arg
        elif kind in ('price','grade_max','size'):
            value *= premium
        else:
            value *= bulk
    return value * (chance(rates,price) if phase == 'clue' else 1)


def play(r, menu, rates, weights, n, seed):
    rng = np.random.default_rng(seed)
    truth = np.array([(*encode(j,True),j['row']) for j in r['items']])
    answer = np.array(truth_facts(r['items']))
    observed = np.zeros((n,len(truth)),dtype=np.uint8)
    facts = np.zeros((n,len(FACT_KEYS)),bool)
    closed = np.zeros((n,len(CATEGORIES)),bool)
    order = rng.random(closed.shape).argsort(axis=1)
    budget = np.full(n,r['budget'],dtype=int)
    wins = np.zeros(n,int)
    attempts = np.zeros(n,int)
    for turn in range(1,r['rounds']+1):
        if turn <= 3:
            cat = order[:,turn-1]
            closed[np.arange(n),cat] = True
            observed[truth[None,:,1] == cat[:,None]+1] |= 7
        for phase in ('buy','clue'):
            if phase == 'clue':
                for index,value in r.get('public',{}).get(turn,{}).items():
                    facts[:,index] = True
                    answer[index] = value
            cards = menu.get((turn,phase), ())
            # One shared subset permutation and confirmation draw per decision.
            lottery = rng.random(n)
            rank = rng.random(observed.shape)
            random_cat = rng.integers(1,7,size=(n,1))
            spent = np.zeros(n,bool)
            for card in sorted(cards,key=lambda c:priority(c,weights,rates,phase),reverse=True):
                title, price, (kind, arg, bits) = card
                act = ~spent & (budget >= price)
                if kind == 'fact':
                    act &= ~facts[:,arg]
                if kind == 'category' and bits != 15:
                    act &= ~closed[:,CATEGORIES.index(arg)]
                spent |= act
                attempts += act
                if phase == 'clue':
                    actual = r.get('resolved',{}).get((turn,title,price))
                    act = act & ((lottery < chance(rates,price)) if actual is None else actual)
                budget[act] -= price
                wins += act
                if not act.any():
                    continue
                if kind == 'fact':
                    facts[act,arg] = True
                    continue
                if kind == 'category':
                    reveal = truth[None,:,1] == CATEGORIES.index(arg)+1
                elif kind == 'grade':
                    reveal = truth[None,:,0] == GRADES.index(arg)+1
                elif kind == 'random_category':
                    reveal = truth[None,:,1] == random_cat
                else:
                    eligible = np.ones_like(rank,bool)
                    if kind != 'random':
                        col = truth[:,{'size':2,'grade_max':0,'price':3}[kind]]
                        eligible &= col == col.max()
                    reveal = eligible & ((rank+~eligible).argsort(axis=1).argsort(axis=1)<arg)
                observed[act[:,None] & reveal] |= bits
    visible = np.broadcast_to(truth,(n,*truth.shape)).copy()
    visible[:,:,:4] *= (observed[:,:,None] & [1,2,4,8]) > 0
    return visible, closed, facts, answer, attempts, wins, r['budget']-budget

def assemble(plays, table):
    m = max(p[0].shape[1] for p in plays)
    visible = np.concatenate([np.pad(p[0],((0,0),(0,m-p[0].shape[1]),(0,0))) for p in plays])
    complete = np.concatenate([p[1] for p in plays])
    return descriptor(table, visible, complete), np.concatenate([p[2] for p in plays])


def model_fit(x,y):
    # Smooth log price regression and inverse price reweighting.
    mu = x.mean(0)
    sd = np.maximum(x.std(0),.1)
    z = np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-4,4)))
    reg = np.diag([0]+[len(x)*.12]*len(mu))
    log = np.log(y)
    w = np.ones(len(y))
    for _ in range(4):
        a = z.T*w
        coef = np.linalg.solve(a@z+reg,a@log)
        w = .18/np.hypot(z@coef-log,.15)
    return mu,sd,coef


def predict(model,x):
    mu,sd,coef = model
    return np.exp(np.clip(coef[0]+np.clip((x-mu)/sd,-4,4)@coef[1:],np.log(3),np.log(12)))


def enrich(x,known,values,center,scale):
    return np.column_stack((x,known,np.where(known,np.clip((values-center)/scale,-3,3),0)))


def read():
    root = default_data_dir()
    rows = load(root)
    frames = []
    for r in rows:
        t = json.loads((root/'matches'/(r['stamp']+'.json')).read_bytes())
        f = t['final_snapshots'][-1]
        before = next((s for s in reversed(t['final_snapshots'])
                       if s.get('own_clicks_before') == 0),None) if t.get('our_bids') else None
        r['menu'] = menus(t,r['rounds'],f['at'])
        r['rates'] = observations(t)
        r['resolved'] = adjudicate(t,r['menu'])
        r['public'] = public_facts(t.get('round_snapshots', []))
        r['budget'] = int(t['limits']['clue_budget'])
        frames.append(dict(f,metadata=t.get('fact_display_precision') or {},prior=before))
    return rows,frames


def market(frames):
    # Fixed rival path sensitivity only. Not supplied to any clue policy.
    quote = np.array([f.get('rival_highest_seen') or 0 for f in frames])/1e6
    early = np.array([f.get('round_no') == 2 for f in frames],float)
    return np.column_stack((quote,early,quote*early))


def transfer(frame,table,center,scale,model):
    z = vector(table,frame['board'],frame['facts'])
    facts = {(j['scope'],j['group'],j['metric']):j['value'] for j in frame['facts']}
    known = np.array([[k in facts for k in FACT_KEYS]])
    values = np.array([[facts.get(k,0) for k in FACT_KEYS]])
    return predict(model,enrich(z[None],known,values,center,scale))[0]


def run(rows,frames,repeats,seed):
    history = frozen()['history']
    split = len(history)
    y,preds = evaluate(rows,frames,history)
    edges = [50,80,100,121,156,split,len(rows)]
    policies = [(1,4,2),(3,4,2),(.3,6,2),(1,3,7),(.2,2,1)]
    forecasts = np.zeros((len(policies),len(rows),repeats))
    fixed = np.zeros_like(forecasts)
    signals = market(frames)
    real = np.zeros(len(rows))
    before = np.zeros(len(rows))
    stats = np.zeros((len(policies),len(rows),4))
    for start,end in zip(edges,edges[1:]):
        table = prior(rows[:start])
        rates = sum((r['rates'] for r in rows[:start]),Counter())
        truth = np.array([truth_facts(r['items']) for r in rows[:start]])
        center,scale = truth.mean(0),np.maximum(.1,truth.std(0))
        train = [play(r,r['menu'],rates,weights,repeats,seed+100000+i)
                 for weights in policies for i,r in enumerate(rows[:start])]
        x, known = assemble(train, table)
        x = enrich(x,known,np.repeat(np.stack([p[3] for p in train]),repeats,axis=0),center,scale)
        targets = np.repeat(np.tile(y[:start],len(policies)),repeats)
        model = model_fit(x,targets)
        market_model = model_fit(np.column_stack((x,np.repeat(np.tile(signals[:start],
                                 (len(policies),1)),repeats,axis=0))),targets)
        del x,train
        # Actual-board transfer, without answering any counterfactual card.
        for i in range(start,end):
            real[i] = transfer(frames[i],table,center,scale,model)
            pre = frames[i]['prior']
            if pre and pre.get('board'):
                before[i] = transfer(pre,table,center,scale,model)
        for j,weights in enumerate(policies):
            plays = [play(rows[i],rows[i]['menu'],rates,weights,repeats,seed+i) for i in range(start,end)]
            x, known = assemble(plays,table)
            answers = np.repeat(np.stack([p[3] for p in plays]),repeats,axis=0)
            enriched = enrich(x,known,answers,center,scale)
            out = predict(model,enriched)
            fixed[j,start:end] = predict(market_model,np.column_stack((enriched,
                np.repeat(signals[start:end],repeats,axis=0)))).reshape(-1,repeats)
            forecasts[j,start:end] = out.reshape(-1,repeats)
            stats[j,start:end] = [[p[4].mean(),p[5].mean(),p[6].mean(),p[2].sum(1).mean()] for p in plays]
        print(start,end,flush=True)
    errors = abs(forecasts/y[None,:,None]-1)*100
    early_dev = np.array([r['rounds']==2 for r in rows])
    early_dev[:50] = early_dev[split:] = False
    best = int(errors[:,early_dev].mean((1,2)).argmin())
    result = dict(seed=seed, repeats=repeats, policies=policies, selected=best,
                  simulation_train=sum(edges[:-1])*repeats*len(policies),
                  simulation_eval=(len(rows)-50)*repeats*len(policies))
    idx = np.arange(len(rows))
    for label,mask in [('overall',idx>=50),('development',(idx>=50)&(idx<split)),('later',idx>=split),
                       ('early',(idx>=50)&np.array([r['rounds']==2 for r in rows])),
                       ('later_early',(idx>=split)&np.array([r['rounds']==2 for r in rows]))]:
        if mask.any():
            result[label] = dict(layouts=int(mask.sum()),simulated_mape=errors[:,mask].mean((1,2)).tolist(),
                                 fixed_quotes_mape=float(100*np.abs(fixed[best,mask]/y[mask,None]-1).mean()),
                                 attempts_wins_cost_numeric=stats[best,mask].mean(0).tolist(),
                                 baseline=score(y[mask],preds['aa61'][mask]),transfer=score(y[mask],real[mask]))
    return result,real,forecasts,before


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=24)
    parser.add_argument('--seed',type=int,default=70)
    parser.add_argument('--out',type=Path,default=Path('dist/early70'))
    args = parser.parse_args()
    rows,frames = read()
    result,real,sim,before = run(rows,frames,args.repeats,args.seed)
    args.out.mkdir(exist_ok=True,parents=True)
    np.savez(args.out/'outputs.npz',real=real,sim=sim,before=before,
             stamps=[r['stamp'] for r in rows],rounds=[r['rounds'] for r in rows])
    (args.out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(result['selected'],result['overall'],result['early'])
