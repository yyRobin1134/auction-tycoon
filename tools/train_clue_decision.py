"""Paired four-round simulation. Fit only on layouts preceding validation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.clue_decision import inputs, advantage, parse
from auction_tycoon.strategy import ENTRY_FEE, scenario_bid_prices, scenario_rival_quotes
from tools.train_early_clues import (FACT_KEYS, CATEGORIES, GRADES, encode, truth_facts,
    descriptor, prior, play, priority, assemble, model_fit, enrich, predict, chance, read)


def records(path):
    if not path.exists():
        rows, _ = read()
        data = [dict(stamp=j['stamp'],items=j['items'],actual=j['actual'],rounds=j['rounds'],budget=j['budget'],
                     menu=[[t,p,[[title,cost] for title,cost,_ in cards]] for (t,p),cards in j['menu'].items()],
                     public=[[k,list(v)] for k,v in j['public'].items()],
                     resolved=[[*k,v] for k,v in j['resolved'].items()],rates=[[*k,v] for k,v in j['rates'].items()])
                for j in rows]
        path.write_text(json.dumps(data),encoding='utf8')
    data = json.loads(path.read_bytes())
    for r in data:
        r['menu'] = {(t,p):[(name,cost,parse(name)) for name,cost in cards if parse(name)]
                     for t,p,cards in r['menu']}
        r['public'] = {k:{i:truth_facts(r['items'])[i] for i in ids} for k,ids in r['public']}
        r['resolved'] = {(t,name,cost):v for t,name,cost,v in r['resolved']}
        r['rates'] = Counter({(b,win):n for b,win,n in r['rates']})
    if not all(a['stamp'] < b['stamp'] for a,b in zip(data,data[1:])):
        raise ValueError('invalid chronological order')
    return data


def judge(rows, rates, seed):
    table = prior(rows)
    truth = np.array([truth_facts(r['items']) for r in rows])
    center, scale = truth.mean(0), np.maximum(truth.std(0),.1)
    reps = 16
    plays = [play(r,r['menu'],rates,w,reps,seed+i)
             for w in [(1,4,2),(4,2,2),(.3,6,2),(1,2,7)] for i,r in enumerate(rows)]
    x, known = assemble(plays,table)
    features = enrich(x,known,np.repeat(np.stack([p[3] for p in plays]),reps,axis=0),center,scale)
    targets = np.repeat(np.tile([r['actual']/1e6 for r in rows],4),reps)
    return table,center,scale,model_fit(features,targets)


def reveal_mask(truth, spec, rank, cat):
    kind,arg,bits = spec
    if kind == 'category':
        return truth[:,1] == CATEGORIES.index(arg)+1
    if kind == 'grade':
        return truth[:,0] == GRADES.index(arg)+1
    if kind == 'random_category':
        return truth[:,1] == cat
    eligible = np.ones_like(rank,bool)
    if kind != 'random':
        col = truth[:,{'price':3,'grade_max':0,'size':2}[kind]]
        eligible &= col == col.max()
    return eligible & ((rank+~eligible).argsort(axis=1).argsort(axis=1)<arg)


def compensation(actual, rival_spend):
    return np.maximum(0, rival_spend-actual)//4


def finish(r, visible, closed, facts, spend, evaluator, rivals):
    table, center, scale, model = evaluator
    answer = np.array(truth_facts(r['items']))
    x = descriptor(table,visible,closed)
    estimate = predict(model,enrich(x,facts,answer,center,scale))*1e6
    # A whole-board density is usable even on rare menus absent in judge training.
    cells = np.maximum(visible[:,:,2].sum(1), 105)
    density = FACT_KEYS.index(('all','','per_cell'))
    estimate = np.where(facts[:,density], cells*answer[density], estimate)
    error = abs(estimate/r['actual']-1)
    # Shared scenario rivals are outcomes only, never inputs to the decision.
    pay = scenario_bid_prices(rivals)
    cap = estimate - ENTRY_FEE - spend - 500000
    won = cap[:,None] >= pay
    # A rival's clue fees are hidden. Use entry + quote as a lower bound.
    rebate = compensation(r['actual'],scenario_rival_quotes(rivals)+ENTRY_FEE)
    profit = np.where(won,r['actual']-pay,rebate).mean(1)-ENTRY_FEE-spend
    downside = np.where(won,np.maximum(0,pay-r['actual']),0).mean(1)
    return np.column_stack((error,profit/1000,downside/1000,spend/1000,won.mean(1)))


def episode(r, rates, evaluator, n, seed, policy, branch=False, menu=None, horizons=None):
    """Branch once per decision. Later choices react to each branch's observed state."""
    rng = np.random.default_rng(seed)
    menu = r['menu'] if menu is None else menu
    truth = np.array([(*encode(j,True),j['row']) for j in r['items']])
    readings = np.rint(truth_facts(r['items']))
    width = 1+sum(1+len(cards) for cards in menu.values()) if branch else 1
    ids = np.tile(np.arange(n),width)
    m = len(ids)
    observed = np.zeros((m,len(truth)),np.uint8)
    facts = np.zeros((m,len(FACT_KEYS)),bool)
    closed = np.zeros((m,len(CATEGORIES)),bool)
    order = rng.random((n,len(CATEGORIES))).argsort(axis=1)
    budget = np.full(m,r['budget'],int)
    links = []
    offset = n
    checkpoints = []
    rivals = np.r_[np.arange(3500000,8000001,500000),r['actual']*np.array([.65,.8,.95,1.1])]
    def checkpoint(mass):
        if not mass:
            return
        prefix = np.broadcast_to(truth,(offset,*truth.shape)).copy()
        prefix[:,:,:4] *= (observed[:offset,:,None] & [1,2,4,8])>0
        partial = finish(r,prefix,closed[:offset],facts[:offset],
                         r['budget']-budget[:offset],evaluator,rivals)
        checkpoints.append((mass, partial))
    for t in range(1,r['rounds']+1):
        if t <= 3:
            cat = order[ids,t-1]
            closed[np.arange(m),cat] = True
            observed[truth[None,:,1] == cat[:,None]+1] |= 7
        for phase in ('buy','clue'):
            if horizons and branch and phase == 'clue':
                checkpoint(horizons.get((t,False),0))
            if phase == 'clue':
                for k in r['public'].get(t,{}):
                    facts[:,k] = True
            cards = menu.get((t,phase),())
            rank = rng.random((n,len(truth)))
            category = rng.integers(1,len(CATEGORIES)+1,size=(n,1))
            lottery = rng.random(n)[ids]
            explore = rng.random((n,4))[ids]
            if not cards:
                continue
            visible = truth[None,:,:4]*((observed[:,:,None] & [1,2,4,8])>0)
            scores = [np.zeros(m)]
            actions = []
            for j,card in enumerate(cards,1):
                title,price,spec = card
                prob = chance(rates,price) if phase=='clue' else 1.
                x, valid = inputs(spec,visible,facts,closed,t,phase,budget,price,readings)
                if callable(policy):
                    value = np.zeros(m)
                elif policy is None:
                    value = np.full(m,priority(card,(1,4,2),rates,phase))
                elif policy == 'skip':
                    value = np.zeros(m)
                else:
                    value = advantage(policy,x,price,prob)
                if branch:
                    value = np.where(explore[:,0] < .35, explore[:,j]-.25, value)
                    links.append((x[:n][valid[:n]],np.arange(n)[valid[:n]]+offset,j*n,price))
                scores.append(np.where(valid,value,-np.inf))
                actual = (r['resolved'].get((t,title,price)) if menu is r['menu'] else None) if phase=='clue' else True
                success = lottery < prob if actual is None else np.full(m,actual,bool)
                actions.append((spec,price,success))
            chosen = np.argmax(scores,axis=0)
            if callable(policy):
                assert n == 1 and not branch
                chosen[0] = policy(cards,r,visible[0],facts[0],closed[0],int(budget[0]),t,phase)
            if branch:
                # These copies followed exactly the main trajectory until now.
                chosen[offset:offset+n] = 0
                for j in range(1,len(cards)+1):
                    start = offset+j*n
                    chosen[start:start+n] = np.where(np.isfinite(scores[j][:n]),j,0)
                    # Train conditional on acquiring. The win probability is applied at inference.
                    actions[j-1][2][start:start+n] = True
                offset += (1+len(cards))*n
            for j,(spec,price,success) in enumerate(actions,1):
                act = (chosen==j)&success
                if not act.any():
                    continue
                budget[act] -= price
                kind,arg,bits = spec
                if kind=='fact':
                    facts[act,arg] = True
                else:
                    reveal = reveal_mask(truth,spec,rank,category)
                    if reveal.ndim==2:
                        reveal = reveal[ids]
                    observed[act[:,None]&reveal] |= bits
                    if kind=='category' and bits&7 == 7:
                        closed[act,CATEGORIES.index(arg)] = True
        if horizons and branch and 2 <= t < r['rounds']:
            # Future branches have not acted yet. Evaluate the prefix once per
            # possible stopping round using identical random draws for all actions.
            checkpoint(horizons.get((t,True),0))
    assert budget.min() >= 0 and offset == m
    visible = np.broadcast_to(truth,(m,*truth.shape)).copy()
    visible[:,:,:4] *= (observed[:,:,None] & [1,2,4,8])>0
    outcomes = finish(r,visible,closed,facts,r['budget']-budget,evaluator,rivals)
    samples = []
    for x,idx,delta,price in links:
        if not len(idx):
            continue
        diff = outcomes[idx+delta]-outcomes[idx]
        if checkpoints:
            weight = horizons[r['rounds'],True]
            total = weight * diff
            for mass, partial in checkpoints:
                if (idx+delta).max() < len(partial):
                    total += mass * (partial[idx+delta]-partial[idx])
                    weight += mass
            diff = total / weight
        samples.append((x,diff,price))
    return outcomes[:n],samples

def collect(rows,rates,evaluator,n,seed,policy=None,augment=False,mix_horizons=False):
    rng = np.random.default_rng(seed)
    pools = {p:[v for r in rows for (_,phase),v in r['menu'].items() if phase==p and v]
             for p in ('buy','clue')}
    samples = []
    horizons = Counter({(4,True):1})
    horizons.update((r['rounds'],(r['rounds'],'clue') in r['menu']) for r in rows)
    for i,r in enumerate(rows):
        menu = None
        mix = augment and mix_horizons
        if mix:
            r = dict(r, rounds=4)
        if augment:
            menu = {(t,p):pool[rng.integers(len(pool))] for t in range(1,r['rounds']+1)
                    for p,pool in pools.items()}
        _,links = episode(r,rates,evaluator,n,seed+i,policy,True,menu,horizons if mix else None)
        samples.extend(links)
    return (np.vstack([j[0] for j in samples]),np.vstack([j[1] for j in samples]),
            np.concatenate([np.full(len(x),p/1000) for x,_,p in samples]))


def fit(data,penalty=0.01,accuracy=2500):
    x,delta,price = data
    # Credit the acquisition fee back exactly once; the selector subtracts its actual offer.
    y = delta[:,1] - .5*delta[:,2] - accuracy*delta[:,0] + price
    y = np.clip(y,-900,900)
    reg = np.eye(x.shape[1])*len(x)*penalty
    w = np.linalg.solve(x.T@x+reg,x.T@y)
    return dict(format=2,weights=w,examples=len(y),accuracy=accuracy,penalty=penalty)


def evaluate(rows,rates,evaluator,n,seed,policy):
    return np.stack([episode(r,rates,evaluator,n,seed+i,policy)[0].mean(0) for i,r in enumerate(rows)])


def report(a):
    return np.round(a.mean(0)*[100,1,1,1,100],3).tolist()


def objective(a):
    return a[:,1] - .5*a[:,2] - 2500*a[:,0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reps',type=int,default=16)
    parser.add_argument('--seed',type=int,default=64)
    parser.add_argument('--out',type=Path,default=Path('dist/q64'))
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--cutoff', help='First held-out match timestamp. Use a fresh cache directory.')
    parser.add_argument('--dev-count',type=int,default=55)
    parser.add_argument('--epochs',type=int,choices=(1,3,6,10),default=10)
    parser.add_argument('--mix-horizons',action='store_true',
                        help='Average simulated action values over possible stopping rounds.')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    rows = records(out.parent/'q64rows.json')
    old = [r for r in rows if r['stamp'] < (args.cutoff or '20261214_233125')]
    split = len(old)-args.dev_count if args.cutoff else 180
    if not 85 < split < len(old) or (args.test and len(old)==len(rows)):
        parser.error('empty training, validation or requested test group')
    warm, train, dev, test = old[:85], old[85:split], old[split:], rows[len(old):]
    rates = sum((r['rates'] for r in warm),Counter())
    evaluator = judge(warm,rates,args.seed)
    print('split',list(map(len,(warm,train,dev,test))),flush=True)
    data = []
    candidates = []
    base = evaluate(dev,rates,evaluator,32,927,None)
    print('reference',report(base),flush=True)
    for epoch in range(args.epochs):
        policy = max(candidates,key=lambda c:c[0])[1] if candidates else None
        data.append(collect(train,rates,evaluator,args.reps,args.seed+epoch*1000,policy,epoch>0,args.mix_horizons))
        if epoch not in (0, 2, 5, 9):
            continue
        batch = [np.concatenate(part) for part in zip(*data)]
        for reg,accuracy in ((.003,2500),(.03,2500),(.01,6000),(.1,6000)):
            model = fit(batch,reg,accuracy)
            result = evaluate(dev,rates,evaluator,32,927,model)
            gain = float(np.mean(objective(result)-objective(base)))
            print(epoch,model['examples'],reg,accuracy,report(result),round(gain,2),flush=True)
            candidates.append((gain,model))
    gain,model = max(candidates,key=lambda c:c[0])
    model.update(rates={str(i):chance(rates,i*5000) for i in range(21)},
                 dev_gain=gain,seed=args.seed,training_end=train[-1]['stamp'],validation_end=dev[-1]['stamp'],
                 weights=model['weights'].tolist())
    (out/'clue_decision.json').write_text(json.dumps(model,indent=2)+'\n',encoding='utf8')
    if args.test:
        results = {}
        for name,p in [('skip','skip'),('reference',None),('learned',model)]:
            a = evaluate(test,rates,evaluator,64,7941,p)
            results[name] = a
            print(name,report(a),flush=True)
        np.savez(out/'results.npz',**results)


if __name__ == '__main__':
    main()
