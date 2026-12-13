"""Run with python tools/train_self_play.py. Never writes plugin or live data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.strategy import ENTRY_FEE, BID_STEP, STARTING_BID
from tools.auction_arena import train_arena, evaluate_arena, settle, BASELINE
from tools.auction_boxes import Generator, observed, fit, predict
from tools.data_paths import default_data_dir, reconciled_settlements


def load(root):
    archive, _ = reconciled_settlements(root)
    rows = []
    for stamp, record in sorted((archive or {}).items()):
        path = root/'matches'/(stamp+'.json')
        if not path.exists():
            continue
        data = json.loads(path.read_bytes())
        frames = data.get('final_snapshots')
        if not frames or not frames[-1].get('board'):
            continue
        frame = frames[-1]
        cost = int(frame.get('spend') or ENTRY_FEE)
        if record.get('outcome') == 'won' and cost == record.get('winner_spend'):
            cost -= frame.get('own_offer') or frame.get('highest') or 0
        rows.append(dict(stamp=stamp, items=record['items'], actual=record['blind_box_value'],
                         rounds=max(data.get('rounds_reached') or [frame.get('round_no') or 4]),
                         board=frame['board'], facts=frame.get('facts',[]), cost=max(ENTRY_FEE, cost),
                         opening=next((b['amount'] for b in data.get('rival_bids',[]) if b.get('amount')),0),
                         incumbent=(frame.get('terminal_shadow') or {}).get('aa57'),
                         winner_spend=record.get('winner_spend'),
                         rival=record.get('rival_max_bid'), outcome=record['outcome']))
    return rows


def arrays(rows):
    return np.stack([observed(r['board'],r['facts']) for r in rows]), np.array([r['actual'] for r in rows])


def score(values, predictions):
    errors = np.abs(predictions/values-1)
    return dict(n=len(values), mape=round(100*float(errors.mean()),3),
                within10=int((errors <= .1).sum()), over20=int((errors > .2).sum()))


def train(rows, games, seed):
    gen = Generator(rows)
    batch = gen.generate(games, seed)
    x, y = arrays(rows)
    prior = fit(batch.views[:,0], batch.values)
    models = {'real':fit(x,y), 'sim':prior, 'transfer':fit(x,y,penalty=500,prior=prior),
              'robust':fit(batch.views[:,0],batch.values,robust=True)}
    return models, gen, batch


def groups(x):
    low = (x[:,0] < 15) | (x[:,1] < 50)
    high = (x[:,0] >= 25) & (x[:,1] >= 80)
    return dict(all=np.ones(len(x),bool), high=high, medium=~(low|high), low=low)


def distribution(x,y):
    return dict(value_quartiles=np.percentile(y,[25,50,75]).tolist(),
                known_grades=float(x[:,0].mean()), cells=float(x[:,1].mean()),
                share={k:float(v.mean()) for k,v in groups(x).items()})


def replay(rows, estimates, policy):
    # A fixed last observed rival quote is a censored floor, not a true counterfactual.
    valid = np.array([bool(r['rival']) and r['outcome'] in ('lost','compensated') for r in rows])
    if not valid.any():
        return {}
    rivals = np.array([r['rival'] or 0 for r in rows])[valid]
    costs = np.array([r['cost'] for r in rows])[valid]
    values = np.array([r['actual'] for r in rows])[valid]
    output = {}
    for key,p in [('baseline',BASELINE), ('trained',policy)]:
        won = estimates[valid]*p['multiplier']-p['reserve'] >= rivals + BID_STEP
        payments = np.array([r.get('winner_spend') or 0 for r in rows])[valid]
        net = settle(values, rivals + won*BID_STEP, costs, won,
                     np.where(payments>=rivals,payments-rivals,costs))
        output[key] = dict(n=len(net), wins=int(won.sum()), mean_net=float(net.mean()),
                           losing_wins=int((won & (net<0)).sum()))
    return output


def reference(rows, root):
    path = root/'review/aa57.json'
    frozen = {r['stamp']:r['current'] for r in json.loads(path.read_bytes())['rows']} if path.exists() else {}
    return np.array([r['incumbent'] or frozen.get(r['stamp'],0) for r in rows],float)


def blend(base, est, weight):
    return base*np.exp(weight*np.clip(np.log(est/np.maximum(base,1)), -.35, .35))


def compare(rows, base, forecast, weight):
    x,y = arrays(rows)
    results = {}
    for k,mask in groups(x).items():
        mask &= base > 0
        if mask.any():
            results[k] = {name:score(y[mask],v[mask]) for name,v in (
                ('aa57',base),('synthetic',forecast),('blend',blend(base,forecast,weight)))}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--out', type=Path, default=Path('dist/selfplay'))
    parser.add_argument('--games', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=57)
    parser.add_argument('--generations', type=int, default=10)
    parser.add_argument('--cutoff', default='20261214')
    parser.add_argument('--evaluate', action='store_true', help='Include later real records after model selection')
    args = parser.parse_args()
    if args.games < 100:
        parser.error('at least 100 games required')
    records = load(args.data)
    old = [r for r in records if r['stamp'] < args.cutoff]
    later = [r for r in records if r['stamp'] >= args.cutoff]
    if len(old) < 30:
        parser.error('at least 30 historical layouts required')
    # Rolling-origin validation: regenerate the entire synthetic prior per fold.
    predictions = {}
    validation = []
    blocks = np.array_split(np.arange(len(old)), 5)
    for block in blocks[2:]:
        train_rows = old[:block[0]]
        test = [old[i] for i in block]
        models, _, _ = train(train_rows, args.games, args.seed+int(block[0]))
        x,y = arrays(test)
        validation.extend(test)
        for name,m in models.items():
            predictions.setdefault(name,[]).extend(predict(m,x))
    vx,vy = arrays(validation)
    cv = {name:score(vy,np.array(v)) for name,v in predictions.items()}
    best = min(cv, key=lambda name:cv[name]['mape'])
    base = reference(validation,args.data)
    mask = base > 0
    pred = np.array(predictions[best])
    blends = {w:score(vy[mask],blend(base[mask],pred[mask],w)) for w in (0,.15,.3,.5)} if mask.any() else {}
    weight = min(blends, key=lambda w:blends[w]['mape']) if blends else 0
    models, gen, batch = train(old,args.games,args.seed)
    x,y = arrays(old)
    # Use fresh worlds for policy optimization, independent of the estimator draws.
    play = gen.generate(args.games,args.seed+1)
    openings = [r["opening"] for r in old]
    arena = train_arena(play.values,predict(models[best],play.views),play.costs,args.seed+2,args.generations,openings)
    report = dict(seed=args.seed, games=args.games, cutoff=args.cutoff, train=len(old),
                  validation=cv, blend_validation=blends, blend_weight=weight, estimator=best, arena=arena, real=distribution(x,y),
                  generated=distribution(batch.views[:,0],batch.values))
    if args.evaluate and later:
        lx,ly = arrays(later)
        forecast = predict(models[best],lx)
        report['comparison'] = compare(later,reference(later,args.data),forecast,weight)
        report['test'] = {name:score(ly,predict(m,lx)) for name,m in models.items()}
        report['fixed_rival_proxy'] = replay(later,forecast,arena['policy'])
        report['test_rows'] = [dict(stamp=r['stamp'],actual=r['actual'],estimate=round(v))
                               for r,v in zip(later,forecast)]
    args.out.mkdir(parents=True, exist_ok=True)
    for name,obj in [('report',report),('model',dict(estimator=models[best], blend_weight=weight, policy=arena['policy'],
                                                     trained_on=[r['stamp'] for r in old]))]:
        (args.out/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(cv,best)
    print(arena['policy'],arena['holdout'])
    print(report.get('test'),report.get('fixed_rival_proxy'))


if __name__ == '__main__':
    main()
