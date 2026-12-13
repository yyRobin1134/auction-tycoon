"""Train on synthetic agent observations, then evolve a terminal bidding policy."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.auction_skills import generate, NAMES, YE
from tools.auction_boxes import Generator, fit, predict
from tools.auction_arena import train_arena, evaluate_arena
from tools.train_self_play import load, default_data_dir, distribution, score, arrays, compare, reference, replay


def estimates(models, batch):
    result = np.zeros(batch.roles.shape)
    for i, name in enumerate(NAMES):
        mask = batch.roles == i
        result[mask] = predict(models[name],batch.views[mask])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=default_data_dir())
    parser.add_argument('--out',type=Path,default=Path('dist/roleplay'))
    parser.add_argument('--games',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=57)
    parser.add_argument('--generations',type=int,default=12)
    parser.add_argument('--own',choices=NAMES,default=NAMES[YE])
    parser.add_argument('--cutoff',default='20261214')
    args = parser.parse_args()
    if args.games < 1000:
        parser.error('requires at least 1000 games')
    records = load(args.data)
    old = [r for r in records if r['stamp'] < args.cutoff]
    later = [r for r in records if r['stamp'] >= args.cutoff]
    gen = Generator(old)
    batch = generate(gen,args.games,args.seed,own=None)
    models = {}
    for i,name in enumerate(NAMES):
        rows,seats = np.where(batch.roles==i)
        models[name] = fit(batch.views[rows,seats],batch.values[rows],robust=True)
    del batch
    play = generate(gen,args.games,args.seed+1,NAMES.index(args.own))
    est = estimates(models,play)
    openings = [r['opening'] for r in old if r['rounds']==4] or [0]
    arena = train_arena(play.values,est,play.costs,args.seed+2,args.generations,openings,play.snipers)
    report = dict(seed=args.seed,train=len(old),games=args.games,own=args.own,arena=arena,
                  distribution=distribution(play.views[:,0],play.values),roles={})
    stress = {}
    for factor in (.9,1.0,1.1):
        noisy = est.copy()
        noisy[:,1:] *= factor
        stress[str(factor)] = evaluate_arena(play.values[:5000],noisy[:5000],play.costs[:5000],
                                            arena['policy'],args.seed+33,openings,play.snipers[:5000])
    report['stress_in_sample'] = stress
    for i,name in enumerate(NAMES):
        rows,seats = np.where(play.roles==i)
        report['roles'][name] = score(play.values[rows],est[rows,seats])
    # Historical data has no role ID. Use only a matching reveal pattern, never claim identity.
    if args.own == NAMES[YE] and later:
        subset = [r for r in later if sum(f['scope']=='category' and f['metric']=='complete'
                                        and bool(f['value']) for f in r['facts']) >= min(r['rounds'],3)]
        if subset:
            x,y = arrays(subset)
            forecast = predict(models[args.own],np.column_stack((x,np.zeros((len(x),4)))))
            report['category_pattern'] = compare(subset,reference(subset,args.data),forecast,0)
            report['fixed_rival_proxy'] = replay(subset,forecast,arena['policy'])
    args.out.mkdir(parents=True,exist_ok=True)
    for key,data in [('report',report),('model',dict(models=models,policy=arena['policy'],own=args.own,
                                                     trained_on=[r['stamp'] for r in old]))]:
        (args.out/(key+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(arena['policy'],arena['holdout'])
    print(report.get('category_pattern',{}).get('all'))


if __name__ == '__main__':
    main()
