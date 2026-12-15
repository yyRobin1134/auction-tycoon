"""Read-only evaluation of frozen policy and paired live shadow records."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import coordinates, tail_trial
from tools.train_role_play import estimates
from tools.train_self_play import default_data_dir, load, score, arrays, groups, Generator
from tools.auction_arena import evaluate_arena
from tools.auction_skills import generate, NAMES


def paired(actual, old, new):
    delta = 100*(np.abs(new/actual-1)-np.abs(old/actual-1))
    rng = np.random.default_rng(58)
    samples = np.concatenate([rng.choice(delta,(100,len(actual))).mean(1) for _ in range(100)])
    return dict(old=score(actual,old),new=score(actual,new),improved=int((delta<0).sum()),
                delta_interval=np.percentile(samples,[2.5,97.5]).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=default_data_dir())
    parser.add_argument('--run',type=Path,default=Path('dist/role100safe'))
    parser.add_argument('--games',type=int,default=10000)
    args = parser.parse_args()
    model = json.loads((args.run/'model.json').read_bytes())
    records = load(args.data)
    old = [r for r in records if r['stamp'] in model['trained_on']]
    later = [r for r in records if r['stamp'] > max(model['trained_on'])]
    report = {'unseen_layouts':len(later)}
    if later:
        # A second simulated check on unseen layouts. Prices and views are still synthetic.
        frozen = Generator(later)
        openings = [r['opening'] for r in old if r['rounds']==4] or [0]
        for seed in (101,202,303):
            play = generate(frozen,args.games,seed,NAMES.index(model['own']))
            est = estimates(model['models'],play)
            report[str(seed)] = evaluate_arena(play.values,est,play.costs,model['policy'],
                                                seed+1,openings,play.snipers)
    live = []
    spatial = {'terminal': [], 'before_bid': []}
    tail = {'terminal': [], 'before_bid': []}
    for r in later:
        t = json.loads((args.data/'matches'/(r['stamp']+'.json')).read_bytes())
        shadow = t['final_snapshots'][-1].get('terminal_shadow') or {}
        if shadow.get('aa57') and shadow.get('aa58'):
            live.append(dict(r,base=shadow['aa57'],new=shadow['aa58']))
        if r['stamp'] > '20261214_104811':
            frames = t['final_snapshots']
            prior = next((f for f in reversed(frames) if f.get('own_clicks_before') == 0), None)
            for label, frame in [('terminal', frames[-1]), ('before_bid', prior if t.get('our_bids') else None)]:
                trial = (frame or {}).get('terminal_shadow') or {}
                if trial.get('aa57') and trial.get('aa60'):
                    spatial[label].append(dict(r, board=frame['board'], facts=frame['facts'],
                                               base=trial['aa57'], new=trial['aa60']))
                    quote = frame.get('rival_highest_seen')
                    value = trial['aa60']
                    if trial.get('aa60_sim') and quote and frame.get('board'):
                        sim = trial['aa60_sim']/1e6
                        point = coordinates(frame['board'], trial['aa57'], quote, sim)
                        candidate = value if trial.get('aa60_cell_bounds') else tail_trial(
                            frame['board'], value, quote, sim, point[3])
                        tail[label].append((r['actual'], value, candidate))
    report['tail_replay'] = {k: paired(*np.asarray(v).T) for k, v in tail.items() if v}
    report['spatial_live'] = {}
    for label, cohort in spatial.items():
        if cohort:
            x, actual = arrays(cohort)
            base, new = (np.array([r[k] for r in cohort]) for k in ('base', 'new'))
            report['spatial_live'][label] = {k: paired(actual[m], base[m], new[m])
                                             for k, m in groups(x).items() if m.any()}
        print(label, len(cohort), 'aa60 live pairs')
    report['paired_live_games'] = len(live)
    if live:
        x,actual = arrays(live)
        base,new = (np.array([r[k] for r in live]) for k in ('base','new'))
        report['paired'] = {k:paired(actual[m],base[m],new[m]) for k,m in groups(x).items() if m.any()}
    (args.run/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(report['paired_live_games'], 'live pairs')
    for seed in ('101','202','303'):
        if seed in report:
            r = report[seed]
            print(seed,round(r['mean_net_delta']),r['trained']['bid_exhaustion'],r['trained']['winner_loss_rate'])


if __name__ == '__main__':
    main()
