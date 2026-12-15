"""Evaluate a frozen learned policy on unseen layouts and live-plan legal actions."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.clue_decision import recommend, select_guarded
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.strategy import Clue, ENTRY_FEE
from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.train_clue_decision import (records, judge, evaluate, objective, report,
                                       FACT_KEYS, CATEGORIES, GRADES, truth_facts)


class LivePlan:
    def __init__(self, model=None):
        self.model = model
        self.catalog = load_catalog()
        self.stats = Counter()

    def __call__(self,cards,r,visible,facts,closed,budget,turn,phase):
        # Only occupied slots with a revealed attribute may be located.
        board = []
        for item,(g,c,a,p) in zip(r['items'],visible):
            if not any((g,c,a,p)):
                continue
            row,col = item['row'],item['col']
            w,h = (item['width'],item['height']) if a else (None,None)
            cells = tuple((row+i,col+j) for i in range(h or 1) for j in range(w or 1))
            board.append(BoardItem(row,col,w,h,int(a) or None,GRADES[g-1] if g else None,
                                  CATEGORIES[c-1] if c else None,cells,bool(a),bool(p),int(p) or None))
        board = tuple(board)
        answers = truth_facts(r['items'])
        known = tuple(Fact(*FACT_KEYS[k],round(answers[k])) for k in np.flatnonzero(facts))
        known += tuple(Fact('category',CATEGORIES[k],'complete',1) for k in np.flatnonzero(closed))
        clues = tuple(Clue(i,title,price,(0,0)) for i,(title,price,_) in enumerate(cards))
        dist = simulate_board_scenarios(board,known,self.catalog)
        plan = select_clue_plan(clues,clues,dist.cells,board,known,summarize_distribution(dist),dist,
                                self.catalog,budget,r['budget'],round_no=turn,phase=phase,
                                decision_cost=ENTRY_FEE+r['budget']-budget)
        slot = plan.chosen.slot if plan.chosen else None
        self.stats['decisions'] += 1
        if self.model is not None:
            decision = recommend(clues,board,known,turn,phase,budget,r['budget'],plan,clues,model=self.model)
            if decision and decision['comparable']:
                self.stats['comparable'] += 1
                choice = select_guarded(plan.chosen,clues,decision,True)
                new = choice.slot if choice else None
                if slot != new:
                    self.stats['skip' if new is None else 'switch'] += 1
                slot = new
        return 0 if slot is None else slot+1


def intervals(diff):
    rng = np.random.default_rng(644)
    indices = rng.integers(len(diff),size=(5000,len(diff)))
    return np.round(np.quantile(diff[indices].mean(1),[.025,.975],axis=0),3).tolist()


def compare(a,b):
    delta = np.column_stack(((a[:,0]-b[:,0])*100,a[:,1]-b[:,1],objective(a)-objective(b)))
    return dict(delta=np.round(delta.mean(0),3).tolist(),interval=intervals(delta))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('dist'))
    parser.add_argument('--live',type=int,default=0)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    root = args.out
    rows = records(root/'q64rows.json')
    warm = rows[:85]
    split = next(i for i,r in enumerate(rows) if r['stamp'] >= '20261214_233125')
    group = rows[split:] if args.test else rows[180:split]
    rates = sum((r['rates'] for r in warm),Counter())
    evaluator = judge(warm,rates,64)
    models = [json.loads((root/f'decision{s}'/'clue_decision.json').read_bytes()) for s in (64,65,66)]
    if any(m['training_end']!=rows[179]['stamp'] or m['validation_end']!=rows[split-1]['stamp']
           for m in models):
        raise ValueError('split changed')
    model = dict(models[0],weights=np.mean([m['weights'] for m in models],axis=0).tolist(),
                 members=[{k:m[k] for k in ('seed','examples','penalty','accuracy','dev_gain')} for m in models])
    for k in model['members'][0]:
        model.pop(k)
    (root/'clue_decision.json').write_text(json.dumps(model,indent=2)+'\n',encoding='utf8')
    result = {}
    if args.live:
        for name,policy in [('live',LivePlan()),('guarded',LivePlan(model))]:
            a = np.mean([evaluate(group,rates,evaluator,1,7821+i*1000,policy)
                         for i in range(args.live)],axis=0)
            print(name,report(a),policy.stats,flush=True)
            result[name] = a
        print(compare(result['guarded'],result['live']),flush=True)
    else:
        for name,p in [('skip','skip'),('reference',None),('model',model)]:
            a = np.mean([evaluate(group,rates,evaluator,32,s,p) for s in (7941,8941,9941)],axis=0)
            result[name] = a
            print(name,report(a),flush=True)
        print(compare(result['model'],result['reference']),flush=True)
    print('layouts',len(group),'rounds',Counter(j['rounds'] for j in group))
    np.savez(root/('decision_%s_%s.npz'%('test' if args.test else 'dev','live' if args.live else 'sim')),**result)


if __name__ == '__main__':
    main()
