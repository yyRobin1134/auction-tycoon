"""Paired counterfactual model of paid early auction, not a live policy."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from auction_tycoon.synthetic_shadow import encode, describe, predict
from tools.auction_boxes import fit
from tools.auction_skills import simulate, YE, FIONI, NAMES, CATEGORIES
from tools.auction_arena import _simulate, _scenario, _RIVALS, _policy, BASELINE


def branch(items, roles, round_no, trigger, seed, pre=None):
    truth = np.tile(np.array([encode(j, True) for j in items])[None,:,:], (len(roles),1,1))
    rounds = np.full(len(roles), round_no if trigger else 4)
    snipers = np.zeros(len(roles), dtype=int) if trigger else np.full(len(roles), -1)
    def inspect(seen, complete, counts, costs):
        fields = (seen[:,0,:,None] & [1,2,4,8])>0
        shown = np.where(fields, truth, 0)
        pre.append(np.column_stack((describe(shown,complete[:,0]), costs[:,0]/1e5)))
    visible, complete, counts, costs = simulate(
        truth, roles, rounds, np.random.default_rng(seed), snipers=snipers,
        trigger_after_buy=True, before_bonus=inspect if pre is not None else None)
    features = describe(visible.reshape(-1,truth.shape[1],4), complete.reshape(-1,len(CATEGORIES)))
    features = np.column_stack((features, (counts>=0).reshape(-1,2), np.maximum(counts,0).reshape(-1,2)))
    return features, costs, truth[:,:,3].sum(1), snipers


def estimator(train, rng):
    xs, ys = [], []
    for record in train:
        roles = rng.integers(len(NAMES),size=(4,4))
        r = int(rng.choice((2,3,4)))
        x, _, y, _ = branch(record['items'], roles, r, r<4, int(rng.integers(2**32)))
        xs.append(x); ys.append(np.repeat(y,4))
    return fit(np.vstack(xs),np.concatenate(ys),penalty=30)


def selective(records, repeat=32, seed=194):
    """Fit a stop rule on paired simulated differences using only pre-bonus views."""
    records=sorted(records,key=lambda r:r['stamp'])
    if len(records)<241:
        raise ValueError('not enough games to separate estimator, decision and evaluation')
    rng=np.random.default_rng(seed)
    model=estimator(records[:-240],rng)
    group=records[-240:]
    split=120*repeat
    outputs=[]
    for own in (YE,FIONI):
        cases={r:[] for r in (2,3,4)}
        pre={r:[] for r in (2,3)}
        for rec in group:
            roles=rng.integers(len(NAMES),size=(repeat,4))
            roles[:,0]=own
            draw=int(rng.integers(2**32))
            for r in cases:
                x,c,v,s=branch(rec['items'],roles,r,r<4,draw,pre.get(r))
                cases[r].append((predict(model,x).reshape(repeat,4),c,v,s))
        scenario=_scenario(2*split,seed+77,_RIVALS)
        net={}
        for r,values in cases.items():
            estimates,costs,actual,snipers=map(np.concatenate,zip(*values))
            net[r]=_simulate(actual,estimates,costs,_policy(BASELINE),scenario,snipers)[0]
        # Backward induction. Stage 2 may wait for the stage 3 decision.
        future=net[4].copy()
        selected=np.full(len(future),4)
        for r in (3,2):
            x=np.concatenate(pre[r])
            z=np.clip((x-x[:split].mean(0))/x[:split].std(0).clip(.25),-3,3)
            z=np.column_stack((np.ones(len(z)),z))
            target=net[r]-future
            a=z[:split]
            penalty=np.diag([0]+[split*.5]*(a.shape[1]-1))
            weights=np.linalg.solve(a.T@a+penalty,a.T@target[:split])
            choose=z@weights>100000
            selected[choose]=r
            future[choose]=net[r][choose]
        delta=(future-net[4])[split:].reshape(120,repeat).mean(1)
        outputs.append(dict(role=NAMES[own],r2=int(sum(selected[split:]==2)),
                            r3=int(sum(selected[split:]==3)),games=split,
                            net_delta=round(float(delta.mean())),
                            se=round(float(delta.std(ddof=1)/np.sqrt(len(delta))))))
    return outputs


def experiment(records, repeat=8, seed=194):
    records = sorted(records, key=lambda r:r['stamp'])
    train, test = records[:-120], records[-120:]
    if len(train)<1 or len(test)!=120: raise ValueError('need at least 121 chronological layouts')
    rng = np.random.default_rng(seed)
    model = estimator(train,rng)
    outputs = []
    for own in (YE, FIONI):
        prepared = []
        for rec in test:
            roles = rng.integers(len(NAMES),size=(repeat,4)); roles[:,0]=own
            seed1 = int(rng.integers(2**32))
            branches = {}
            for label, r, triggered in (('wait',4,False),('early2',2,True),('early3',3,True)):
                x,c,v,s = branch(rec['items'],roles,r,triggered,seed1)
                branches[label]=(predict(model,x).reshape(repeat,4),c,v,s)
            prepared.append(branches)
        for fee_scale in (0.5, 1, 2):
            for rival_scale in (0.8, 1, 1.2):
                scenario = _scenario(len(test)*repeat,seed+44,_RIVALS)
                scenario = (scenario[0]*rival_scale,*scenario[1:])
                results = {}
                for label, r in (('wait',4),('early2',2),('early3',3)):
                    estimates = np.concatenate([b[label][0] for b in prepared]); costs=np.concatenate([b[label][1] for b in prepared]).astype(float)
                    values=np.concatenate([b[label][2] for b in prepared]); snipers=np.concatenate([b[label][3] for b in prepared])
                    if r<4: costs[:,0] += (fee_scale-1)*({2:150000,3:100000}[r])
                    net, won, _, _ = _simulate(values,estimates,costs,_policy(BASELINE),scenario,snipers)
                    results[label]=(net,won)
                output={'role':NAMES[own],'fee_scale':fee_scale,'rival_scale':rival_scale,'layouts':len(test),'replications_per_layout':repeat}
                for label in results:
                    output[label]={'mean_net':round(float(results[label][0].mean())), 'win_rate':round(float(results[label][1].mean()),4)}
                for label in ('early2','early3'):
                    delta=results[label][0]-results['wait'][0]
                    per_layout=delta.reshape(len(test),repeat).mean(axis=1)
                    output[label]['delta_vs_wait']=round(float(delta.mean()))
                    output[label]['layout_standard_error']=round(float(per_layout.std(ddof=1)/np.sqrt(len(test))))
                outputs.append(output)
    return {'method': 'Synthetic paired branches, fixed complete layouts as simulation environment only. Fit estimator solely on preceding chronological layouts and synthetic private views; final 120 layouts withheld. Shared random seed yields identical round prefix before branch; early ends after target round purchases before public and premium clues, initiator gets random bonus (FIONI three, other roles one), no later rounds. Opponents and random clue deck are proxies. Fees 150000/100000 for rounds 2/3 scaled; arena assumes initiator opens at 600000, five bids, 500000 steps, loser receives quarter of winner loss, all costs paid. Wait means four rounds without other players triggering; not a causal estimate or historical profit. Role skills and clue deck are approximations. Training labels use earlier settled values only.', 'train_layouts':len(train),'test_first':test[0]['stamp'],'test_last':test[-1]['stamp'],'results':outputs}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=None); p.add_argument('--out',type=Path,default=Path('dist/trigger')); p.add_argument('--repeat',type=int,default=8); a=p.parse_args()
    from tools.train_self_play import load, default_data_dir
    records = json.loads(a.data.read_text(encoding='utf8')) if a.data else load(default_data_dir())
    out=experiment(records,a.repeat)
    if len(records)>=241:
        out['selective']=selective(records,a.repeat)
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'paired.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
