"""Chronological replay and masked training for the recording-only tail model."""
import argparse
from datetime import datetime
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auction_tycoon.hidden_tail import combine, context, observed, infer
from auction_tycoon.board_balance import offered_z
from auction_tycoon.spatial_price import packed_trial
from tools.train_masked_price import prior
from tools.train_self_play import load, default_data_dir, score
from tools.spatial_training import simulate, truth_facts


def dataset(rows,k=96,seed=72):
    rng=np.random.default_rng(seed)
    table=prior(rows)
    tr=[dict(t,board=t['f']['board'],facts=t['f']['facts']) for t in rows]
    T=np.array([truth_facts(t['items']) for t in rows])
    center=T.mean(0);spread=T.std(0).clip(.1)
    know=np.array([observed(t['f']) for t in rows])
    def extras(t):
        return [t['rounds']<4,(t['f']['rival_highest_seen'] or 0)/1e6]
    extra=[]
    x,y=simulate(tr,k,seed,describe=lambda v,c:context(table,v,c),on_mask=lambda plan,hidden:extra.append((plan,hidden)))
    plans,hidden=map(np.concatenate,zip(*extra))
    n=len(rows)
    ids=np.tile(np.arange(n),k)
    actual=np.array([t['actual']/1e6 for t in rows])
    e=np.array([extras(t) for t in rows])
    # quote from a distinct older simulated layout in same value neighborhood
    dist=np.abs(actual[:,None]-actual[None,:])
    np.fill_diagonal(dist,np.inf)
    donors=np.zeros(len(plans),int)
    for early in [False,True]:
        take=e[:,0].astype(bool)==early
        sel=take[plans]
        if not sel.any():
            continue
        count=min(12,int(take.sum())-1)
        if count<1:
            raise ValueError('need multiple layouts per stopping regime')
        nearest=np.argsort(np.where(take[None,:],dist,np.inf),axis=1)[:,:count]
        donors[sel]=nearest[ids[sel],rng.integers(count,size=sel.sum())]
    vis=np.where(np.isfinite(know[plans]),T[ids],np.nan)
    return combine(x,vis,e[donors],center,spread),np.column_stack([y/1e6,hidden/1e6]),dict(table=table,center=center,spread=spread)


def fitnet(X,y,seed,size=48,epochs=7):
    # MLP with mixed objectives in log-space, absolute relative and squared log error
    rng=np.random.default_rng(seed)
    mu=X.mean(0)
    sd=X.std(0).clip(.20)
    X=np.clip((X-mu)/sd,-4,4)
    X=np.column_stack([np.ones(len(X)),X])
    w=[rng.normal(0,.06,(X.shape[1],size)),rng.normal(0,.025,(size,3))]
    m=[v*0 for v in w];v=[z*0 for z in w]
    t=0
    target=np.column_stack([np.log(y[:,0]/6),y[:,1]/6,(y[:,0]-y[:,1])/6])
    for epoch in range(epochs):
        ix=rng.permutation(len(y))
        for a in range(0,len(ix),512):
            b=ix[a:a+512];x=X[b];t+=1
            z=np.tanh(x@w[0]);p=z@w[1];e=p-target[b]
            g=e/len(b); g[:,0]*=(.45+.55*np.exp(e[:,0])/np.hypot(e[:,0],.12)*.27)
            grads=[x.T@((g@w[1].T)*(1-z*z)),z.T@g]
            for i,d in enumerate(grads):
                d+=.002*w[i]
                m[i]=.9*m[i]+.1*d;v[i]=.99*v[i]+.01*d*d
                w[i]-=.003*(np.sqrt(1-.99**t)/(1-.9**t))*m[i]/(np.sqrt(v[i])+1e-7)
    return dict(mu=mu,sd=sd,w=w[0],v=w[1])


def train(rows):
    if len(rows)<17:
        raise ValueError('at least 17 layouts required')
    nets=[]
    for seed in range(203,207):
        x,y,meta=dataset(rows,seed=seed)
        nets.append(fitnet(x,y,seed))
    return dict(**meta,**{k:np.stack([n[k] for n in nets]) for k in nets[0]},
                trained_through=rows[-1]['stamp'])



def live_card(events, frame):
    """Recover menu evidence from older logs without looking beyond the timed frame."""
    def seconds(stamp):
        return datetime.strptime(stamp, '%H:%M:%S.%f')
    try:
        now = seconds(frame['at'])
    except (KeyError, TypeError, ValueError):
        return False
    for event in events:
        try:
            age = (now - seconds(event['at'])).total_seconds() % 86400
        except (KeyError, TypeError, ValueError):
            continue
        if age <= 900 and offered_z([event], frame.get('round_no') or 0):
            return True
    return False


def read(root):
    for row in load(root):
        data=json.loads((root/'matches'/(row['stamp']+'.json')).read_bytes())
        live=next((s for s in reversed(data['final_snapshots']) if (s.get('seconds') or 0)>0),None)
        if live is not None:
            if 'z_card_offered' not in live:
                live = dict(live, z_card_offered=live_card(data.get('clue_events') or (), live))
            yield dict(row,f=live,meta=data.get('fact_display_precision') or {})


def evaluate(model,rows):
    pairs=[]
    for row in rows:
        if row['stamp']<=str(model['trained_through']):
            raise ValueError('test overlaps training')
        f=row['f']
        t=f.get('terminal_shadow') or {}
        base=t.get('aa63') or packed_trial(f,row['meta'])
        if not base:
            raise ValueError('missing baseline '+row['stamp'])
        trial=infer(model,dict(f,terminal_shadow=dict(t,aa63=base)))
        pairs.append((row['actual'],base,trial.get('aa68',base),row['rounds']<4))
    y,b,p,early=np.array(pairs).T
    result={}
    for label,mask in [('all',y>0),('early',early==1),('normal',early==0)]:
        if not mask.any():
            continue
        diff=(abs(p/y-1)-abs(b/y-1))[mask]
        boot=np.random.default_rng(68).choice(diff,(5000,len(diff))).mean(1)
        result[label]=dict(old=score(y[mask],b[mask]),new=score(y[mask],p[mask]),
                           delta_ci95=np.round(np.percentile(boot*100,[2.5,97.5]),3).tolist())
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--data',type=Path,default=default_data_dir())
    cli.add_argument('--out',type=Path,default=Path('dist/hidden68'))
    cli.add_argument('--since',default='20261215_225100')
    args=cli.parse_args()
    rows=list(read(args.data))
    split=sum(r['stamp']<args.since for r in rows)
    if split==len(rows):
        raise ValueError('no later games')
    model=train(rows[:split])
    report=dict(train=split,through=rows[split-1]['stamp'],metrics=evaluate(model,rows[split:]))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report,flush=True)
    np.savez_compressed(args.out/'hidden_tail.npz',**train(rows))


if __name__=='__main__':
    main()
