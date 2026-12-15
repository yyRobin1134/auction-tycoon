"""Fit one deployment replica using only pre-release reconciled games."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_early_clues import read, play, assemble, enrich, model_fit
from tools.train_masked_price import prior, simulate, descriptor, fit_features, truth_facts


def main():
    rows,_ = read()
    rows = [r for r in rows if r['stamp'] <= '20261214_184126']
    table = prior(rows)
    x,y = simulate(rows,128,65,describe=lambda v,c: descriptor(table,v,c))
    model = fit_features(rows,x,y,128)
    rates = sum((r['rates'] for r in rows),Counter())
    policies = [(1,4,2),(3,4,2),(.3,6,2),(1,3,7),(.2,2,1)]
    games = [play(r,r['menu'],rates,w,24,100073+i) for w in policies for i,r in enumerate(rows)]
    x,known = assemble(games,table)
    truth = np.stack([truth_facts(r['items']) for r in rows])
    center,scale = truth.mean(0),np.maximum(.1,truth.std(0))
    x = enrich(x,known,np.repeat(np.stack([g[3] for g in games]),24,0),center,scale)
    mu,sd,coef = model_fit(x,np.repeat(np.tile([r['actual']/1e6 for r in rows],len(policies)),24))
    np.savez_compressed('auction_tycoon/early_shadow.npz',table=table,mu=mu,sd=sd,early=coef,**model)
    print(len(rows),rows[-1]['stamp'])


if __name__ == '__main__':
    main()
