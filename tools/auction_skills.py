"""Round-based skill simulation, transcribed from the in-game role selector.

Only the environment sees truth. Clue content, stars, fees and rival choices
are proxies; do not confuse this with reconstruction of historical characters.
"""
from dataclasses import dataclass

import numpy as np

from auction_tycoon.strategy import ENTRY_FEE
from tools.auction_boxes import CATEGORIES, describe, observed

NAMES = ('挽昼','蕾米埃尔','星见雅','薇薇安','卡芙卡','南宫羽','佩洛伊斯','艾莲',
         '赛维里安','叶瞬光','菲欧妮','妮可')
(WAN, REMI, MIYABI, VIVIAN, KAFKA, YU, PEI, ELLEN, SETH, YE, FIONI, NICOLE) = range(len(NAMES))
GRADE, CAT, SHAPE, PRICE = 1, 2, 4, 8
FULL = 15
COLLECT = CATEGORIES.index('收藏纪念')+1
JEWELS = CATEGORIES.index('珠宝饰品')+1
# Surrogate clue deck: number of items, fields, assumed star level.
DECK = np.array([(1,3,3),(2,1,3),(3,2,3),(3,4,3),(1,15,4),(2,7,4),(4,1,4),
                 (3,7,5),(5,4,4),(5,2,4),(2,15,5),(4,3,5)])


def subset(rng, eligible, count):
    rank = np.argsort(np.argsort(rng.random(eligible.shape)+~eligible,axis=-1),axis=-1)
    return eligible & (rank < np.asarray(count)[...,None])


def clue(rng, ids, slots):
    quantity, bits, _ = np.moveaxis(DECK[ids],-1,0)
    return (subset(rng,np.ones(ids.shape+(slots,),bool),quantity)*bits[...,None]).astype(np.uint8)


def start_round(truth, roles, seen, complete, category_order, counts, r, rng):
    """Apply passive reveals before any new round-r clue. Mutates observation only."""
    g = truth[:,None,:,0]
    c = truth[:,None,:,1]
    def reveal(who, which, bits):
        seen[:] |= np.where((roles==who)[...,None] & which,bits,0).astype(np.uint8)
    if r <= 3:
        chosen = category_order[:,:,r-1]
        rows,seats = np.where(roles==YE)
        complete[rows,seats,chosen[rows,seats]-1] = True
        reveal(YE,c==chosen[...,None],GRADE|SHAPE|CAT)
        reveal(MIYABI,g==r,GRADE|SHAPE)
    if r <= 2:
        reveal(NICOLE,c==category_order[:,:,r-1,None],GRADE|CAT)
    if r == 1:
        counts[:,:,0] = np.where(roles==KAFKA,(g==5).sum(2),-1)
        counts[:,:,1] = np.where(roles==ELLEN,(c==COLLECT).sum(2),-1)
        reveal(YU,(c==COLLECT)|(c==JEWELS),SHAPE)
    if r == 2:
        reveal(ELLEN,c==COLLECT,SHAPE)
    if r == 3:
        reveal(ELLEN,c==COLLECT,GRADE|CAT)
        complete[roles==ELLEN,COLLECT-1] = True
    if r == 4:
        reveal(REMI,True,GRADE)
        reveal(NICOLE,(seen & GRADE)>0,SHAPE)
        picks = subset(rng,c==COLLECT,(c==COLLECT).sum(2)//3)
        reveal(ELLEN,picks,FULL)


def simulate(truth, roles, rounds, rng, *, snipers=None, free_schedule=(2,1,0,0),
             trigger_after_buy=False, before_bonus=None):
    n,m,_ = truth.shape
    if (roles.shape != (n,4) or np.any((roles<0)|(roles>=len(NAMES))) or
            rounds.shape != (n,) or np.any((rounds<1)|(rounds>4))):
        raise ValueError('invalid seats or round count')
    if len(free_schedule)!=4 or any(v not in (0,1,2) for v in free_schedule) or sum(free_schedule)>3:
        raise ValueError('at most three extra purchases over four rounds')
    seen = np.zeros((n,4,m),dtype=np.uint8)
    complete = np.zeros((n,4,len(CATEGORIES)),bool)
    counts = np.full((n,4,2),-1)
    costs = np.full((n,4),ENTRY_FEE)
    order = rng.random(complete.shape).argsort(axis=2)+1
    if snipers is None:
        snipers = np.where((rounds>=2)&(rounds<4),rng.integers(4,size=n),-1)
    if np.any((snipers<-1)|(snipers>3)|((snipers>=0)&(rounds<2))):
        raise ValueError('invalid snipe')
    history = []
    bought = np.zeros((n,4,len(DECK)),bool)
    row,seat = np.indices(roles.shape)
    for r in range(1,5):
        active = rounds >= r
        if not active.any():
            break
        actor = np.where(active[:,None], roles, -1)
        start_round(truth,actor,seen,complete,order,counts,r,rng)
        # Sample three distinct offers, score by disclosed star and reveal type only.
        blocked = bought | ((actor==WAN)[...,None] & (DECK[:,2]<4))
        offers = np.argsort(rng.random(bought.shape)+blocked,axis=2)[:,:,:3]
        quality = DECK[offers,2]+rng.random(offers.shape)
        offers = np.take_along_axis(offers,(-quality).argsort(axis=2),axis=2)
        extra = np.where(actor==PEI,free_schedule[r-1],(actor==FIONI)&(r==1))
        for i in range(3):
            ids = offers[:,:,i]
            buy = (actor>=0)&(extra>=i)&~blocked[row,seat,ids]
            bought[row,seat,ids] |= buy
            result = clue(rng,ids,m)*buy[...,None]
            history.append(result)
            seen |= result
            costs += 6000*(buy & ((i==0)|(actor!=PEI)))
        if r in (2,3):
            # One other player's non-public result, never a passive reveal.
            for a,b in zip(*np.where(actor==VIVIAN)):
                other = (b+rng.integers(1,4))%4
                available = [v[a,other] for v in history if v[a,other].any()]
                if available:
                    seen[a,b] |= available[rng.integers(len(available))]
        # A purchase-stage trigger preempts both later phases for all seats.
        continuing = active & ~((snipers >= 0) & (rounds == r) & trigger_after_buy)
        public = rng.integers(len(DECK),size=(n,1))
        seen |= clue(rng,public,m)*continuing[:,None,None]
        bought[row,seat,np.broadcast_to(public,roles.shape)] |= continuing[:,None]
        # At most one premium clue per bidder. Resolve collisions by offered price.
        targets = rng.integers(3,size=(n,4))
        amounts = rng.choice([0,12000,24000,36000],size=(n,4))*continuing[:,None]
        wins = np.zeros((n,4),bool)
        for slot in range(3):
            bid = np.where(targets==slot,amounts,0)
            best = np.argmax(bid+rng.random(bid.shape),axis=1)
            wins[np.arange(n),best] |= bid.max(1)>0
        costs += amounts*wins
        won = clue(rng,rng.integers(4,len(DECK),size=(n,4)),m)*wins[...,None]
        history.append(won)
        seen |= won
        special = wins & (actor==SETH)
        seen |= np.where(subset(rng,np.ones_like(seen,bool),2) & special[...,None],FULL,0).astype(np.uint8)
        sniped = (snipers[:,None]==seat)&(rounds[:,None]==r)
        if before_bonus is not None and sniped.any():
            before_bonus(seen.copy(),complete.copy(),counts.copy(),costs.copy())
        costs += sniped*{1:0,2:150000,3:100000,4:50000}[r]
        for i in range(3):
            grant = sniped & ((i==0)|(roles==FIONI))
            seen |= clue(rng,rng.integers(len(DECK),size=roles.shape),m)*grant[...,None]
    visible = np.where((seen[...,None]&np.array([1,2,4,8]))>0,truth[:,None],0)
    return visible,complete,counts,costs


@dataclass
class RoleGames:
    values: np.ndarray
    views: np.ndarray
    costs: np.ndarray
    roles: np.ndarray
    rounds: np.ndarray
    snipers: np.ndarray


def generate(gen,n,seed,own=YE):
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(gen.records),size=n)
    roles = rng.integers(len(NAMES),size=(n,4))
    if own is not None:
        roles[:,0] = own
    rounds = rng.choice(gen.rounds,n)
    snipers = np.where((rounds>=2)&(rounds<4),rng.integers(4,size=n),-1)
    values, costs = np.empty(n), np.empty((n,4))
    views = np.empty((n,4,len(observed([]))+4))
    for i in np.unique(indices):
        rows = np.flatnonzero(indices==i)
        truth = gen.draw(i,len(rows),rng)[0]
        seen,complete,counts,fees = simulate(truth,roles[rows],rounds[rows],rng,snipers=snipers[rows])
        x = describe(seen.reshape(-1,seen.shape[2],4),complete.reshape(-1,len(CATEGORIES)))
        views[rows] = np.concatenate((x.reshape(len(rows),4,-1),counts>=0,np.maximum(counts,0)),axis=2)
        costs[rows] = fees
        values[rows] = truth[:,:,3].sum(1)
    return RoleGames(values,views,costs,roles,rounds,snipers)
