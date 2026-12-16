"""Offline-trained estimate of hidden value. No bidding or HUD side effects."""
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile
import numpy as np

from .spatial_price import FACT_KEYS, encode, complete_mask


def context(table, visible, closed):
    """Summarize visible anchors in row-major order. Masked rows are padding."""
    g,c,a,p,row=visible.transpose(2,0,1)
    ok=(g+c+a+p)>0
    zone=1+(row>=4).astype(int)+(row>=6)
    v,_,area,bias,rare=table[zone,g,c,a.clip(0,12)].transpose(2,0,1)
    v=np.where(p>0,p/1e6,v)
    # A small industrial A or audio/collectible S near the tail was
    # disproportionately frequent in high-value layouts. Count soft evidence.
    parts=[]
    back=ok[:,::-1].cumsum(1)[:,::-1]
    fill=((g==3)&(c==2)&(a<=2)) | ((g==4)&((c==4)|(c==5))&(a<=2))
    for mask in (ok,ok&(row>=5),ok&(row>=7),ok&(back<=4)):
        for s in (fill, g==5, (g>0)&(g<=2),g>=3,(a<=2)&(g>=3),area,v,rare,bias):
            parts.append((mask*s).sum(1))
        parts.append((((g>=3)*mask).sum(1)+1)/(((g>0)*mask).sum(1)+2))
        parts.append((((g>=3)*mask).sum(1)-((g>0)*(g<=2)*mask).sum(1)).clip(-4,4))
    for k in range(1,7):
        parts.extend([closed[:,k-1],(c==k).sum(1),((c==k)&(row>=6)).sum(1)])
    return np.column_stack(parts)


def board_features(table, f):
    b=sorted(f['board'],key=lambda j:(j['row'],j['col']))
    visible=np.array([[(*encode(j),j['row']) for j in b] or [(0,)*5]])
    return context(table,visible,complete_mask(f['facts'])[None])[0]


def observed(f):
    fs={(j['scope'],j['group'],j['metric']):j['value'] for j in f['facts']}
    return np.array([fs.get(k,np.nan) for k in FACT_KEYS])


def combine(mx,visible,e,center,spread):
    z=np.clip((visible-center)/spread,-3,3)
    return np.column_stack([mx,np.nan_to_num(z),e,e[:,1]*(1-e[:,0]),np.clip(e[:,1],4.5,8.5)])


@lru_cache(maxsize=1)
def load():
    with np.load(Path(__file__).with_name('hidden_tail.npz'), allow_pickle=False) as f:
        return dict(f)


def infer(model, frame):
    t=frame.get('terminal_shadow') or {}
    base=t.get('aa63')
    quote=frame.get('rival_highest_seen')
    if (not base or not frame.get('board') or not quote or not 0 < quote <= 12_000_000
            or frame.get('round_no') not in (2,3,4) or not (frame.get('seconds') or 0)>0
            or t.get('aa60_cell_bounds') or (frame.get('valuation') or {}).get('whole_total')
            or any(j['scope']=='all' and j['metric']=='per_cell' for j in frame['facts'])):
        return {}
    early=frame['round_no']<4
    x=combine(board_features(model['table'],frame)[None], observed(frame)[None],
              np.array([[early,quote/1e6]]),model['center'],model['spread'])
    z=np.clip((x-model['mu'])/model['sd'],-4,4)
    h=np.tanh(np.einsum('ij,ijk->ik',np.column_stack([np.ones(len(z)),z]),model['w']))
    # The first output estimates the log total. Two auxiliary outputs
    # separately estimate value at hidden anchors and at visible anchors.
    heads=np.einsum('ij,ijk->ik',h,model['v'])
    direct=6e6*np.exp(heads[:,0]).mean()
    hidden,visible=6e6*heads[:,1:].mean(0)
    net=(direct+hidden+visible)/2 if early and min(hidden,visible)>=0 else direct
    if not np.isfinite(heads).all() or not 1e6 < net <= 16e6:
        return {}
    # Low live offers are censored observations of the opponents' ceilings.
    # Preserve the baseline until an observed rival bid reaches 6.1 million.
    gap=np.clip(net-base,-.4*base,.4*base) if quote >= 6_100_000 else 0.
    return dict(aa68_net=round(float(net)), aa68=round(float(base+(.5 if early else .2)*gap)),
                aa68_unseen=round(max(0.,float(hidden))), aa68_visible=round(max(0.,float(visible))))


def trial(frame):
    try:
        return infer(load(),frame)
    except (OSError, BadZipFile, EOFError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return {}
