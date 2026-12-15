"""Terminal action values for a single current menu. No hidden items or future observations."""
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

from .facts import clue_scope, question_metric, scoped_reveal, COMPLEMENT, is_highest_grade_question
from .spatial_price import FACT_KEYS, encode
from .synthetic_shadow import CATEGORIES, GRADES


# The policy sees title, price, visible categories and previous answers only.
@lru_cache(512)
def parse(title):
    text = title.lower()
    scope = clue_scope(text)
    if is_highest_grade_question(text):
        return None  # A bound on quality does not locate an item.
    if scope and '随机' not in text and (*scope, question_metric(text)) in FACT_KEYS:
        return ('fact', FACT_KEYS.index((*scope, question_metric(text))), 0)
    bits = 15 if '完整' in text else sum(v for k,v in [('品质',1),('品类',2),('轮廓',4)]
                                    if k in text.split('藏品')[-1])
    if not bits:
        return None
    if scoped_reveal(text) and scope and scope[0] in ('category','grade'):
        return (*scope, bits | (1 if scope[0] == 'grade' else 2))
    if '随机选择1种品类' in text:
        return ('random_category', 1, bits)
    for key, kind in [('最高价值','price'),('最高品质','grade_max'),('占格最多','size')]:
        if key in text:
            return (kind,1,bits)
    count = re.search(r'随机显示([1-9])件藏品',text)
    if count:
        return ('random', int(count[1]), bits)


def inputs(spec, visible, facts, closed, turn, phase, budget, price, readings):
    """Vectorized shared features. The caller masks unrevealed fields with zero."""
    kind, arg, bits = spec
    grade, cat, area, exact = visible[:, :, :4].transpose(2, 0, 1)
    n = len(visible)
    valid = budget >= price
    scope = group = metric = ''
    paired = np.zeros(n, bool)
    match = np.zeros_like(grade, bool)
    if kind == 'fact':
        scope, group, metric = FACT_KEYS[arg]
        valid &= ~facts[:, arg]
        pair = scope, group, COMPLEMENT.get(metric)
        if pair in FACT_KEYS:
            paired = facts[:, FACT_KEYS.index(pair)]
    elif kind in ('grade', 'category'):
        scope, group = kind, arg
    if scope == 'category':
        k = CATEGORIES.index(group)
        match = cat == k+1
        if kind == 'category' and bits != 15:
            valid &= ~closed[:, k]
        if metric == 'per_item':
            paired = closed[:, k]
    elif scope == 'grade':
        match = grade == GRADES.index(group)+1
    elif scope == 'size':
        match = area == int(group)
    elif scope == 'all':
        match = grade+cat+area+exact > 0
    # No hidden item counts: only count slots with at least one observed field.
    if kind == 'random':
        count = arg / 4
    else:
        count = 0
    identity = [kind == k for k in ('fact','random','category','grade','random_category',
                                    'price','grade_max','size')]
    identity += [bool(bits & b) for b in (1,2,4,8)]
    identity += [scope == k for k in ('all','grade','category','size')]
    identity += [metric == k for k in ('per_item','per_cell','total','count','cells')]
    identity += [group == g for g in GRADES] + [count, count * (bits == 15)]
    static = np.broadcast_to(np.array(identity, float), (n,len(identity)))
    coverage = area.sum(1)/120
    known = facts.sum(1)/8
    # Historical termination truncates the simulator, never the policy's input.
    left = (2*(4-turn)+int(phase == 'buy'))/7
    future = np.minimum(left, np.maximum(0, budget-price)/42000)
    observed = np.where(facts, readings, 0.)
    z = FACT_KEYS.index(('grade','Z','count'))
    s = FACT_KEYS.index(('grade','S','count'))
    premium = np.column_stack((facts[:,z],observed[:,z]/3,observed[:,z+1]/15,
                               observed[:,z+3]/4e6, facts[:,s],observed[:,s]/12,
                               observed[:,s+1]/36,observed[:,s+3]/4e6,
                               observed[:,-2]/35,observed[:,-1]/60000))
    density = (grade>=4).sum(1)/np.maximum(1,(grade>0).sum(1))
    state = np.column_stack((np.ones(n), coverage, (grade>0).sum(1)/35,
                             (grade>=4).sum(1)/15, (grade==5).sum(1)/3,
                             (exact>0).sum(1)/10, exact.sum(1)/6e6, known, closed.sum(1)/6,
                             match.sum(1)/10, (match & (grade>=4)).sum(1)/6, paired,
                             future, np.full(n, phase=='clue'), budget/100000,
                             premium, density, (area*(grade>=4)).sum(1)/50,
                             (match*area).sum(1)/30, np.full(n,turn/4)))
    # Interactions distinguish late reveals from the same card on a blank board.
    return np.column_stack((state, static, static*(coverage[:,None]-.5),
                            static*(future[:,None]-.5), static*known[:,None],
                            static*(density[:,None]-.4))), valid


def advantage(model, x, price, probability):
    """Value relative to skipping, in thousands of coins. Pay only on success."""
    gross = np.clip(x @ model['weights'], -150., 300.)
    return (gross - price / 1000) * probability


@lru_cache(maxsize=1)
def load_policy():
    model = json.loads(Path(__file__).with_name('clue_decision.json').read_bytes())
    model['weights'] = np.asarray(model['weights'], float)
    if (model['format'] != 2 or model['weights'].ndim != 1
            or not np.isfinite(model['weights']).all()):
        raise ValueError('invalid clue policy')
    return model


def recommend(clues, board, known, turn, phase, remaining, budget, plan, eligible,
              tracked=None, reserved=0, *, model=None):
    """Return a shadow recommendation restricted to the live plan's legal offers."""
    from .strategy import clue_rejection
    from .clue_model import tie_score
    if phase not in ('buy', 'clue') or turn not in (1,2,3,4) or not clues:
        return None
    if model is None:
        model = load_policy()
    cash = remaining + reserved
    visible = np.array([[encode(vars(j)) for j in board] or [(0,0,0,0)]])
    keys = {(f.scope,f.group,f.metric):f.value for f in known}
    facts = np.array([[k in keys for k in FACT_KEYS]])
    readings = np.array([keys.get(k,0) for k in FACT_KEYS])
    closed = np.array([[bool(keys.get(('category',c,'complete'))) for c in CATEGORIES]])
    allowed = {c.slot for c in eligible}
    values = []
    best, score = None, 0.
    comparable = True
    for card in clues:
        spec = parse(card.text)
        permitted = card.slot in allowed and not clue_rejection(
            card,plan.priorities[card.text],plan.price_limits.get(card.text),
            remaining,budget,tracked,reserved)
        if spec is None:
            comparable &= not permitted
            continue
        x, valid = inputs(spec,visible,facts,closed,turn,phase,np.array([cash]),card.price,readings)
        probability = 1.
        if phase == 'clue':
            others = sum(bool(c.highest) for c in clues if c.slot != card.slot)
            probability = tie_score(card.text,card.price,turn,card.highest,others)/100
            if probability == 0:
                probability = model['rates'].get(str(card.price//5000),.25)
        value = float(advantage(model,x,card.price,probability)[0])
        if not np.isfinite(value):
            raise ValueError('invalid action value')
        legal = bool(permitted and valid[0])
        values.append(dict(slot=card.slot,delta=round(value*1000),legal=legal,probability=probability))
        if legal and value > score:
            best, score = card.slot,value
    if not values:
        return None
    slot = plan.chosen.slot if plan.chosen else None
    # A more conservative challenger. Preserve critical clues, ongoing offers,
    # total cost and the right to decline. Only change a close economic choice.
    guarded = slot
    if (comparable and tracked is None and slot is not None and best is not None
            and best != slot):
        old = plan.chosen
        new = next(c for c in clues if c.slot == best)
        baseline = next((v['delta'] for v in values if v['slot'] == slot and v['legal']),None)
        old_voi, new_voi = plan.voi_evals.get(slot), plan.voi_evals.get(best)
        if (baseline is not None and new.price <= old.price and old_voi and new_voi and new_voi.supported
                and old_voi.supported and new_voi.net_value > 0
                and not old_voi.kind.startswith(('all_', 'grade_Z_')) and plan.priorities[old.text] < 6
                and score * 1000 - baseline > 15000 + max(0,old_voi.net_value-new_voi.net_value)):
            guarded = best
    return dict(mode='shadow',slot=best if comparable else None,comparable=comparable,
                guarded_slot=guarded,actions=values,skip=0,version=model['format'])


def record_recommendation(*args):
    try:
        return recommend(*args)
    except (KeyError, OSError, ValueError, TypeError, ArithmeticError, IndexError, AttributeError):
        # No optional file or malformed observation may interrupt an auction.
        return None


def select_guarded(original, eligible, result, enabled):
    if original is None or not enabled or not result or not result['comparable']:
        return original
    slot = result['guarded_slot']
    if slot == original.slot or not any(a['legal'] and a['slot'] == slot for a in result['actions']):
        return original
    return next((c for c in eligible if c.slot == slot and c.price <= original.price),original)
