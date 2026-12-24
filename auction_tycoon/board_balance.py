"""Recording-only calibration of simulated whole boards, trained on round two."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sequence_price import load_sequence
from .synthetic_shadow import complete_mask


FEATURES = 41
Z_CARDS = frozenset({
    '所有z级藏品的总占格数为?格', '所有z级藏品的总数量为?件', '显示所有z级藏品的轮廓',
    '所有z级藏品的平均单件价值为', '所有z级藏品的总价值为',
})


def offered_z(events, stage):
    """Only consider cards already available by the current frame, even if we lost the bid."""
    for event in events:
        if event.get('phase') not in ('buy', 'clue') or not 1 <= (event.get('round_no') or 0) <= stage:
            continue
        for card in event.get('cards') or ():
            if (card.get('status') == 'available' and (card.get('price') or 0) > (card.get('highest') or 0)
                    and str(card.get('text')).lower().replace('？', '?') in Z_CARDS):
                return True
    return False


def menu_evidence(frame):
    """A missing card carries no evidence. Explicit observations take precedence."""
    if frame.get('z_card_offered') is not True:
        return False
    if any(i.get('grade') == 'Z' for i in frame['board']):
        return False
    return not any(f['scope'] == 'grade' and (f['group'] == 'Z' or f['metric'] == 'highest_grade')
                   for f in frame['facts'])


def hidden_premium(items, simulation, board):
    """A hidden item has no observed anchor. A dashed anchor still counts as seen."""
    visible = np.zeros(121, dtype=bool)
    for i in board:
        visible[12*i['row'] + i['col']] = True
    premium = np.r_[False, items[:, 3] > 1_000_000]
    return (premium[simulation['slots']] & ~visible[simulation['anchors']]).any(1)


def board_features(items, slots, quote):
    """Features of candidate layouts only. Monetary inputs are in millions."""
    table = np.vstack([np.zeros((1, 4)), items])
    grade, _, area, price = table[slots].transpose(2, 0, 1)
    price = price / 1e6
    present = grade > 0
    n = present.sum(1)
    total = price.sum(1)
    z = (grade == 5).sum(1)
    s = (grade == 4).sum(1)
    cheap = (grade < 3) & present
    index = np.arange(slots.shape[1])[None, :]
    run = n - np.where(grade >= 3, index+1, 0).max(1)
    first = index < 10
    last = (n[:, None]-index <= 6) & present
    money = (total-6.)/2.5
    count = (n-34)/6
    size = (area.sum(1)-104)/9
    statistics = [
        count, size, z-1.5, (s-10)/3, (cheap.sum(1)-10)/4,
        (price.max(1)-1)*2, (price**2).sum(1)/2, (price >= .6).sum(1)/2,
        run >= 4, np.log1p(run), (price*last).sum(1), (cheap & last).sum(1)/2,
        (cheap & first).sum(1)/2, (price*first).sum(1), (price >= 1.).sum(1),
    ]
    return np.column_stack([
        money, money**2, total < 5., total >= 8., total >= 10.,
        *statistics, *(money*v for v in statistics),
        count**2, size**2, (z-1.5)**2, (s-10)**2/10, money*quote/3, (total-quote)**2/4,
    ])


class BoardBalance:
    def __init__(self, sampler, sequence, saved):
        self.sampler = sampler
        self.sequence = sequence
        self.through = str(saved['through'])
        self.coef = saved['coef']
        if (not sampler.placement or self.through != sampler.through or self.through != sequence.through
                or self.coef.shape != (FEATURES,) or not np.isfinite(self.coef).all()
                or not np.array_equal(sampler.items, saved['items'])
                or not np.array_equal(sampler.shapes, saved['shapes'])):
            raise ValueError('incompatible board calibration')
        self.tilt = float(saved['tilt'])
        if not -.15 <= self.tilt <= .15:
            raise ValueError('invalid round-two tilt')

    def logits(self, simulation, frame):
        slots = simulation['slots']
        totals = simulation['totals']
        quote = frame['rival_highest_seen']/1e6
        delta = self.sequence.correction(slots, simulation['anchors'])
        logits = simulation['logits'] + delta
        if frame['round_no'] == 2:
            logits += board_features(self.sampler.items, slots, quote) @ self.coef
            logits += self.tilt * totals
        else:
            # With more revealed items, halve the log likelihood of the rival bid.
            slope, intercept, sd = self.sampler.market[int(frame['round_no'] < 4)]
            logits += .25*((quote-intercept-slope*totals)/sd)**2
        if menu_evidence(frame):
            # Allow for menu OCR errors. Never force a specific count or price.
            grades = np.r_[0, self.sampler.items[:, 0]]
            logits -= 3. * ~(grades[slots] == 5).any(1)
        return logits

    def estimate(self, previous, simulation, frame):
        if not previous or not simulation or (frame.get('seconds') or 0) <= 0:
            return {}
        stage = frame['round_no']
        quote = (frame.get('rival_highest_seen') or 0)/1e6
        if (stage not in (2, 3, 4) or not 0 < quote <= 12
                or sum(complete_mask(frame.get('facts') or [])) < 2):
            return {}
        base = previous['aa71' if stage == 4 else 'aa73']
        totals = simulation['totals']
        if (previous['through'] != self.through or simulation['through'] != self.through
                or previous['sequence'] != simulation['sequence'] or frame.get('sequence') != previous['sequence']
                or simulation['round_no'] != stage or previous['samples'] != len(totals)):
            raise ValueError('inconsistent board calibration baseline')
        logits = self.logits(simulation, frame)
        if not np.isfinite(logits).any():
            return {}
        weights = np.exp(logits-logits.max())
        weights /= weights.sum()
        ess = 1./float(weights @ weights)
        if not np.isfinite(ess) or ess < 4:
            return {}
        order = totals.argsort()
        cumulative = (weights[order]/totals[order].clip(1)).cumsum()
        median = totals[order[np.searchsorted(cumulative, .5*cumulative[-1])]]
        weight = .70*min(1., ess/32)
        hidden = hidden_premium(self.sampler.items, simulation, frame['board'])
        return dict(aa74=round(base+weight*(median*1e6-base)), aa74_base=int(base),
                    round_no=stage, sequence=previous['sequence'], through=self.through, samples=len(totals),
                    z_card_used=menu_evidence(frame),
                    p_hidden_over_1m=round(float(weights @ hidden), 5),
                    weighted_median=round(median*1e6), effective_samples=round(ess, 1),
                    weight=round(weight, 5), p_below_5m=round(float(weights @ (totals < 5)), 5),
                    p_at_least_8m=round(float(weights @ (totals >= 8)), 5))


@lru_cache(maxsize=1)
def load_balance():
    from .tier_completion import load_placement
    with np.load(Path(__file__).with_name('board_balance.npz'), allow_pickle=False) as saved:
        return BoardBalance(load_placement(), load_sequence(), saved)
