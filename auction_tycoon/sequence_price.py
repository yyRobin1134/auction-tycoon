"""Reweight simulated boards by neighboring item prices. No live bidding hooks."""
from functools import lru_cache
from pathlib import Path

import numpy as np


# Remaining items after this anchor in scan order, within a simulated layout.
BOUNDARIES = (1, 3, 7, 12)


def neighbors(items):
    # The zeroth entry is padding, including the end of a board.
    grade, _, _, price = items.T
    return np.r_[0, np.where(grade <= 2, 1, np.where(price < 200_000, 2, 3))].astype(np.int8)


class SequencePrice:
    def __init__(self, pooled, saved):
        self.through = str(saved['through'])
        self.ratios = saved['log_ratio']
        self.groups = neighbors(pooled.items)
        if (not pooled.pooled or self.through != pooled.through
                or not np.array_equal(pooled.items, saved['items'])
                or not np.array_equal(pooled.shapes, saved['shapes'])
                or self.ratios.shape != (4, 4, len(BOUNDARIES)+1, 4, len(pooled.items))
                or not np.isfinite(self.ratios).all()):
            raise ValueError('invalid sequence model')

    def correction(self, slots, anchors):
        """Compute a log density ratio relative to the pooled proposal.

        A slot's successor is another simulated draw, never a future frame.
        Incomplete rows have zero posterior mass before this adjustment.
        """
        width = int((slots > 0).sum(1).max())
        items = slots[:, :width]
        present = items > 0
        remaining = present.sum(1)[:, None]-1-np.arange(width)
        block = np.searchsorted(BOUNDARIES, remaining, side='right')
        successor = np.zeros_like(items, dtype=np.int8)
        successor[:, :-1] = self.groups[items[:, 1:]]
        zone = (anchors[:, :width]//27).clip(0, 3)
        tier = np.arange(len(items))[:, None] % 4
        delta = self.ratios[tier, zone, block, successor, items-1]
        return np.where(present, delta, 0.).sum(1, dtype=float)

    def low_tail(self, slots):
        """Whether the last four simulated anchors are all grade B or C."""
        length = (slots > 0).sum(1)
        indices = (length[:, None]-np.arange(1, 5)).clip(0)
        tail = np.take_along_axis(slots, indices, axis=1)
        return (length >= 4) & (self.groups[tail] == 1).all(1)

    def estimate(self, previous, simulation):
        """Use the same draws as AA72. The previous trial remains untouched."""
        if not previous or not simulation:
            return {}
        if (self.through != previous['through'] or simulation['through'] != self.through
                or previous['sequence'] != simulation['sequence']
                or simulation['round_no'] not in (2, 3)
                or previous['samples'] != len(simulation['totals'])):
            raise ValueError('inconsistent sequence baseline')
        delta = self.correction(simulation['slots'], simulation['anchors'])
        logits = simulation['logits'] + delta
        if not np.isfinite(logits).any():
            return {}
        weights = np.exp(logits-logits.max())
        weights /= weights.sum()
        ess = 1./float(weights @ weights)
        if not np.isfinite(ess) or ess < 4:
            return {}
        totals = simulation['totals']
        order = totals.argsort()
        relative = weights[order]/totals[order].clip(1)
        median = totals[order[np.searchsorted(relative.cumsum(), .5*relative.sum())]]
        base = previous['aa72']
        weight = .75*min(1., ess/32)
        event = self.low_tail(simulation['slots'])
        original = simulation['logits']
        prior = np.exp(original-original.max())
        return dict(aa73=round(base + weight*(median*1e6-base)), aa73_base=base,
                    sequence=previous['sequence'], through=self.through, samples=len(totals),
                    weighted_median=round(median*1e6), mean=round((weights @ totals)*1e6),
                    p_low_tail_base=round(float(prior @ event/prior.sum()), 5),
                    p_low_tail=round(float(weights @ event), 5),
                    effective_samples=round(ess, 1), weight=round(weight, 5))


@lru_cache(maxsize=1)
def load_sequence():
    from .tier_completion import load_pooled
    with np.load(Path(__file__).with_name('sequence_price.npz'), allow_pickle=False) as archive:
        return SequencePrice(load_pooled(), archive)
