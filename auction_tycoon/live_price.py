"""Prepare layout samples off the UI thread and reprice them on each observed rival bid."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import logging

import numpy as np

from .board_balance import board_features, load_balance, menu_evidence
from .strategy import ENTRY_FEE
from .synthetic_shadow import complete_mask
from .tier_completion import load, load_placement, load_pooled, refine_weights


log = logging.getLogger(__name__)
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='auction-layout')


def guarded_cap(cap, prediction, spend, profit=0):
    """Only veto likely losses. The normal cap already includes the profit reserve.

    Optional supplemental bids must independently cover the requested profit.
    """
    if not cap or not prediction or spend is None:
        return cap
    return min(cap, max(0, prediction-max(ENTRY_FEE, spend)-profit))


def _point(table, logits):
    if not np.isfinite(logits).any():
        return None
    w = np.exp(logits-logits.max())
    ess = float(w.sum()**2/(w @ w))
    if not np.isfinite(ess) or ess < 4:
        return None
    order = table.order
    cumulative = (w[order] / table.denom).cumsum()
    i = order[np.searchsorted(cumulative, .5*cumulative[-1])]
    return round(table.totals[i]*1e6), ess


class _Draws:
    def __init__(self, model, frame, samples, seed, balance=None):
        data = dict(reprice=True)
        model.complete(frame, samples, seed, simulation=data)
        self.fixed = data['fixed']
        self.conflicts = data['conflicts'] if model.pooled else None
        self.totals = data['totals']
        self.order = self.totals.argsort()
        self.denom = self.totals[self.order].clip(1)
        slope, intercept, self.sd = model.market[int(frame['round_no'] < 4)]
        self.expected = intercept+slope*self.totals
        if balance is not None:
            slots = data['slots']
            self.sequence = balance.sequence.correction(slots, data['anchors'])
            if frame['round_no'] == 2:
                # The last two features depend on the quote. Expand them at zero
                # and drop the additive constant shared by all draws.
                features = board_features(model.items, slots, 0.)
                raw = np.r_[0., model.items[:, 3]][slots].sum(1)/1e6
                self.quote_coef = features[:, 0]*balance.coef[-2]/3 - raw*balance.coef[-1]/2
                self.adjust = features @ balance.coef + balance.tilt*self.totals
            else:
                self.adjust = np.zeros_like(self.totals)
            if menu_evidence(frame):
                grade = np.r_[0, model.items[:, 0]]
                self.adjust -= 3.*~(grade[slots] == 5).any(1)

    def market(self, quote):
        return -.5*((quote-self.expected)/self.sd)**2

    def logits(self, quote):
        logits = self.fixed+self.market(quote)
        return logits if self.conflicts is None else refine_weights(logits, self.conflicts)


def eligible(frame):
    shadow = frame.get('terminal_shadow') or {}
    return (frame.get('round_no') in (2, 3, 4) and 0 < (frame.get('seconds') or 0) <= 30
            and bool(frame.get('board')) and not (frame.get('valuation') or {}).get('whole_total')
            and not shadow.get('aa60_cell_bounds')
            and not any(f['scope'] == 'all' and f['metric'] == 'per_cell' for f in frame['facts'])
            and sum(complete_mask(frame['facts'])) >= 2)


def layout_key(frame, metadata):
    # The quote and AA68 are read again at scoring time. Remaining inputs
    # either change the geometry or the probability of a simulated layout.
    board = tuple((i['row'], i['col'], i.get('width'), i.get('height'), i.get('cells'),
                   i.get('grade'), i.get('category'), i.get('exact_price'), i.get('highest_quality'),
                   i.get('highest_value')) for i in frame['board'])
    facts = tuple((f['scope'], f['group'], f['metric'], f['value']) for f in frame['facts'])
    sequence = frame.get('screen_sequence')
    tokens = []
    for scope, group, metric, value in facts:
        if metric == 'per_item' and sequence is not None:
            readings = (metadata or {}).get('|'.join((scope, group, metric)), {}).get(str(value), ())
            tokens.append(frozenset(r.get('raw_token') for r in readings
                                    if r.get('first_screen_sequence') is not None
                                    and r['first_screen_sequence'] <= sequence))
    return frame['round_no'], board, facts, tuple(tokens), menu_evidence(frame)


class LiveBook:
    """An immutable set of draws for one visible board. No outcome fields are needed."""
    def __init__(self, frame, metadata, models=None, samples=4096, seed=710):
        old, pooled, placement, balance = models or (load(), load_pooled(), load_placement(), load_balance())
        if pooled.through != placement.through or placement.through != balance.through:
            raise ValueError('unpaired live models')
        self.through = balance.through
        self.round_no = frame['round_no']
        self.key = layout_key(frame, metadata)
        # A neutral placeholder allows sampling to begin before any rival has bid.
        # Its entire market term is removed in Completion.complete.
        source = dict(frame, rival_highest_seen=0)
        self.original = _Draws(old, source, samples, seed) if self.round_no == 4 else None
        source['fact_display_precision'] = metadata
        self.pooled = _Draws(pooled, source, samples, seed)
        self.layout = _Draws(placement, source, samples, seed, balance)
        self.informative = (any(f['metric'] in ('count', 'cells', 'total', 'per_item') for f in frame['facts'])
                            or any(i.get('highest_quality') or i.get('highest_value') for i in frame['board']))

    def predict(self, base, rival):
        if not (base and 1e6 <= base <= 12e6 and rival and 0 < rival <= 12e6):
            return None
        quote = rival/1e6
        pooled = _point(self.pooled, self.pooled.logits(quote))
        layout = self.layout
        logits = layout.logits(quote)
        placed = _point(layout, logits)
        if not pooled or not placed:
            return None
        sequence = logits+layout.sequence
        if self.round_no == 4:
            original = _point(self.original, self.original.logits(quote))
            reference = round(base+.55*(original[0]-base)) if original else base
            reference = round(reference+.5*(pooled[0]-reference))
        else:
            reference = round(base+(.75 if self.informative else .30)*(pooled[0]-base))
            reference = round(reference+.60*min(1., round(placed[1], 1)/64)*(placed[0]-reference))
            adjacent = _point(layout, sequence)
            if not adjacent:
                return None
            reference = round(reference+.75*min(1., adjacent[1]/32)*(adjacent[0]-reference))
        market = layout.quote_coef*quote if self.round_no == 2 else -.5*layout.market(quote)
        result = _point(layout, sequence+layout.adjust+market)
        if not result:
            return None
        point, ess = result
        prediction = round(reference+.70*min(1., ess/32)*(point-reference))
        if 3_000_000 <= prediction <= 12_000_000:
            return dict(aa74=prediction, aa74_base=reference, through=self.through,
                        effective_samples=round(ess, 1), rival=rival)
        return None


class LiveEstimator:
    """One instance per match. Poll only completed work, never wait during bidding."""
    def __init__(self):
        self.future = self.key = self.last = self.result = None

    def close(self):
        if self.future is not None:
            self.future.cancel()
        self.future = self.key = self.last = self.result = None

    def poll(self, frame, metadata):
        try:
            if not eligible(frame):
                return None
            key = layout_key(frame, metadata)
            if key != self.key:
                self.close()
                if frame['seconds'] <= 2:
                    return None
                self.key = key
                self.future = _WORKER.submit(LiveBook, deepcopy(frame), deepcopy(metadata))
                return None
            if self.future is None or not self.future.done():
                return None
            shadow = frame.get('terminal_shadow') or {}
            inputs = (shadow.get('aa68') or shadow.get('aa63'), frame.get('rival_highest_seen'))
            if inputs != self.last:
                book = self.future.result()
                if book.key != key:
                    return None
                self.result = book.predict(*inputs)
                self.last = inputs
            return dict(self.result, sequence=frame['sequence']) if self.result else None
        except Exception:
            # An optional model or malformed OCR frame must not stall the auction.
            self.future = self.result = None
            log.warning('终拍实时估价不可用，保留原预测和限价', exc_info=True)
            return None
