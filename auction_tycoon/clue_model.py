"""Probability that the current auction offer wins without another raise."""
from functools import lru_cache
import json
from math import exp, log1p
from pathlib import Path


def features(title, price, round_no, highest=0, other_bids=0):
    text = title.lower()
    return [log1p(price / 5000), int(price >= 10000), round_no,
            *[int(word in text) for word in ('完整信息', '总价值', '平均', '占格', '轮廓', '品质',
                                              '品类', '随机', '所有藏品', '最高', 'z级', 's级')],
            int(bool(highest)), other_bids, (price - (highest or 0)) / 1000]


@lru_cache(maxsize=1)
def load_model():
    return json.loads(Path(__file__).with_name('clue_model.json').read_bytes())


def probability(model, title, price, round_no, highest=0, other_bids=0):
    x = features(title, price, round_no, highest, other_bids)
    logit = model['offset'] + sum(a * b for a, b in zip(x, model['weights'], strict=True))
    return round(1 / (1 + exp(-max(-20, min(logit, 20)))), 4)


def annotate(cards, round_no):
    if round_no not in (1, 2, 3, 4):
        return
    try:
        model = load_model()
        active = sum(bool(card.get('highest')) for card in cards)
        for card in cards:
            if card['status'] == 'available' and card['text'] and 0 < (card['price'] or 0) <= 100000:
                highest = card.get('highest') or 0
                if 0 <= highest < card['price']:
                    card['win_at_offer'] = probability(model, card['text'], card['price'], round_no,
                                                       highest, active - bool(highest))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
        return


def tie_score(title, price, round_no, highest=None, other_bids=0):
    if round_no not in (1, 2, 3, 4) or not title or not price:
        return 0
    if not 0 <= (highest or 0) < price:
        return 0
    try:
        return round(100 * probability(load_model(), title, price, round_no, highest, other_bids))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
        return 0
