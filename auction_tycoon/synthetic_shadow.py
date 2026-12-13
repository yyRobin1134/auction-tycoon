"""Shared simulation features and recording-only estimate. No bidding side effects."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

GRADES = ('C', 'B', 'A', 'S', 'Z')
CATEGORIES = ('日用服饰', '工业物资', '战术装备', '珠宝饰品', '收藏纪念', '音像文件')
SIZES = (1, 2, 4, 6, 9, 12)


def encode(item, full=False):
    grade, cat = item.get('grade'), item.get('category')
    return (GRADES.index(grade)+1 if grade in GRADES else 0,
            CATEGORIES.index(cat)+1 if cat in CATEGORIES else 0,
            item['width']*item['height'] if full else item.get('cells') or 0,
            item['price'] if full else item.get('exact_price') or 0)


def describe(visible, complete=None):
    """Input is (batch, slots, 4). Zero represents unknown, including padded slots."""
    g, c, size, price = visible.transpose(2, 0, 1)
    known = (g > 0).sum(1)
    cells = size.sum(1)
    if complete is None:
        complete = np.zeros((len(visible),len(CATEGORIES)), dtype=bool)
    features = [known, cells, (c > 0).sum(1), (visible.any(2)).sum(1),
                (price > 0).sum(1), price.sum(1)/1e6, price.max(1)/1e6]
    for i in range(1, len(GRADES)+1):
        mask = g == i
        features += [mask.sum(1), (size*mask).sum(1)]
    for i in range(1, len(CATEGORIES)+1):
        mask = c == i
        features += [mask.sum(1), (size*mask).sum(1), (mask & (g >= 4)).sum(1)]
    features.extend((size == i).sum(1) for i in SIZES)
    for i in (3,4,5):
        for area in SIZES:
            features.append(((g == i) & (size == area)).sum(1))
        for cat in range(1,len(CATEGORIES)+1):
            features.append(((g == i) & (c == cat)).sum(1))
    features.extend([(g >= 4).sum(1) / np.maximum(known, 1),
                     ((g >= 4)*size).sum(1)/np.maximum(cells,1)])
    for i in range(len(CATEGORIES)):
        features.extend((complete[:,i],complete[:,i] * (c == i+1).sum(1)))
    return np.column_stack(features).astype(float)


def complete_mask(facts):
    complete = {f['group'] for f in facts if f['scope']=='category' and f['metric']=='complete' and f['value']}
    return np.array([c in complete for c in CATEGORIES])


def observed(board, facts=()):
    return describe(np.array([[encode(j) for j in board] or [(0,0,0,0)]]), complete_mask(facts)[None,:])[0]


def predict(model, x):
    z = np.clip((x-model['mean'])/model['scale'], -4, 4)
    return np.exp(np.clip(model['coef'][0] + z@model['coef'][1:], -1, 3))*1e6


@lru_cache(maxsize=1)
def _model():
    return json.loads(Path(__file__).with_name('synthetic_model.json').read_bytes())


def shadow(board, facts, base):
    if not base or base < 1_000_000 or not board:
        return {}
    try:
        model = _model()
        estimate = float(predict(model['estimator'], observed(board, facts)))
        value = base*np.exp(model['blend_weight']*np.clip(np.log(estimate/base), -.35, .35))
        if not np.isfinite([estimate,value]).all() or estimate <= 0:
            return {}
        return {'aa58_sim': round(estimate), 'aa58': round(float(value))}
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, IndexError):
        return {}
