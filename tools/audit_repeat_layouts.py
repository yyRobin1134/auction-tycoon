"""Offline, chronological retrieval experiment; never used by the live estimator.

Only board observations enter retrieval. Historical settlements are eligible after
strictly earlier timestamps. Unique attribute/geometry matches are hypotheses,
not proof that two boards have the same hidden items or total.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.tier_completion import position

ROOT = Path(__file__).resolve().parents[1]


def historical_layout(row):
    """Return usable settled entries keyed by anchor, or reject uncertain data."""
    items = row['items']
    if not items or any(i.get('ambiguous') or not all(i.get(k) is not None for k in
                           ('row', 'col', 'width', 'height', 'grade', 'category', 'price'))
                        for i in items):
        return None
    if sum(i['price'] for i in items) != row['actual']:
        return None
    out = {position(i): i for i in items}
    if len(out) != len(items):
        return None
    occupied = set()
    for item in items:
        w, h, r, c = (item[k] for k in ('width', 'height', 'row', 'col'))
        if not (w > 0 and h > 0 and 0 <= r < 10 and 0 <= c < 12 and r+h <= 10 and c+w <= 12):
            return None
        cells = {(y, x) for y in range(r, r+h) for x in range(c, c+w)}
        if occupied & cells:
            return None
        occupied.update(cells)
    return out


def compatible(board, layout):
    """Check every visible observation; missing fields provide no evidence."""
    if layout is None or not board:
        return False
    anchors = set()
    for obs in board:
        if (obs.get('row') is None or obs.get('col') is None
                or not 0 <= obs['row'] < 10 or not 0 <= obs['col'] < 12):
            return False
        pos = position(obs)
        if pos in anchors or pos not in layout:
            return False
        anchors.add(pos)
        item = layout[pos]
        for field in ('grade', 'category'):
            value = obs.get(field)
            if value is not None and value != item[field]:
                return False
        value = obs.get('exact_price')
        if value is not None and value != item['price']:
            return False
        if obs.get('cells') is not None and obs['cells'] != item['width']*item['height']:
            return False
        if obs.get('outline_confirmed'):
            if any(obs.get(k) is None or obs[k] != item[k] for k in ('width', 'height')):
                return False
        cells = obs.get('visible_cells') or []
        r, c, w, h = (item[k] for k in ('row', 'col', 'width', 'height'))
        if any(not (r <= y < r+h and c <= x < c+w) for y, x in cells):
            return False
    return True


def strong(board):
    """Fixed predeclared minimum evidence; not tuned to observed outcomes."""
    return (len(board) >= 8
            and sum(bool(i.get('outline_confirmed')) for i in board) >= 5
            and sum(i.get('grade') is not None for i in board) >= 5
            and sum(i.get('category') is not None for i in board) >= 5)


def retrieve(board, history):
    """History is a sequence of (layout, historical total) pairs."""
    if not strong(board):
        return None
    matches = [(layout, value) for layout, value in history if compatible(board, layout)]
    return matches[0] if len(matches) == 1 else None


def signature(layout):
    return tuple(sorted((p, *(i[k] for k in ('width', 'height', 'grade', 'category', 'price')))
                        for p, i in layout.items()))


def remask(row, rng):
    """Apply a deterministic randomized mask to full settlement data.

    The item anchors remain visible. Each other field is independently retained
    with probability 0.65; this is a stress test, not a model of live reveals.
    """
    board = []
    for i in row['items']:
        outline = rng.random() < .65
        board.append(dict(row=i['row'], col=i['col'],
                          width=i['width'] if outline else None,
                          height=i['height'] if outline else None,
                          outline_confirmed=outline, visible_cells=[[i['row'], i['col']]],
                          grade=i['grade'] if rng.random() < .65 else None,
                          category=i['category'] if rng.random() < .65 else None,
                          exact_price=None))
    return board


def metrics(actual, estimate):
    if not actual:
        return {'n': 0, 'mae': None, 'mape': None}
    a, p = np.asarray(actual), np.asarray(estimate)
    return {'n': len(a), 'mae': float(np.mean(abs(a-p))),
            'mape': float(np.mean(abs(a-p)/a))}


def audit(rows, pairs):
    if len({r['stamp'] for r in rows}) != len(rows) or any(
            rows[i]['stamp'] >= rows[i+1]['stamp'] for i in range(len(rows)-1)):
        raise ValueError('rows must have unique, strictly increasing timestamps')
    for start, end in ((217, 289), (289, 409)):
        pair = pairs[start]
        if len(pair) != end-start or not np.array_equal(pair[:, 0], [r['actual'] for r in rows[start:end]]):
            raise ValueError('baseline mismatch or changed row order')
    history = []
    matches = {}
    synthetic = {'attempts': 0, 'with_prior_same_layout': 0, 'without_prior_same_layout': 0,
                 'matched': 0, 'same_layout': 0, 'other_layout': 0,
                 'false_match_without_prior_same_layout': 0}
    live_layouts = {'verifiable': 0, 'same_layout': 0, 'other_layout': 0}
    prior_signatures = set()
    rng = random.Random(7301)
    for idx, row in enumerate(rows):
        # Retrieval takes only board observations and strictly prior layouts/totals.
        result = retrieve(row['f']['board'], history)
        if result is not None:
            matches[idx] = result[1]
        current = historical_layout(row)
        if result is not None and current is not None:
            live_layouts['verifiable'] += 1
            key = 'same_layout' if signature(result[0]) == signature(current) else 'other_layout'
            live_layouts[key] += 1
        if current is not None:
            synthetic['attempts'] += 1
            current_signature = signature(current)
            has_prior = current_signature in prior_signatures
            synthetic['with_prior_same_layout' if has_prior else 'without_prior_same_layout'] += 1
            sim = retrieve(remask(row, rng), history)
            if sim is not None:
                synthetic['matched'] += 1
                label = 'same_layout' if signature(sim[0]) == signature(current) else 'other_layout'
                synthetic[label] += 1
                if label == 'other_layout' and not has_prior:
                    synthetic['false_match_without_prior_same_layout'] += 1
            history.append((current, row['actual']))
            prior_signatures.add(current_signature)
    report = {'history_eligible': len(history), 'all_live_matches': len(matches),
              'live_layout_verification': live_layouts,
              'synthetic_remask': synthetic, 'windows': {}}
    for start, end in ((217, 289), (289, 409)):
        p = pairs[start]
        ids = [i for i in range(start, end) if i in matches]
        y = [rows[i]['actual'] for i in ids]
        aa72 = [p[i-start, 2] for i in ids]
        prior = [matches[i] for i in ids]
        report['windows'][str(start)] = {
            'rows': end-start, 'coverage': len(ids),
            'retrieved': metrics(y, prior), 'aa72_on_matched': metrics(y, aa72),
            'aa72_all': metrics(p[:, 0].tolist(), p[:, 2].tolist()),
            'hybrid_all': metrics(p[:, 0].tolist(), [matches.get(i, p[i-start, 2]) for i in range(start, end)]),
            'exact_total': sum(a == b for a, b in zip(y, prior))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'dist/hidden68/data.json')
    parser.add_argument('--baseline', type=Path, default=ROOT/'dist/aa72')
    args = parser.parse_args()
    rows = json.loads(args.data.read_text(encoding='utf8'))
    pairs = {start: np.load(args.baseline/f'replay-{start}-710/pairs.npy', allow_pickle=False)
             for start in (217, 289)}
    print(json.dumps(audit(rows, pairs), indent=2))


if __name__ == '__main__':
    main()
