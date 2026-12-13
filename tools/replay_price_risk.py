"""Replay terminal price risks without private images. Hindsight diagnostics are isolated."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon import valuation as v
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.strategy import ENTRY_FEE
from tools.data_paths import default_data_dir


def predict(frame, profit, catalog):
    board, facts = _parse_board(frame['board']), _parse_facts(frame['facts'])
    dist = v.simulate_board_scenarios(board, facts, catalog)
    locked = {group: amount for scope, group, metrics, _, _, _, amount in dist.groups
              if scope == 'size' and set(metrics) == {'per_item'} and amount is not None}
    before = dist
    if locked:
        with patch.object(v, 'locked_size_total', return_value=None):
            before = v.simulate_board_scenarios(board, facts, catalog)
    baseline = v.summarize_distribution(before).prediction
    new = v.summarize_distribution(dist).prediction
    guard = v.repeat_price_guard(dist)
    z_floor = v.missing_z_display_floor(dist, catalog)
    hud = frame.get('hud') or {}
    shown = hud.get('prediction') or frame['valuation'].get('display_prediction')
    cap = frame.get('cap')
    candidate = shown
    if guard:
        if shown:
            candidate = min(shown, max(hud.get('low') or 0, guard[0]))
        if cap and frame.get('spend') is not None:
            cap = min(cap, max(0, guard[1] - max(ENTRY_FEE, frame['spend']) - profit))
    elif z_floor and shown:
        candidate = max(shown, z_floor)
    result = dict(sequence=frame.get('sequence'), cells=dist.cells, hud=shown, guarded_hud=candidate, z_floor=z_floor,
                  raw_before=baseline, raw_after=new, locked=locked, guard=guard,
                  cap=frame.get('cap'), guarded_cap=cap, exact=frame['valuation'].get('exact_priced'))
    if before.sampled:
        prices = np.average(before.corrected, axis=0, weights=before.weights)
        result['visible_mean'] = round(sum(prices))
        result['unseen_z_mean'] = round(np.average(before.unseen_z_price, weights=before.weights))
        result['categories'] = {str(g): round(np.average((before.corrected * (before.categories == g)).sum(axis=1),
                                weights=before.weights)) for g in np.unique(before.categories)}
    return result


def sums(groups):
    possible = {0}
    for group in groups:
        possible = {before + p for before in possible for p in group}
    return possible


def hindsight_six(frame, settlement, catalog):
    """Only for the sixth fixture. Never used to choose predictions."""
    board = _parse_board(frame['board'])
    counts = Counter(settlement['grade_counts'])
    counts.subtract(j.grade for j in board if j.grade)
    assert +counts == {'S': 4} and not -counts and sum(j.grade is None for j in board) == 4
    occupied = {c for j in board for c in j.visible_cells}
    assert settlement['total_cells'] - len(occupied) == 2
    groups = {k: [] for k in ['six', 'jewel', 'singles', 'collect', 'other']}
    for j in board:
        options = v.outline_candidates(j, catalog, occupied)
        if not j.cells:
            assert max(r.cells for r in options) == 2
        key = ('six' if j.cells == 6 else 'jewel' if j.category == '珠宝饰品' else
               'singles' if j.category == '收藏纪念' and j.cells == 1 else
               'collect' if j.category == '收藏纪念' else 'other')
        groups[key].append({r.price for r in options if r.grade == (j.grade or 'S') and r.cells == (j.cells or 2)})
    assert 885500 in sums(groups['six']) and 40400 in sums(groups['jewel'])
    remaining = settlement['blind_box_value'] - 885500 - 40400
    singles, collect, other = (sums(groups[k]) for k in ('singles', 'collect', 'other'))
    pairs = [(s, c) for s in singles for c in collect if remaining - s - c in other]
    return {name: dict(min=min(values), max=max(values), distinct=len(set(values)))
            for name, values in [('singles', [s for s, c in pairs]), ('collectibles', [s+c for s, c in pairs])]}


def replay(match, stamp, catalog):
    frames = match.get('final_snapshots') or []
    settlement = match.get('settlement') or {}
    if not frames or not settlement.get('blind_box_value') or not frames[-1].get('valuation'):
        return None
    profit = (match.get('limits') or {}).get('profit', 500000)
    result = predict(frames[-1], profit, catalog)
    if stamp.startswith('20261213_'):
        timeline = []
        for row in frames:
            if not row.get('valuation'):
                continue
            sample = predict(row, profit, catalog)
            timeline.append(dict(at=row['at'], seconds=row['seconds'], own_offer=row.get('own_offer'),
                                 remaining=row.get('remaining'), highest=row.get('highest'),
                                 draft=row.get('draft'), **{k: sample[k] for k in
                                 ('sequence', 'hud', 'guarded_hud', 'cap', 'guarded_cap', 'raw_before', 'raw_after')}))
        result['timeline'] = timeline
        result['submitted'] = sum(bool(row.get('submitted')) for row in match['final_decisions'])
        # Stop before any observed own quote, decrement or submitted click, including non-plugin bids.
        valid = []
        for frame in frames:
            if frame.get('own_clicks_before') or frame.get('own_offer') or (frame.get('remaining') or 5) < 5:
                break
            if frame.get('valuation') and (frame.get('seconds') or 0) > 0:
                valid.append(frame)
        if valid:
            result['pre'] = predict(valid[-1], profit, catalog)
    result.update(match=stamp, actual=settlement['blind_box_value'], ready=settlement.get('ready'),
                  final_cells=settlement.get('total_cells'), grade_counts=settlement.get('grade_counts'))
    if stamp == '20261213_092143':
        result['conditional_hindsight'] = hindsight_six(frames[-1], settlement, catalog)
    return result


def stats(rows, key):
    errors = [abs(r[key] - r['actual']) / r['actual'] for r in rows if r[key]]
    return dict(n=len(errors), mape=round(mean(errors)*100, 3) if errors else None,
                within10=sum(e <= .10 for e in errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    args = parser.parse_args()
    catalog = v.load_catalog()
    with zipfile.ZipFile(args.archive) as z:
        if sum(i.file_size for i in z.infolist()) > 400_000_000:
            raise ValueError('Unexpected archive size')
        external = [replay(json.loads(z.read(n)), Path(n).stem, catalog)
                    for n in sorted(z.namelist()) if n.endswith('.json')]
    local = [replay(json.loads(p.read_bytes()), p.stem, catalog)
             for p in sorted((args.data_dir / 'matches').glob('*.json'))]
    result = {}
    for name, batch in [('external', external), ('local', local)]:
        rows = [r for r in batch if r]
        summary = {k: stats(rows, k) for k in ('hud', 'guarded_hud', 'raw_before', 'raw_after')}
        if name == 'external':
            pre = [dict(r['pre'], actual=r['actual']) for r in rows if 'pre' in r]
            summary['before_offer'] = {k: stats(pre, k) for k in ('hud', 'guarded_hud')}
        result[name] = dict(summary=summary, cases=rows, skipped=len(batch)-len(rows))
        print(name, summary)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
