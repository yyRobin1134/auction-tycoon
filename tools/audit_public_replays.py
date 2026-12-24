"""Read the public Wuwang777/zzz-auction archive locally, without extracting it.

Only the timed final trace is an input. The reported settlement is a scoring
label. Reconstructable layouts are tracked separately from scoreable games.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.facts import parse_fact_details
from auction_tycoon.synthetic_shadow import CATEGORIES, GRADES
from auction_tycoon.tier_completion import SHAPES, load_placement, load_pooled, position, rectangle
from auction_tycoon.sequence_price import load_sequence
from tools.audit_generation_rules import replay
from tools.train_pooled_tier import identity


def read_logs(path):
    """Read only structured one-game logs from a checked-out folder or a GitHub ZIP."""
    limit = 8 * 1024 * 1024
    if path.is_dir():
        for file in sorted(path.rglob('*_log.json')):
            if file.stat().st_size > limit:
                raise ValueError('oversize log')
            yield json.loads(file.read_bytes())
        return
    with ZipFile(path) as archive:
        for file in sorted(archive.infolist(), key=lambda i: i.filename):
            name = PurePosixPath(file.filename)
            if 'backtest_data' in name.parts and name.name.endswith('_log.json'):
                if file.file_size > limit:
                    raise ValueError('oversize log')
                yield json.loads(archive.read(file))


def visible(item):
    # Dashed squares mark anchors. Their reported 1x1 is not a measured shape.
    row, col = item['r'], item['c']
    size = item.get('w'), item.get('h')
    w, h = size if not item['dashed'] and size in SHAPES else (None, None)
    if not (0 <= row < 10 and 0 <= col < 12 and rectangle(12*row+col, w or 1, h or 1)):
        raise ValueError('invalid visible anchor')
    grade = item.get('rarity')
    category = item.get('category')
    return dict(row=row, col=col, width=w, height=h, cells=w*h if w else None,
                grade=grade if grade in GRADES else None,
                category=category if category in CATEGORIES else None,
                exact_price=item.get('exact_value') if item.get('full_info') else None,
                visible_cells=[[row+y, col+x] for y in range(h or 1) for x in range(w or 1)])


def snapshot(trace):
    """Never inspect post-countdown fields, final prediction, own bid as rival, or winner."""
    selected = None
    rival = 0
    for seq, tick in enumerate(trace):
        state = tick['state']
        if state.get('stage') != 'final_bid':
            continue
        if tick.get('timer') == 0:
            break
        if not 0 < (tick.get('timer') or 0) <= 30 or state.get('bid_step') != 500_000:
            continue
        for bid in state.get('bids', ()):
            if bid != state.get('my_bid') and rival < bid <= 12_000_000:
                rival = bid
        if (not state.get('board_occluded') and state.get('board', {}).get('items')
                and state.get('max_round_seen') in (2, 3, 4)):
            selected = (seq, tick, rival)
    if not selected:
        return None
    seq, tick, rival = selected
    state = tick['state']
    board = [visible(i) for i in state['board']['items']]
    if len({position(i) for i in board}) != len(board):
        raise ValueError('duplicate visible anchor')
    facts, meta = {}, {}
    for line in state.get('text_clues', ()):
        for detail in parse_fact_details(line):
            f = detail.fact
            key = '|'.join((f.scope, f.group, f.metric))
            facts[key] = asdict(f)
            if detail.raw_token:
                readings = meta.setdefault(key, {}).setdefault(str(f.value), [])
                readings.append(dict(raw_token=detail.raw_token, first_screen_sequence=seq))
    return dict(sequence=seq, screen_sequence=seq, seconds=tick['timer'],
                round_no=state['max_round_seen'], board=board, facts=list(facts.values()),
                fact_display_precision=meta, rival_highest_seen=rival)


def signature(items):
    return tuple(sorted((position(i), *identity(i)) for i in items))


def layout(log, catalog):
    board = log['settled_board']
    actual = log['settle']['box_value']
    if (board.get('status') != 'complete' or board.get('value_difference') != 0
            or board.get('box_value') != actual):
        return []
    items = [dict(row=i['r'], col=i['c'], width=i['w'], height=i['h'], grade=i['rarity'],
                  category=i['category'], price=i['exact_value']) for i in board['items']]
    if (any(identity(i) not in catalog for i in items) or sum(i['price'] for i in items) != actual
            or sum(i['width']*i['height'] for i in items) != board['occupied_cells']):
        return []
    try:
        list(replay(items))
    except ValueError:
        return []
    return items


def audit(logs, local=()):
    catalog = {identity(i) for i in json.loads(
        (Path(__file__).resolve().parents[1]/'auction_tycoon/catalog.json').read_bytes())}
    seen = {signature(t['items']) for t in local}
    stamps = {t['stamp'] for t in local}
    stats = Counter()
    records = []
    for log in logs:
        stats['files'] += 1
        stamp = log['match_id'].removeprefix('match_')
        if not re.fullmatch(r'\d{8}_\d{6}', stamp):
            raise ValueError('unexpected match ID')
        items = layout(log, catalog)
        stats['balanced'] += int(log['settled_board'].get('value_difference') == 0)
        stats['valid_layout'] += bool(items)
        if stamp in stamps or (items and signature(items) in seen):
            stats['duplicate'] += 1
            continue
        stamps.add(stamp)
        if items:
            seen.add(signature(items))
        frame = snapshot(log['valuation_trace'])
        if not frame:
            stats['missing_snapshot'] += 1
            continue
        stats['tier_conflict'] += int(log.get('tier') != 'vip')
        actual = log['settle']['box_value']
        if not (actual and actual > 0):
            stats['missing_label'] += 1
            continue
        stats['scoreable'] += 1
        stats['paired_layout'] += bool(items)
        stats['early'] += int(frame['round_no'] < 4)
        records.append(dict(stamp=stamp, f=frame, rounds=frame['round_no'], items=items, actual=actual))
    return records, dict(stats)


def predict(model, frame, samples, seed, sequence=None, balance=None):
    """Evaluate raw completions only. AA68 and local HUD fields aren't in this archive."""
    fallback = frame['rival_highest_seen'] or 6_000_000
    simulation = {}
    try:
        if balance is not None or (sequence is not None and frame['round_no'] in (2, 3)):
            result = model.complete(frame, samples, seed, simulation=simulation)
        else:
            result = model.complete(frame, samples, seed)
    except ValueError:
        return fallback, False
    if not np.isfinite(result).all() or result[5] < 4:
        return fallback, False
    point = round(result[0]*1e6)
    if simulation:
        # External logs only support comparing the two raw samplers. Use the
        # unadjusted placement median in place of the unavailable local blend.
        previous = dict(through=model.through, sequence=frame['sequence'], samples=samples, aa72=point)
        if frame['round_no'] in (2, 3):
            previous = sequence.estimate(previous, simulation)
            point = previous.get('aa73', point)
        else:
            previous['aa71'] = point
        if balance is not None:
            point = balance.estimate(previous, simulation, frame).get('aa74', point)
    return point, True


def score(model, records, samples, seed, sequence=None, balance=None):
    predictions = [predict(model, t['f'], samples, seed, sequence, balance) for t in records]
    errors = np.array([abs(p/t['actual']-1)*100 for (p, _), t in zip(predictions, records)])
    early = np.array([t['rounds'] < 4 for t in records], dtype=bool)
    valid = np.array([bool(t['items']) for t in records], dtype=bool)
    report = dict(fallback=sum(not ok for _, ok in predictions))
    rounds = np.array([t['rounds'] for t in records])
    for name, mask in [('all', np.ones_like(early)), ('early', early), ('normal', ~early),
                       ('round_2', rounds == 2), ('round_3', rounds == 3),
                       ('verified_layout', valid)]:
        if mask.any():
            report[name] = dict(n=int(mask.sum()), mape=round(float(errors[mask].mean()), 3),
                                within10=int(sum(errors[mask] <= 10)))
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    cli.add_argument('--local', type=Path, help='optional local replay cache for duplicate detection')
    cli.add_argument('--samples', type=int, default=4096)
    cli.add_argument('--seed', type=int, default=710)
    cli.add_argument('--score', action='store_true')
    args = cli.parse_args()
    rows, counts = audit(read_logs(args.archive), json.loads(args.local.read_bytes()) if args.local else ())
    print(json.dumps(counts, indent=2))
    if args.score:
        if args.samples < 4 or args.samples % 4:
            cli.error('samples must be a positive multiple of four')
        for name, model in [('pooled', load_pooled()), ('placement', load_placement())]:
            print(name, json.dumps(score(model, rows, args.samples, args.seed), indent=2), flush=True)
        result = score(load_placement(), rows, args.samples, args.seed, load_sequence())
        print('placement_with_sequence', json.dumps(result, indent=2))
        from auction_tycoon.board_balance import load_balance
        result = score(load_placement(), rows, args.samples, args.seed, load_sequence(), load_balance())
        print('placement_with_balance', json.dumps(result, indent=2))
