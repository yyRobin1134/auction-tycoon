"""Offline AA44 replay. Settlement is used only for post-replay scoring.

Raw snapshot counts reproduce the exploratory criterion, not independent image
observations. HUD-origin counts are a diagnostic upper bound: a HUD origin is
not a board-image provenance guarantee. No replacement is runtime-authorized.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_visible_item_values import footprint, observed_cells
from tools.data_paths import default_data_dir

ATTRS = ('grade', 'category', 'exact_price')
FLAGS = ('revealed', 'highest_quality', 'highest_value')


def key(item):
    cells = footprint(item)
    return tuple(sorted(cells)) if cells else None


def supported(item, catalog):
    """Require a single catalog row compatible with all known attributes."""
    return any(row['width'] == item['width'] and row['height'] == item['height']
               and all(item.get(field) is None or item[field] == row.get('price' if field == 'exact_price' else field)
                       for field in ATTRS) for row in catalog)


def replay_geometry(frames, catalog, mode='raw'):
    """Return (board, decisions). Never read settlement; leave uncertain cases intact.

    Each candidate piece must occur >=3 times and > half the available snapshot
    units. A unique non-overlapping cover is required. In source modes every snapshot
    needs an identifier; HUD origins are only diagnostic proxies.
    """
    if mode not in ('raw', 'hud_origin', 'board_source'):
        raise ValueError(mode)
    if not frames:
        return [], []
    board = deepcopy(frames[-1].get('board', []))
    source_field = {'hud_origin': 'hud_origin_sequence', 'board_source': 'board_source_sequence'}.get(mode)
    if source_field and any(f.get(source_field) is None for f in frames):
        return board, [{'status': 'missing_' + mode}]
    if mode == 'board_source' and any(f.get('observed_outlines') is None for f in frames):
        return board, [{'status': 'missing_observed_outlines'}]

    def frame_items(frame):
        items = {shape: item for item in frame.get('board', []) if (shape := key(item))}
        if mode == 'board_source':
            seen = {tuple(sorted(map(tuple, outline))) for outline in frame['observed_outlines']}
            return {shape: item for shape, item in items.items() if shape in seen}
        return items

    groups = defaultdict(list)
    for i, frame in enumerate(frames):
        groups[i if mode == 'raw' else frame[source_field]].append(frame)
    # Conflicting observations within one origin are not independent votes for
    # either shape. Intersection is deliberately conservative.
    counts, observations = Counter(), defaultdict(list)
    for group in groups.values():
        items = [frame_items(frame) for frame in group]
        for shape in set.intersection(*(set(rows) for rows in items)):
            counts[shape] += 1
            observations[shape].extend(rows[shape] for rows in items)
    stable = {shape for shape, n in counts.items() if n >= 3 and n > len(groups) / 2}
    decisions = []
    original = deepcopy(board)
    final_observed = frame_items(frames[-1]) if mode == 'board_source' else None
    removals, additions = set(), []
    for index, target in enumerate(original):
        shape = key(target)
        if not shape or counts[shape] > 2 or (final_observed is not None and shape not in final_observed):
            continue
        region = set(shape)
        # Block all visible overlapping items, including incomplete/dashed ones.
        if any(i != index and region & observed_cells(item) for i, item in enumerate(original)):
            decisions.append({'target': shape, 'status': 'overlap'}); continue
        blocked = set().union(*(observed_cells(item) for i, item in enumerate(original) if i != index))
        eligible = sorted(s for s in stable if set(s) & region and not set(s) & blocked and s != shape)
        covers = []
        def search(uncovered, pieces, occupied):
            if len(covers) > 1:
                return
            if not uncovered:
                covers.append(tuple(pieces)); return
            cell = min(uncovered)
            for part in eligible:
                cells = set(part)
                if cell in cells and not cells & occupied:
                    search(uncovered - cells, pieces + [part], occupied | cells)
        search(region, [], set())
        if len(covers) != 1:
            if covers:
                decisions.append({'target': shape, 'status': 'ambiguous_cover'})
            continue
        pieces, conflict = [], None
        for part in covers[0]:
            samples = observations[part]
            piece = deepcopy(samples[-1])
            for field in ATTRS:
                values = {s.get(field) for s in samples if s.get(field) is not None}
                if len(values) > 1:
                    conflict = 'historical_attribute_conflict'; break
                piece[field] = next(iter(values), None)
            if conflict:
                break
            # Positive flags are evidence for a specific object; preserve them.
            for field in FLAGS:
                piece[field] = any(s.get(field) is True for s in samples)
            if not supported(piece, catalog):
                conflict = 'catalog_incompatible'; break
            pieces.append(piece)
        # A final merged object's attributes cannot safely be assigned to one
        # child unless every child already has the same observed attribute.
        if not conflict:
            # An impossible parent shape can merge objects of different grades.
            # Its read grade must still occur in at least one observed child.
            shape_legal = any((row['width'], row['height']) in ((target['width'], target['height']),
                              (target['height'], target['width'])) for row in catalog)
            for field in ATTRS:
                value = target.get(field)
                if value is None:
                    continue
                compatible = (any(piece.get(field) == value for piece in pieces)
                              if field == 'grade' and not shape_legal
                              else all(piece.get(field) == value for piece in pieces))
                if not compatible:
                    conflict = 'final_attribute_unassigned'; break
            if any(target.get(field) is True for field in FLAGS):
                conflict = 'final_object_flag_unassigned'
        if conflict:
            decisions.append({'target': shape, 'status': conflict, 'cover': covers[0]}); continue
        removals.add(index)
        additions.extend(pieces)
        decisions.append({'target': shape, 'status': 'replaced', 'cover': covers[0],
                          'target_count': counts[shape], 'piece_counts': [counts[p] for p in covers[0]],
                          'units': len(groups), 'target_evidence': {field: target.get(field) for field in ATTRS + FLAGS}})
    return [item for i, item in enumerate(board) if i not in removals] + additions, decisions


def score(board, settlement):
    truth = [key(item) for item in settlement.get('items', [])]
    outlines = [key(item) for item in board if key(item)]
    return {'confirmed': len(outlines), 'exact': sum(truth.count(k) == 1 for k in outlines)}


def audit(data_dir, cohort, catalog):
    with cohort.open(encoding='utf-8-sig', newline='') as f:
        stamps = [r['match'] for r in csv.DictReader(f)]
    if len(stamps) != 99 or len(set(stamps)) != 99:
        raise ValueError('Expected exactly 99 distinct fixed cohort rows')
    settlements = {}
    for line in (data_dir / 'settlements' / 'dataset.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        settlements[row['stamp']] = row
    cases = []
    for stamp in stamps:
        record = json.loads((data_dir / 'matches' / (stamp + '.json')).read_text(encoding='utf-8'))
        frames = record['final_snapshots']
        raw, raw_decisions = replay_geometry(frames, catalog)
        hud, hud_decisions = replay_geometry(frames, catalog, 'hud_origin')
        source, source_decisions = replay_geometry(frames, catalog, 'board_source')
        settlement = settlements[stamp]
        cases.append({'stamp': stamp, 'snapshots': len(frames),
                      'hud_origins_identified': len({f.get('hud_origin_sequence') for f in frames if f.get('hud_origin_sequence') is not None}),
                      'before': score(frames[-1]['board'], settlement), 'raw': score(raw, settlement),
                      'hud_origin': score(hud, settlement), 'board_source': score(source, settlement),
                      'board_sources_identified': len({f.get('board_source_sequence') for f in frames if f.get('board_source_sequence') is not None}), 'raw_decisions': raw_decisions,
                      'hud_origin_decisions': hud_decisions, 'board_source_decisions': source_decisions})
    return {'method': {'cohort': str(cohort), 'count': len(cases),
                       'raw': 'exploratory snapshot counts; not evidence of independent captures',
                       'hud_origin': 'deduplicated HUD origins are only a proxy and do not establish board-image independence',
                       'board_source': 'deduplicated board source identities; unavailable sources fail closed',
                       'safety': 'offline only; require unique cover, catalog and preserved attribute evidence; no replacement certified for runtime',
                       'settlement': 'scoring only; archived labels may contain recognition errors'},
            'summary': {mode: {'confirmed': sum(c[mode]['confirmed'] for c in cases),
                               'exact': sum(c[mode]['exact'] for c in cases),
                               'hits': [c['stamp'] for c in cases if any(d['status'] == 'replaced' for d in c[mode + '_decisions'])] if mode != 'before' else []}
                        for mode in ('before', 'raw', 'hud_origin', 'board_source')}, 'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--cohort', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads((ROOT / 'auction_tycoon' / 'catalog.json').read_text(encoding='utf-8'))
    cohort = args.cohort or args.data_dir / 'review' / 'aa41_99_audit_20261212.csv'
    report = audit(args.data_dir, cohort, catalog)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
